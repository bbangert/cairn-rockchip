//! The RK3576's own NPU through librknnrt (`--backend rknn2`): Cairn's
//! binding (`cairn_rockchip`'s `rknn/sys.rs`, compiled from its source) and
//! the call sequence of its `RknnBackend` on the int8 output path, without
//! the engine types that crate's backend is built on (they come with
//! cairn-detect, whose FFmpeg and onnxruntime this tool does not link):
//!
//! - one `rknn_init` from the artifact's bytes, every further context
//!   `rknn_dup_context` of it (the probe's `--context-mode dup`), or another
//!   load where the runtime has no `rknn_dup_context`; no core mask is set,
//!   as Cairn sets none (the runtime picks a core per run);
//! - the input bound with `rknn_set_io_mem` under the native input attr,
//!   typed UINT8 NHWC, and the nine outputs bound as int8 NCHW output mems,
//!   each synced from the device after the run and decoded from its codes
//!   ([`crate::heads::split_dfl_i8`]) on the calling thread.
//!
//! The input memory, as `--input-mem` names it (`auto` takes the first that
//! binds): `mem-fd` is `rknn_create_mem`'s buffer, its dma-buf imported into
//! RGA, which blits into it (zero copy; no sync, as Cairn found on the
//! RK3566 that the NPU reads what RGA wrote); `from-fd` a dma-heap buffer
//! RGA writes, wrapped by `rknn_create_mem_from_fd` (zero copy); `copy` the
//! heap buffer RGA writes, read under the dma-buf sync and copied by the CPU
//! into `rknn_create_mem`'s buffer, then `rknn_mem_sync(TO_DEVICE)`.
//!
//! A duplicate keeps its parent's context alive (`Arc<Handle>`), so a
//! parent is destroyed after every duplicate whatever order the pool's
//! threads end in.

#[path = "../../cairn_rockchip/src/rknn/sys.rs"]
#[allow(dead_code)]
pub mod sys;

use std::ffi::{c_int, c_void, OsStr};
use std::io::Read as _;
use std::os::fd::{FromRawFd as _, OwnedFd, RawFd};
use std::path::Path;
use std::ptr::{self, NonNull};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, bail, ensure, Context as _, Result};
use serde_json::{json, Value};

use crate::board::dma::{DmaBuf, DmaHeap};
use crate::geometry::Row;
use crate::heads::{split_dfl_i8, Codes, Level};
use crate::rga::{Rga, Target, RGB888};
use crate::rknn3::InputMode;

pub use sys::Library;

/// `--rknn-lib`, else `CAIRN_RKNN_LIBRARY` (Cairn's own variable), else the
/// loader's search path.
pub fn load(path: Option<&OsStr>) -> Result<Library> {
    let env = std::env::var_os("CAIRN_RKNN_LIBRARY");
    let path = path
        .or(env.as_deref())
        .unwrap_or(OsStr::new("librknnrt.so"));
    Library::load(path)
}

fn check(call: &str, code: c_int) -> Result<()> {
    if code != 0 {
        bail!("{call} returned {code} ({})", sys::code_name(code));
    }
    Ok(())
}

fn c_text(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

fn dims(a: &sys::TensorAttr) -> &[u32] {
    &a.dims[..(a.n_dims as usize).min(sys::MAX_DIMS)]
}

fn attr_json(a: &sys::TensorAttr) -> Value {
    json!({
        "name": c_text(&a.name), "dims": dims(a), "type": sys::type_name(a.type_),
        "fmt": sys::format_name(a.fmt), "qnt": a.qnt_type, "zp": a.zp, "scale": a.scale,
        "size": a.size, "size_with_stride": a.size_with_stride, "w_stride": a.w_stride,
    })
}

/// A live `rknn_context`, destroyed on drop; a duplicate holds its parent's,
/// which therefore goes last.
struct Handle {
    lib: Library,
    ctx: sys::Context,
    /// The bytes `rknn_init` was handed, kept past `rknn_destroy` as Cairn
    /// keeps them (the API does not say the runtime copies them); a
    /// duplicate's parent keeps them for it.
    _model: Vec<u8>,
    _parent: Option<Arc<Handle>>,
}

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: a context from `rknn_init` or `rknn_dup_context`, destroyed
        // once, after every mem made on it (`Npu`'s drop runs first).
        let code = unsafe { (self.lib.destroy)(self.ctx) };
        if code != 0 {
            eprintln!("rknn_destroy returned {code} ({})", sys::code_name(code));
        }
    }
}

/// The nine-output head: per level the box and class outputs' indexes.
#[derive(Debug, Clone, Copy)]
struct Split {
    levels: [(usize, usize, u32); 3],
    nc: usize,
    reg_max: usize,
}

struct Output {
    mem: NonNull<sys::TensorMem>,
    elems: usize,
    zp: i32,
    scale: f32,
}

enum Input {
    /// The runtime's buffer, also RGA's target through a dup of its fd.
    MemFd {
        mem: NonNull<sys::TensorMem>,
        _map: DmaBuf,
    },
    /// Our buffer, wrapped by the runtime from a dup of its fd, which the
    /// runtime may or may not close on `rknn_destroy_mem`.
    FromFd {
        mem: NonNull<sys::TensorMem>,
        _buf: DmaBuf,
        dup: (RawFd, Option<(u64, u64)>),
    },
    /// Our buffer, copied into the runtime's.
    Copy {
        mem: NonNull<sys::TensorMem>,
        buf: DmaBuf,
    },
}

impl Input {
    fn mem(&self) -> NonNull<sys::TensorMem> {
        match self {
            Self::MemFd { mem, .. } | Self::FromFd { mem, .. } | Self::Copy { mem, .. } => *mem,
        }
    }
}

/// A file's device and inode, which tell whether a descriptor still names it.
fn identity(fd: RawFd) -> Option<(u64, u64)> {
    // SAFETY: all-zero is a valid `stat`, which the call fills.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: a live `stat`.
    (unsafe { libc::fstat(fd, &mut st) } == 0).then_some((st.st_dev as u64, st.st_ino as u64))
}

/// One context of the region or full model, its outputs bound, its input
/// bound once [`Npu::bind`] has run.
pub struct Npu {
    handle: Arc<Handle>,
    native: sys::TensorAttr,
    outputs: Vec<Output>,
    out_attrs: Vec<sys::TensorAttr>,
    in_attr: sys::TensorAttr,
    split: Split,
    input: Option<Input>,
    /// The model's square input side.
    pub side: u32,
    /// Where RGA writes the input.
    pub target: Option<Target>,
    /// The decode's score floor (`--min-score`).
    floor: f64,
    pub dup: bool,
}

// SAFETY: a context is used by the one thread that owns its `Npu`; the mem
// pointers are the runtime's descriptors of that context. Concurrent runs of
// a parent and its duplicates on their own threads are the board's finding
// (the probe's `--contexts --context-mode dup`).
unsafe impl Send for Npu {}

/// Per run: NPU ms (the input sync, `rknn_run`, the output syncs) and decode
/// ms (the int8 head to rows).
pub struct Ran {
    pub rows: Vec<Row>,
    pub run_ms: f64,
    pub decode_ms: f64,
}

impl Npu {
    /// `count` contexts of `model`: the first loaded, the rest duplicates of
    /// it (or loads, without `rknn_dup_context`). `step` hears each call.
    pub fn open_all(
        lib: &Library,
        model: &Path,
        count: usize,
        floor: f64,
        step: &dyn Fn(usize, &str),
    ) -> Result<Vec<Self>> {
        ensure!(count > 0, "no contexts asked for");
        let bytes = read_artifact(model)?;
        let first = Self::load(lib, &bytes, model, floor, &|at| step(0, at))?;
        let mut all = vec![first];
        for i in 1..count {
            let next = match &lib.dup_context {
                Ok(dup) => {
                    step(i, "rknn_dup_context…");
                    let parent = Arc::clone(&all[0].handle);
                    let (mut from, mut ctx): (sys::Context, sys::Context) = (parent.ctx, 0);
                    // SAFETY: two live handles, the first a live context's.
                    check("rknn_dup_context", unsafe { dup(&mut from, &mut ctx) })?;
                    ensure!(
                        ctx != parent.ctx && from == parent.ctx,
                        "rknn_dup_context returned its parent's handle or rewrote it"
                    );
                    let handle = Arc::new(Handle {
                        lib: lib.clone(),
                        ctx,
                        _model: Vec::new(),
                        _parent: Some(parent),
                    });
                    let mut npu = Self::describe(handle, model, floor, &|at| step(i, at))?;
                    npu.dup = true;
                    npu
                }
                Err(missing) => {
                    step(i, &format!("{missing}; loading the artifact again"));
                    Self::load(lib, &bytes, model, floor, &|at| step(i, at))?
                }
            };
            ensure!(
                next.side == all[0].side,
                "context {i} reports another input side"
            );
            all.push(next);
        }
        Ok(all)
    }

    fn load(
        lib: &Library,
        bytes: &[u8],
        model: &Path,
        floor: f64,
        step: &dyn Fn(&str),
    ) -> Result<Self> {
        let mut copy = bytes.to_vec();
        let len = u32::try_from(copy.len()).context("artifact over 4 GiB")?;
        let mut ctx: sys::Context = 0;
        step("rknn_init…");
        // SAFETY: `len` non-zero bytes (read as the model, not a path) that
        // outlive the context: the handle keeps them.
        check("rknn_init", unsafe {
            (lib.init)(
                &mut ctx,
                copy.as_mut_ptr().cast::<c_void>(),
                len,
                0,
                ptr::null_mut(),
            )
        })
        .with_context(|| format!("loading {}", model.display()))?;
        let handle = Arc::new(Handle {
            lib: lib.clone(),
            ctx,
            _model: copy,
            _parent: None,
        });
        Self::describe(handle, model, floor, step)
    }

    /// # Safety
    /// `T` must be the struct `cmd` fills.
    unsafe fn query<T>(h: &Handle, cmd: c_int, out: &mut T) -> Result<()> {
        // SAFETY: the caller vouches for `T`; `ctx` is live.
        let code =
            unsafe { (h.lib.query)(h.ctx, cmd, ptr::from_mut(out).cast(), size_of::<T>() as u32) };
        check(&format!("rknn_query({cmd})"), code)
    }

    fn attr(h: &Handle, cmd: c_int, index: u32) -> Result<sys::TensorAttr> {
        let mut a = sys::TensorAttr::zeroed();
        a.index = index;
        // SAFETY: the three attr commands fill a tensor attr.
        unsafe { Self::query(h, cmd, &mut a) }?;
        Ok(a)
    }

    fn describe(
        handle: Arc<Handle>,
        model: &Path,
        floor: f64,
        step: &dyn Fn(&str),
    ) -> Result<Self> {
        step("rknn_query…");
        let mut io = sys::IoNum::default();
        // SAFETY: the in/out-count command fills an `IoNum`.
        unsafe { Self::query(&handle, sys::QUERY_IN_OUT_NUM, &mut io) }?;
        ensure!(
            io.n_input == 1 && io.n_output > 0,
            "{} has {} inputs and {} outputs",
            model.display(),
            io.n_input,
            io.n_output
        );
        let in_attr = Self::attr(&handle, sys::QUERY_INPUT_ATTR, 0)?;
        let side = match *dims(&in_attr) {
            [1, h, w, 3] if h == w && w > 0 && in_attr.fmt == sys::TENSOR_NHWC => w,
            _ => bail!(
                "{}: input is not a square NHWC [1,S,S,3]: {}",
                model.display(),
                attr_json(&in_attr)
            ),
        };
        let native = Self::attr(&handle, sys::QUERY_NATIVE_INPUT_ATTR, 0)?;
        let packed = side * side * 3;
        ensure!(
            (native.w_stride == 0 || native.w_stride == side) && native.size_with_stride == packed,
            "the native input is not packed {side}x{side} RGB888: {}",
            attr_json(&native)
        );
        let attrs = (0..io.n_output)
            .map(|i| Self::attr(&handle, sys::QUERY_OUTPUT_ATTR, i))
            .collect::<Result<Vec<_>>>()?;
        let split = split_head(&attrs, side).with_context(|| {
            format!(
                "{}: outputs {}",
                model.display(),
                json!(attrs.iter().map(attr_json).collect::<Vec<_>>())
            )
        })?;
        let mut npu = Self {
            handle,
            native,
            outputs: Vec::new(),
            out_attrs: attrs.clone(),
            in_attr,
            split,
            input: None,
            side,
            target: None,
            floor,
            dup: false,
        };
        let api = npu.api()?.clone();
        for (i, a) in attrs.iter().enumerate() {
            step(&format!("output mem {i}…"));
            let mut a = *a;
            a.pass_through = 0;
            let elems = dims(&a).iter().map(|&d| d as usize).product::<usize>();
            let size = a.size.max(a.size_with_stride).max(elems as u32);
            // SAFETY: a live context; a size is all the call takes.
            let mem = unsafe { (api.create_mem)(npu.handle.ctx, size) };
            let mem = NonNull::new(mem).context("rknn_create_mem returned no output mem")?;
            npu.outputs.push(Output {
                mem,
                elems,
                zp: a.zp,
                scale: a.scale,
            });
            // SAFETY: the descriptor the runtime just returned.
            let (given, virt) = unsafe { (mem.as_ref().size, mem.as_ref().virt_addr) };
            ensure!(
                given >= size && !virt.is_null(),
                "rknn_create_mem gave {given} bytes at {virt:?} for output {i}, which needs {size}"
            );
            // SAFETY: a live mem and attr of this context.
            check("rknn_set_io_mem(output)", unsafe {
                (api.set_io_mem)(npu.handle.ctx, mem.as_ptr(), &mut a)
            })?;
        }
        Ok(npu)
    }

    fn api(&self) -> Result<&sys::MemApi> {
        self.handle
            .lib
            .mem
            .as_ref()
            .map_err(|missing| anyhow!("{missing}: this backend binds its input and outputs"))
    }

    pub fn head_name(&self) -> &'static str {
        "yolo-split-i8"
    }

    /// The runtime's versions and the tensors, for the self-test.
    pub fn info(&self) -> Value {
        let mut v = sys::SdkVersion::zeroed();
        // SAFETY: the SDK-version command fills an `SdkVersion`.
        let sdk = unsafe { Self::query(&self.handle, sys::QUERY_SDK_VERSION, &mut v) }.map(|()| {
            format!(
                "api {} driver {}",
                c_text(&v.api_version),
                c_text(&v.drv_version)
            )
        });
        json!({
            "sdk": sdk.unwrap_or_else(|e| format!("{e:#}")), "duplicate": self.dup,
            "head": format!("{:?}", self.split), "input": attr_json(&self.in_attr),
            "native_input": attr_json(&self.native),
            "outputs": self.out_attrs.iter().map(attr_json).collect::<Vec<_>>(),
        })
    }

    fn import(&self, rga: &Rga, fd: RawFd) -> Result<Target> {
        rga.import(fd, [self.side, self.side, self.side, self.side], RGB888)
    }

    fn set_input(&mut self, mem: NonNull<sys::TensorMem>) -> Result<()> {
        let mut attr = self.native;
        attr.type_ = sys::TENSOR_UINT8;
        attr.fmt = sys::TENSOR_NHWC;
        attr.pass_through = 0;
        let api = self.api()?;
        // SAFETY: a live mem and attr of this context.
        check("rknn_set_io_mem(input)", unsafe {
            (api.set_io_mem)(self.handle.ctx, mem.as_ptr(), &mut attr)
        })
    }

    fn try_bind(&mut self, rga: &Rga, heap: &DmaHeap, mode: InputMode) -> Result<()> {
        let size = self.native.size_with_stride;
        let api = self.api()?.clone();
        let ctx = self.handle.ctx;
        let destroy = |mem: NonNull<sys::TensorMem>| {
            // SAFETY: unused, destroyed once.
            unsafe { (api.destroy_mem)(ctx, mem.as_ptr()) };
        };
        let (input, target) = match mode {
            InputMode::MemFd | InputMode::Copy => {
                // SAFETY: a live context.
                let mem = NonNull::new(unsafe { (api.create_mem)(ctx, size) })
                    .context("rknn_create_mem returned no input mem")?;
                // SAFETY: the descriptor the runtime just returned.
                let (fd, offset, given, virt) = unsafe {
                    let m = mem.as_ref();
                    (m.fd, m.offset, m.size, m.virt_addr)
                };
                let made = (|| {
                    ensure!(
                        given >= size,
                        "rknn_create_mem gave {given} bytes for {size}"
                    );
                    if mode == InputMode::Copy {
                        ensure!(
                            !virt.is_null(),
                            "rknn_create_mem's input has no host mapping"
                        );
                        let buf = heap.alloc(size as usize)?;
                        let target = self.import(rga, buf.fd())?;
                        return Ok((Input::Copy { mem, buf }, target));
                    }
                    ensure!(
                        fd >= 0 && offset == 0,
                        "rknn_create_mem's input has fd {fd}, offset {offset}"
                    );
                    // SAFETY: a dup of the runtime's descriptor, ours to close.
                    let dup = unsafe { libc::dup(fd) };
                    ensure!(dup >= 0, "dup: {}", std::io::Error::last_os_error());
                    // SAFETY: a fresh descriptor nothing else owns.
                    let map = DmaBuf::adopt(unsafe { OwnedFd::from_raw_fd(dup) }, size as usize)?;
                    let target = self.import(rga, map.fd())?;
                    Ok((Input::MemFd { mem, _map: map }, target))
                })();
                match made {
                    Ok(v) => v,
                    Err(e) => {
                        destroy(mem);
                        return Err(e);
                    }
                }
            }
            InputMode::FromFd => {
                let buf = heap.alloc(size as usize)?;
                let target = self.import(rga, buf.fd())?;
                // SAFETY: a dup of our live dma-buf, handed to the runtime.
                let dup = unsafe { libc::dup(buf.fd()) };
                ensure!(dup >= 0, "dup: {}", std::io::Error::last_os_error());
                let who = identity(dup);
                let addr = buf.addr().as_ptr().cast::<c_void>();
                // SAFETY: the dup and our mapping of `size` bytes, both live
                // past the mem (held by `Input`); the runtime only reads.
                let mem =
                    NonNull::new(unsafe { (api.create_mem_from_fd)(ctx, dup, addr, size, 0) });
                let Some(mem) = mem else {
                    // SAFETY: our dup, which the runtime did not take.
                    unsafe { libc::close(dup) };
                    bail!("rknn_create_mem_from_fd returned no mem");
                };
                (
                    Input::FromFd {
                        mem,
                        _buf: buf,
                        dup: (dup, who),
                    },
                    target,
                )
            }
            InputMode::Auto => unreachable!("resolved by bind"),
        };
        let mem = input.mem();
        self.input = Some(input);
        self.target = Some(target);
        self.set_input(mem)
    }

    /// The input binding by `mode`, `auto` taking the first that binds;
    /// returns the one bound and the failures before it.
    pub fn bind(
        &mut self,
        rga: &Rga,
        heap: &DmaHeap,
        mode: InputMode,
        step: &dyn Fn(&str),
    ) -> Result<(InputMode, Vec<String>)> {
        let order = match mode {
            InputMode::Auto => vec![InputMode::MemFd, InputMode::FromFd, InputMode::Copy],
            m => vec![m],
        };
        let mut failed = Vec::new();
        for m in order {
            step(&format!("input memory {}…", m.name()));
            match self.try_bind(rga, heap, m) {
                Ok(()) => return Ok((m, failed)),
                Err(err) => {
                    self.release_input();
                    failed.push(format!("{}: {err:#}", m.name()));
                }
            }
        }
        bail!("no input binding: {}", failed.join("; "))
    }

    fn release_input(&mut self) {
        self.target = None;
        let Some(input) = self.input.take() else {
            return;
        };
        if let Ok(api) = self.api() {
            // SAFETY: a mem of this context, destroyed once.
            let code = unsafe { (api.destroy_mem)(self.handle.ctx, input.mem().as_ptr()) };
            if code != 0 {
                eprintln!("rknn_destroy_mem(input) returned {code}");
            }
        }
        if let Input::FromFd { dup: (fd, who), .. } = input {
            // Closed here unless the runtime closed it (it then names
            // another file, or none).
            if who.is_some() && identity(fd) == who {
                // SAFETY: still our dup.
                unsafe { libc::close(fd) };
            }
        }
    }

    /// One pass on what the input holds.
    pub fn run(&mut self) -> Result<Ran> {
        let started = Instant::now();
        let input = self.input.as_ref().context("no input bound")?;
        let api = self.api()?;
        let ctx = self.handle.ctx;
        if let Input::Copy { mem, buf } = input {
            // SAFETY: the runtime's mapping of at least `size` bytes, checked
            // at bind; nothing else writes it outside a run.
            let virt = unsafe { mem.as_ref().virt_addr }.cast::<u8>();
            buf.read(|bytes| {
                // SAFETY: `bytes` is the heap buffer, `size` bytes, as the mem.
                unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), virt, bytes.len()) }
            })?;
            // SAFETY: a live mem of this context.
            check("rknn_mem_sync(input, TO_DEVICE)", unsafe {
                (api.mem_sync)(ctx, mem.as_ptr(), sys::MEM_SYNC_TO_DEVICE)
            })?;
        }
        // SAFETY: a live context; a null extend is the blocking run.
        check("rknn_run", unsafe {
            (self.handle.lib.run)(ctx, ptr::null_mut())
        })?;
        for o in &self.outputs {
            // SAFETY: a live output mem of this context.
            check("rknn_mem_sync(output, FROM_DEVICE)", unsafe {
                (api.mem_sync)(ctx, o.mem.as_ptr(), sys::MEM_SYNC_FROM_DEVICE)
            })?;
        }
        let run_ms = started.elapsed().as_secs_f64() * 1e3;
        let decoded = Instant::now();
        let codes = |i: usize| {
            let o = &self.outputs[i];
            Codes {
                // SAFETY: the output mem's host mapping, at least `elems`
                // bytes (checked at open), synced from the device above.
                values: unsafe {
                    std::slice::from_raw_parts(o.mem.as_ref().virt_addr.cast::<i8>(), o.elems)
                },
                zero_point: o.zp,
                scale: o.scale,
            }
        };
        let s = self.split;
        let levels: Vec<Level> = s
            .levels
            .iter()
            .map(|&(b, c, stride)| Level {
                boxes: codes(b),
                classes: codes(c),
                cols: (self.side / stride) as usize,
                rows: (self.side / stride) as usize,
                stride: f64::from(stride),
            })
            .collect();
        let rows = split_dfl_i8(&levels, s.nc, s.reg_max, f64::from(self.side), self.floor);
        Ok(Ran {
            rows,
            run_ms,
            decode_ms: decoded.elapsed().as_secs_f64() * 1e3,
        })
    }
}

impl Drop for Npu {
    fn drop(&mut self) {
        self.release_input();
        if let Ok(api) = self.handle.lib.mem.as_ref() {
            for o in self.outputs.drain(..) {
                // SAFETY: a mem of this context, destroyed once.
                unsafe { (api.destroy_mem)(self.handle.ctx, o.mem.as_ptr()) };
            }
        }
        // The handle (and a duplicate's parent) goes with the fields.
    }
}

/// The artifact's bytes, refusing what is not a regular, non-empty file.
fn read_artifact(model: &Path) -> Result<Vec<u8>> {
    let reading = || format!("reading {}", model.display());
    let mut file = std::fs::File::open(model).with_context(reading)?;
    let meta = file.metadata().with_context(reading)?;
    ensure!(meta.is_file(), "{} is not a regular file", model.display());
    ensure!(meta.len() > 0, "{} is empty", model.display());
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    (&mut file)
        .take(meta.len())
        .read_to_end(&mut bytes)
        .with_context(reading)?;
    Ok(bytes)
}

/// The nine outputs of a split DFL head, by shape: every output 4-D NCHW
/// INT8 under affine quantization with a positive scale (the int8 decode
/// ranks codes); per stride 8, 16 and 32 of `side` one box tensor of
/// `4 x reg_max` channels (64: Cairn's DFL with 16 bins) and one class
/// tensor; the one-channel score sums are not read.
fn split_head(attrs: &[sys::TensorAttr], side: u32) -> Result<Split> {
    for a in attrs {
        ensure!(
            a.n_dims == 4
                && a.fmt == sys::TENSOR_NCHW
                && a.type_ == sys::TENSOR_INT8
                && a.qnt_type == sys::TENSOR_QNT_AFFINE_ASYMMETRIC
                && a.scale > 0.0
                && a.scale.is_finite(),
            "output {:?} is not 4-D NCHW affine INT8 with a positive scale; this backend reads \
             the int8 split head only",
            c_text(&a.name)
        );
    }
    let mut levels = [(usize::MAX, usize::MAX, 0); 3];
    let mut nc = None;
    for (l, stride) in [8u32, 16, 32].into_iter().enumerate() {
        let cells = side / stride;
        let here: Vec<usize> = (0..attrs.len())
            .filter(|&i| {
                let d = dims(&attrs[i]);
                d[0] == 1 && d[2] == cells && d[3] == cells && d[1] > 1
            })
            .collect();
        let boxes: Vec<usize> = here
            .iter()
            .copied()
            .filter(|&i| dims(&attrs[i])[1] == 64)
            .collect();
        let classes: Vec<usize> = here
            .iter()
            .copied()
            .filter(|&i| dims(&attrs[i])[1] != 64)
            .collect();
        let ([b], [c]) = (&boxes[..], &classes[..]) else {
            bail!(
                "stride {stride} ({cells}x{cells}) has box outputs {boxes:?} and class outputs \
                 {classes:?}; want one 64-channel box tensor and one class tensor"
            );
        };
        let n = dims(&attrs[*c])[1] as usize;
        ensure!(
            nc.is_none_or(|k| k == n),
            "the levels disagree on the class count"
        );
        nc = Some(n);
        levels[l] = (*b, *c, stride);
    }
    Ok(Split {
        levels,
        nc: nc.unwrap_or(0),
        reg_max: 16,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn attr(name: &str, d: [u32; 4]) -> sys::TensorAttr {
        let mut a = sys::TensorAttr::zeroed();
        a.n_dims = 4;
        a.dims[..4].copy_from_slice(&d);
        a.name[..name.len()].copy_from_slice(name.as_bytes());
        a.fmt = sys::TENSOR_NCHW;
        a.type_ = sys::TENSOR_INT8;
        a.qnt_type = sys::TENSOR_QNT_AFFINE_ASYMMETRIC;
        a.scale = 0.05;
        a
    }

    /// The rk3576-320 builds' outputs (their `.json` sidecars' `sim_outputs`).
    fn nine(side: u32) -> Vec<sys::TensorAttr> {
        let mut v = Vec::new();
        for (l, s) in [8, 16, 32].into_iter().enumerate() {
            let c = side / s;
            v.push(attr(&format!("box{l}"), [1, 64, c, c]));
            v.push(attr(&format!("cls{l}"), [1, 80, c, c]));
            v.push(attr(&format!("sum{l}"), [1, 1, c, c]));
        }
        v
    }

    #[test]
    fn the_nine_outputs_bind_by_shape_whatever_their_order() {
        let s = split_head(&nine(320), 320).unwrap();
        assert_eq!(s.levels, [(0, 1, 8), (3, 4, 16), (6, 7, 32)]);
        assert_eq!((s.nc, s.reg_max), (80, 16));
        let mut shuffled = nine(640);
        shuffled.reverse();
        let s = split_head(&shuffled, 640).unwrap();
        assert_eq!(s.levels, [(8, 7, 8), (5, 4, 16), (2, 1, 32)]);
    }

    #[test]
    fn a_float_output_or_a_wrong_grid_is_refused() {
        let mut v = nine(320);
        v[4].type_ = sys::TENSOR_FLOAT16;
        assert!(format!("{:#}", split_head(&v, 320).unwrap_err()).contains("cls1"));
        let err = format!("{:#}", split_head(&nine(320), 640).unwrap_err());
        assert!(err.contains("stride 8 (80x80)"), "{err}");
    }

    #[test]
    fn a_missing_runtime_is_named() {
        let err = format!(
            "{:#}",
            load(Some(OsStr::new("/nonexistent/librknnrt.so")))
                .err()
                .unwrap()
        );
        assert!(err.contains("/nonexistent/librknnrt.so"), "{err}");
    }
}

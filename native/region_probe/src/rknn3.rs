//! One RK1820 card context on one core: the call sequence of Rockchip's
//! `rknn3_model_test` (init, load from path, `model_init` with the core
//! mask, tensor queries, input and output memory, sync to the device, run,
//! sync back), with the input memory a buffer RGA writes.
//!
//! How the input reaches the card, in the order `auto` tries them:
//! - `mem-fd`: `rknn3_create_mem`'s own buffer, when it carries a dma-buf
//!   (`fd >= 0` at offset 0), imported into RGA: the blit lands in it.
//! - `from-fd`: a dma-heap buffer RGA writes, wrapped by
//!   `rknn3_create_mem_from_fd`.
//! - `copy`: a dma-heap buffer RGA writes, copied by the CPU into
//!   `rknn3_create_mem`'s buffer.
//!
//! In every mode `rknn3_mem_sync(TO_DEVICE)` moves the input over PCIe. RGA
//! writes past the CPU's cache, so each sync runs inside a dma-buf CPU-read
//! bracket, in case the runtime reads the buffer through its mapping.

mod sys;

use std::ffi::{c_int, c_void, CString, OsStr};
use std::os::fd::{FromRawFd, OwnedFd};
use std::path::Path;
use std::ptr;

use anyhow::{anyhow, bail, ensure, Context as _, Result};
use serde_json::{json, Value};

use crate::board::dma::{DmaBuf, DmaHeap};
use crate::geometry::Row;
use crate::rga::{Rga, Target, RGB888};

pub use sys::Library;

fn check(call: &str, code: c_int) -> Result<()> {
    if code != sys::SUCCESS {
        bail!(
            "{call} returned {code} (RKNN3_ERR_{})",
            sys::code_name(code)
        );
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputMode {
    Auto,
    MemFd,
    FromFd,
    Copy,
}

impl InputMode {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "auto" => Self::Auto,
            "mem-fd" => Self::MemFd,
            "from-fd" => Self::FromFd,
            "copy" => Self::Copy,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::MemFd => "mem-fd",
            Self::FromFd => "from-fd",
            Self::Copy => "copy",
        }
    }
}

fn cstr(s: &[std::ffi::c_char]) -> String {
    let bytes: Vec<u8> = s
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

pub fn attr_json(a: &sys::TensorAttr) -> Value {
    let n = (a.n_dims as usize).min(sys::MAX_DIMS);
    let ns = (a.n_stride as usize).min(sys::MAX_DIMS + 1);
    json!({
        "name": cstr(&a.name), "shape": &a.shape[..n], "aligned_size": a.aligned_size,
        "stride": &a.stride[..ns], "n_elems": a.n_elems, "dtype": a.dtype, "layout": a.layout,
        "qnt_type": a.qnt_type, "scale": a.qnt_scale, "zero_point": a.qnt_zero_point, "core_id": a.core_id,
    })
}

/// IEEE half to single.
fn f16(h: u16) -> f32 {
    let (sign, exp, man) = (
        u32::from(h >> 15),
        u32::from((h >> 10) & 0x1f),
        u32::from(h & 0x3ff),
    );
    let bits = match (exp, man) {
        (0, 0) => sign << 31,
        (0, _) => return if sign == 1 { -1.0 } else { 1.0 } * man as f32 * 2f32.powi(-24),
        (31, _) => (sign << 31) | 0x7f80_0000 | (man << 13),
        _ => (sign << 31) | ((exp + 112) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

enum Input {
    /// The runtime's buffer, also RGA's target.
    MemFd {
        mem: *mut sys::TensorMem,
        map: DmaBuf,
    },
    /// Our buffer, wrapped by the runtime.
    FromFd {
        mem: *mut sys::TensorMem,
        buf: DmaBuf,
    },
    /// Our buffer, copied into the runtime's.
    Copy {
        mem: *mut sys::TensorMem,
        buf: DmaBuf,
    },
}

impl Input {
    fn mem(&self) -> *mut sys::TensorMem {
        match self {
            Self::MemFd { mem, .. } | Self::FromFd { mem, .. } | Self::Copy { mem, .. } => *mem,
        }
    }
}

/// `--model-kind`: how the outputs become rows ([`crate::heads`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    /// One `[1,K,6]` tensor: Rockchip's post-processing built in.
    YoloPp,
    /// Boxes `[1,Q,4]` and logits `[1,Q,C]`.
    RfDetr,
}

impl ModelKind {
    pub fn parse(s: &str) -> Option<Option<Self>> {
        Some(match s {
            "auto" => None,
            "yolo-pp" => Some(Self::YoloPp),
            "rfdetr" => Some(Self::RfDetr),
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::YoloPp => "yolo-pp",
            Self::RfDetr => "rfdetr",
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum Head {
    YoloPp,
    RfDetr {
        boxes: usize,
        logits: usize,
        classes: usize,
        min_score: f64,
    },
}

fn shape(a: &sys::TensorAttr) -> &[u32] {
    &a.shape[..(a.n_dims as usize).min(sys::MAX_DIMS)]
}

fn elem_size(dtype: c_int) -> Option<u64> {
    match dtype {
        sys::TENSOR_INT8 | sys::TENSOR_UINT8 => Some(1),
        sys::TENSOR_FLOAT16 | sys::TENSOR_INT16 => Some(2),
        sys::TENSOR_FLOAT32 => Some(4),
        _ => None,
    }
}

/// The head the outputs fit, or `kind`'s if they fit it; by shape, and for
/// RF-DETR by the export's names where it kept them.
fn head(outs: &[sys::TensorAttr], kind: Option<ModelKind>, min_score: f64) -> Result<Head> {
    let last = |a: &sys::TensorAttr| shape(a).last().copied().unwrap_or(0);
    let yolo = outs.len() == 1 && last(&outs[0]) == 6;
    let rf = (outs.len() == 2).then(|| {
        let named = outs.iter().position(|a| cstr(&a.name) == "pred_boxes");
        let boxes = named.or_else(|| outs.iter().position(|a| last(a) == 4))?;
        let logits = 1 - boxes;
        let (q, classes) = (outs[boxes].n_elems / 4, last(&outs[logits]) as usize);
        (q > 0 && classes > 0 && outs[logits].n_elems as usize == q as usize * classes).then_some(
            Head::RfDetr {
                boxes,
                logits,
                classes,
                min_score,
            },
        )
    });
    let rf = rf.flatten();
    let shapes: Vec<Value> = outs.iter().map(attr_json).collect();
    match (kind, yolo, rf) {
        (None | Some(ModelKind::YoloPp), true, _) => Ok(Head::YoloPp),
        (None | Some(ModelKind::RfDetr), _, Some(h)) => Ok(h),
        (k, ..) => bail!(
            "outputs fit no {} head (one [1,K,6] tensor, or boxes [1,Q,4] and logits [1,Q,C]): {}",
            k.map_or("known", ModelKind::name),
            json!(shapes)
        ),
    }
}

pub struct Card {
    lib: Library,
    ctx: sys::Context,
    pub mask: u32,
    in_attr: sys::TensorAttr,
    outputs: Vec<(sys::TensorAttr, *mut sys::TensorMem)>,
    head: Head,
    input: Option<Input>,
    /// The model's square input side and RGB row stride in pixels.
    pub side: u32,
    pub stride: u32,
    pub target: Option<Target>,
}

// SAFETY: a context is used by the one thread that owns its `Card`; the raw
// pointers are the runtime's memory objects for that context.
unsafe impl Send for Card {}

impl Card {
    /// A context on one core with the model loaded and its output memory.
    /// `step` hears each call before it is made, so a hang names its call.
    /// `kind` `None` picks the head from the outputs; `min_score` is
    /// RF-DETR's cut.
    pub fn open(
        lib: Library,
        model: &Path,
        mask: u32,
        kind: Option<ModelKind>,
        min_score: f64,
        step: &dyn Fn(&str),
    ) -> Result<Self> {
        let weight = model.with_extension("weight");
        let path = |p: &Path| {
            CString::new(p.as_os_str().as_encoded_bytes())
                .map_err(|_| anyhow!("{} has a NUL", p.display()))
        };
        let (m, w) = (path(model)?, path(&weight)?);
        let mut ctx: sys::Context = 0;
        // SAFETY: zeroed is the documented "only one device" request.
        let mut ext: sys::InitExtend = unsafe { std::mem::zeroed() };
        step("rknn3_init…");
        // SAFETY: two live out-structs.
        check("rknn3_init", unsafe { (lib.init)(&mut ctx, &mut ext) })?;
        // The context is destroyed by `Drop` from here on.
        let mut card = Self {
            lib,
            ctx,
            mask,
            // SAFETY: plain data; filled by the queries below.
            in_attr: unsafe { std::mem::zeroed() },
            outputs: Vec::new(),
            head: Head::YoloPp,
            input: None,
            side: 0,
            stride: 0,
            target: None,
        };
        step("rknn3_load_model_from_path…");
        // SAFETY: a live context and two C strings.
        let status = unsafe { (lib.load_model_from_path)(ctx, m.as_ptr(), w.as_ptr()) };
        check(
            &format!(
                "rknn3_load_model_from_path({}, {})",
                model.display(),
                weight.display()
            ),
            status,
        )?;
        // SAFETY: plain data, every field zero but the mask.
        let mut config: sys::Config = unsafe { std::mem::zeroed() };
        config.run_core_mask = mask;
        step("rknn3_model_init…");
        // SAFETY: a live context and config.
        check(
            &format!("rknn3_model_init(core mask {mask:#04x})"),
            unsafe { (lib.model_init)(ctx, &mut config) },
        )?;
        step("rknn3_query…");
        let mut io = sys::InputOutputNum::default();
        card.query(sys::QUERY_IN_OUT_NUM, &mut io)?;
        ensure!(
            io.n_input == 1 && (1..=2).contains(&io.n_output),
            "the model has {io:?}; this tool feeds 1 input and reads 1 or 2 outputs"
        );
        // `index` 0, as zeroed: the tensor to describe.
        let mut a = card.in_attr;
        card.query(sys::QUERY_INPUT_ATTR, &mut a)?;
        card.in_attr = a;
        let mut outs = Vec::new();
        for index in 0..io.n_output {
            // SAFETY: plain data, filled by the query.
            let mut o: sys::TensorAttr = unsafe { std::mem::zeroed() };
            o.index = index;
            card.query(sys::QUERY_OUTPUT_ATTR, &mut o)?;
            outs.push(o);
        }
        let a = &card.in_attr;
        let shape = &a.shape[..(a.n_dims as usize).min(sys::MAX_DIMS)];
        ensure!(
            a.dtype == sys::TENSOR_UINT8
                && a.layout == sys::LAYOUT_NHWC
                && shape.len() == 4
                && shape[3] == 3
                && shape[1] == shape[2],
            "input is not uint8 NHWC [1,S,S,3]: {}",
            attr_json(a)
        );
        card.side = shape[1];
        // NHWC strides in elements: [H*Ws*C, Ws*C, C, 1].
        card.stride = match a.stride.get(1) {
            Some(&s) if a.n_stride >= 2 && s % 3 == 0 && s / 3 >= u64::from(card.side) => {
                (s / 3) as u32
            }
            _ => card.side,
        };
        card.head = head(&outs, kind, min_score)?;
        for o in outs {
            let size = elem_size(o.dtype)
                .filter(|_| o.layout != sys::LAYOUT_NC1HWC2)
                .with_context(|| format!("an output this tool cannot read: {}", attr_json(&o)))?;
            step(&format!("rknn3_create_mem (output {})…", o.index));
            let mem =
                card.create_mem(o.aligned_size.max(u64::from(o.n_elems) * size), o.core_id)?;
            card.outputs.push((o, mem));
        }
        Ok(card)
    }

    fn query<T>(&self, cmd: c_int, out: &mut T) -> Result<()> {
        // SAFETY: `out` is the struct this command fills, of its size.
        let status = unsafe {
            (self.lib.query)(
                self.ctx,
                cmd,
                ptr::from_mut(out).cast(),
                size_of::<T>() as u64,
            )
        };
        check(&format!("rknn3_query({cmd})"), status)
    }

    fn create_mem(&self, size: u64, core: i32) -> Result<*mut sys::TensorMem> {
        // SAFETY: a live context.
        let mem = unsafe { (self.lib.create_mem)(self.ctx, size, core, sys::MEMORY_CACHEABLE) };
        ensure!(
            !mem.is_null(),
            "rknn3_create_mem({size}, core {core}) returned NULL"
        );
        Ok(mem)
    }

    pub fn head_name(&self) -> &'static str {
        match self.head {
            Head::YoloPp => ModelKind::YoloPp.name(),
            Head::RfDetr { .. } => ModelKind::RfDetr.name(),
        }
    }

    /// The runtime's API and driver versions and its core count.
    pub fn info(&self) -> Value {
        // SAFETY: plain data, filled by the query.
        let mut v: sys::SdkVersion = unsafe { std::mem::zeroed() };
        let version = self
            .query(sys::QUERY_SDK_VERSION, &mut v)
            .map(|()| (cstr(&v.api), cstr(&v.drv)));
        let mut cores = 0u32;
        let cores = self
            .query(sys::QUERY_CORE_NUMBER, &mut cores)
            .map(|()| cores);
        json!({
            "sdk": version.map_or_else(|e| json!(format!("{e:#}")), |(a, d)| json!({"api": a, "driver": d})),
            "cores": cores.map_or_else(|e| json!(format!("{e:#}")), Value::from),
            "head": format!("{:?}", self.head), "input": attr_json(&self.in_attr),
            "outputs": self.outputs.iter().map(|(a, _)| attr_json(a)).collect::<Vec<_>>(),
        })
    }

    fn input_len(&self) -> u64 {
        self.in_attr
            .aligned_size
            .max(u64::from(self.side) * u64::from(self.stride) * 3)
    }

    fn import(&self, rga: &Rga, fd: i32) -> Result<Target> {
        rga.import(fd, [self.side, self.side, self.stride, self.side], RGB888)
    }

    fn try_bind(&mut self, rga: &Rga, heap: &DmaHeap, mode: InputMode) -> Result<()> {
        let len = self.input_len();
        let core = self.in_attr.core_id;
        let (input, target) = match mode {
            InputMode::MemFd => {
                let mem = self.create_mem(len, core)?;
                // SAFETY: a live memory object the runtime returned.
                let (fd, offset, size) = unsafe { ((*mem).fd, (*mem).offset, (*mem).size) };
                let mapped = (|| {
                    ensure!(
                        fd >= 0 && offset == 0,
                        "rknn3_create_mem's memory has fd {fd}, offset {offset}"
                    );
                    // SAFETY: `dup` of a descriptor the runtime owns.
                    let dup = unsafe { libc::dup(fd) };
                    ensure!(dup >= 0, "dup: {}", std::io::Error::last_os_error());
                    // SAFETY: a new descriptor nothing else owns.
                    let map = DmaBuf::adopt(
                        unsafe { OwnedFd::from_raw_fd(dup) },
                        size.max(len) as usize,
                    )?;
                    let target = self.import(rga, map.fd())?;
                    Ok((map, target))
                })();
                match mapped {
                    Ok((map, target)) => (Input::MemFd { mem, map }, target),
                    Err(err) => {
                        // SAFETY: unused, destroyed once.
                        unsafe { (self.lib.destroy_mem)(self.ctx, mem) };
                        return Err(err);
                    }
                }
            }
            InputMode::FromFd | InputMode::Copy => {
                let buf = heap.alloc(len as usize)?;
                let target = self.import(rga, buf.fd())?;
                let mem = if mode == InputMode::FromFd {
                    let addr = buf.addr().as_ptr().cast::<c_void>();
                    // SAFETY: our live dma-buf and its mapping, both held by
                    // `Input` past the memory object.
                    let mem =
                        unsafe { (self.lib.create_mem_from_fd)(self.ctx, buf.fd(), addr, len, 0) };
                    ensure!(
                        !mem.is_null(),
                        "rknn3_create_mem_from_fd(fd {}, {len}) returned NULL",
                        buf.fd()
                    );
                    mem
                } else {
                    let mem = self.create_mem(len, core)?;
                    // SAFETY: a live memory object the runtime returned.
                    if unsafe { (*mem).virt_addr }.is_null() {
                        // SAFETY: unused, destroyed once.
                        unsafe { (self.lib.destroy_mem)(self.ctx, mem) };
                        bail!("rknn3_create_mem's memory has no host mapping to copy into");
                    }
                    mem
                };
                let input = if mode == InputMode::FromFd {
                    Input::FromFd { mem, buf }
                } else {
                    Input::Copy { mem, buf }
                };
                (input, target)
            }
            InputMode::Auto => unreachable!("resolved by bind"),
        };
        self.input = Some(input);
        self.target = Some(target);
        Ok(())
    }

    /// The input memory RGA blits into, by `mode`; `auto` takes the first
    /// that binds. Returns the mode bound and the failures before it.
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
                Err(err) => failed.push(format!("{}: {err:#}", m.name())),
            }
        }
        bail!("no input binding: {}", failed.join("; "))
    }

    fn sync(&self, mem: *mut sys::TensorMem, dir: c_int, what: &str) -> Result<()> {
        // SAFETY: a live memory object of this context.
        check(what, unsafe { (self.lib.mem_sync)(self.ctx, mem, dir) })
    }

    /// One pass on what the input holds; rows with a score, in the card's
    /// (score) order.
    pub fn run(&mut self) -> Result<Vec<Row>> {
        let input = self.input.as_ref().context("no input bound")?;
        let mem = input.mem();
        let to_device =
            |_: &[u8]| self.sync(mem, sys::SYNC_TO_DEVICE, "rknn3_mem_sync(input, TO_DEVICE)");
        match input {
            Input::MemFd { map, .. } => map.read(to_device)??,
            Input::FromFd { buf, .. } => buf.read(to_device)??,
            Input::Copy { buf, .. } => {
                buf.read(|bytes| {
                    // SAFETY: the runtime's mapping of at least `input_len`
                    // bytes, which is `bytes.len()`.
                    unsafe {
                        ptr::copy_nonoverlapping(
                            bytes.as_ptr(),
                            (*mem).virt_addr.cast::<u8>(),
                            bytes.len(),
                        )
                    };
                })?;
                self.sync(mem, sys::SYNC_TO_DEVICE, "rknn3_mem_sync(input, TO_DEVICE)")?;
            }
        }
        let mut in_attr = self.in_attr;
        let mut out_attrs: Vec<sys::TensorAttr> = self.outputs.iter().map(|o| o.0).collect();
        let inputs = [sys::Tensor {
            mem,
            attr: &mut in_attr,
        }];
        let mut outputs: Vec<sys::Tensor> = self
            .outputs
            .iter()
            .zip(&mut out_attrs)
            .map(|(o, attr)| sys::Tensor { mem: o.1, attr })
            .collect();
        // SAFETY: live tensors of this context: its one input and every output.
        check("rknn3_run", unsafe {
            (self.lib.run)(
                self.ctx,
                inputs.as_ptr(),
                1,
                outputs.as_mut_ptr(),
                outputs.len() as u32,
            )
        })?;
        let mut values = Vec::with_capacity(self.outputs.len());
        for (a, mem) in &self.outputs {
            self.sync(
                *mem,
                sys::SYNC_FROM_DEVICE,
                "rknn3_mem_sync(output, FROM_DEVICE)",
            )?;
            values.push(read(a, *mem));
        }
        let side = self.side as f32;
        Ok(match self.head {
            Head::YoloPp => crate::heads::yolo_pp(&values[0]),
            Head::RfDetr {
                boxes,
                logits,
                classes,
                min_score,
            } => crate::heads::rfdetr(&values[boxes], &values[logits], classes, side, min_score),
        })
    }
}

/// An output as floats, whatever its type: halves and singles as they are,
/// integers through the attribute's scale and zero point.
fn read(a: &sys::TensorAttr, mem: *mut sys::TensorMem) -> Vec<f32> {
    let n = a.n_elems as usize;
    let scale = if a.qnt_scale == 0.0 { 1.0 } else { a.qnt_scale };
    let q = |v: f32| (v - a.qnt_zero_point as f32) * scale;
    // SAFETY: the output mapping holds `n` elements of the attribute's type
    // (its size was taken from them, and `open` refused other types).
    unsafe {
        let base = (*mem).virt_addr;
        match a.dtype {
            sys::TENSOR_FLOAT16 => std::slice::from_raw_parts(base.cast::<u16>(), n)
                .iter()
                .map(|&h| f16(h))
                .collect(),
            sys::TENSOR_FLOAT32 => std::slice::from_raw_parts(base.cast::<f32>(), n).to_vec(),
            sys::TENSOR_INT8 => std::slice::from_raw_parts(base.cast::<i8>(), n)
                .iter()
                .map(|&v| q(f32::from(v)))
                .collect(),
            sys::TENSOR_UINT8 => std::slice::from_raw_parts(base.cast::<u8>(), n)
                .iter()
                .map(|&v| q(f32::from(v)))
                .collect(),
            _ => std::slice::from_raw_parts(base.cast::<i16>(), n)
                .iter()
                .map(|&v| q(f32::from(v)))
                .collect(),
        }
    }
}

impl Drop for Card {
    fn drop(&mut self) {
        self.target = None;
        let mut mems: Vec<_> = self.outputs.iter().map(|o| o.1).collect();
        mems.extend(self.input.as_ref().map(Input::mem));
        for mem in mems.into_iter().filter(|m| !m.is_null()) {
            // SAFETY: created for this context, destroyed once.
            let status = unsafe { (self.lib.destroy_mem)(self.ctx, mem) };
            if status != sys::SUCCESS {
                eprintln!("rknn3_destroy_mem returned {status}");
            }
        }
        // SAFETY: destroyed once, after its memory.
        let status = unsafe { (self.lib.destroy)(self.ctx) };
        if status != sys::SUCCESS {
            eprintln!("rknn3_destroy(mask {:#04x}) returned {status}", self.mask);
        }
    }
}

/// `--rknn3-lib`, else `RKNN3_LIBRARY`, else the loader's search path.
pub fn load(path: Option<&OsStr>) -> Result<Library> {
    let env = std::env::var_os("RKNN3_LIBRARY");
    let path = path
        .or(env.as_deref())
        .unwrap_or(OsStr::new("librknn3_api.so"));
    Library::load(path)
}

#[cfg(test)]
mod tests {
    use super::f16;

    #[test]
    fn halves_convert() {
        for (h, f) in [
            (0x3c00, 1.0),
            (0xc000, -2.0),
            (0x3800, 0.5),
            (0x0001, 5.960_464_5e-8),
            (0x7bff, 65504.0),
            (0, 0.0),
        ] {
            assert_eq!(f16(h), f, "{h:#x}");
        }
    }
}

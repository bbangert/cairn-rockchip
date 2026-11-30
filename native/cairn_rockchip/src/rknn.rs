//! The `rknn` backend: one `.rknn` artifact on the Rockchip NPU through
//! librknnrt, which is opened at run time ([`sys::Library::load`]) and never
//! linked.
//!
//! No test here calls librknnrt itself: there is no NPU and no library on x86
//! or in CI. The tests cover the struct layouts (as compile-time assertions),
//! the mapping from tensor attrs to [`ModelIo`], the input check, the loader's
//! failure paths, the artifact refusals (empty, not a regular file), and the
//! call sequence, the input descriptor, the output-buffer guard, the input
//! and output mems' binding, sync, refusals and teardown, the engine's slots
//! and the probe's [`Contexts`] over stub entry points. The board run is the
//! proof of the runtime.
//!
//! The steps [`Backend::run`] is made of, and the input mems
//! ([`RknnBackend::bind_input`]), are public for the probe's `--infer`, which
//! times them one by one; the NIF reaches the steps only through
//! [`Backend::run`], binds no input mem but the one the int8 path makes for
//! itself, and never opens a [`Contexts`].
//!
//! The artifact folds its normalisation and quantisation in, so it takes the
//! frame's own bytes ([`InputElement::U8Pixels`]), NHWC. Its outputs leave
//! the NPU one of two ways, settled at open: as int8 codes in output mems the
//! backend binds, which [`Tensors::get_i8`] lends and [`Tensors::get`]
//! dequantizes on demand, when the model qualifies (`int8_outputs`), its
//! native input is packed, the mem entry points loaded and
//! [`OutputPath::Float`] was not asked for — the frame then goes in through a
//! bound input mem too; else as dequantized f32 from `rknn_outputs_get`
//! (`want_float`), the frame through `rknn_inputs_set`. Either way
//! [`Tensors::get`] serves f32, so nothing is listed in
//! [`ModelIo::u8_outputs`].
//!
//! Which channel order and scale an artifact folds in is fixed at conversion
//! ("Input conventions" in `tools/rknn-export/README.md`) and nothing queried
//! here reports it: a profile whose encoding is not the artifact's opens
//! cleanly and detects badly.

pub mod sys;

use std::cell::{OnceCell, RefCell};
use std::ffi::{c_int, c_void, OsString};
use std::io::Read as _;
use std::os::fd::{BorrowedFd, RawFd};
use std::path::{Path, PathBuf};
use std::ptr::{self, NonNull};
use std::sync::Arc;

use anyhow::{bail, Context as _, Result};
use cairn_detect::infer::{
    Backend, Capabilities, Declared, Descriptor, InputElement, InputSize, InputTensor, ModelIo,
    Provider, Raw, RawI8, SessionOptions, TensorLayout, TensorValues, Tensors,
};

/// The runtime the loader's search path finds when nothing names one: no
/// [`with_runtime`] path and no `CAIRN_RKNN_LIBRARY`.
const DEFAULT_LIBRARY: &str = "librknnrt.so";

thread_local! {
    /// The runtime [`with_runtime`] names for the opens on this thread.
    static LIBRARY: RefCell<Option<OsString>> = const { RefCell::new(None) };
}

/// Runs `open` with `library` as the runtime every [`RknnBackend::open`] it
/// makes on the calling thread loads, `librknnrt.so` from the search path for
/// `None`, in place of `CAIRN_RKNN_LIBRARY`.
///
/// For the NIF, which cannot read the variable: the BEAM keeps its own copy of
/// the environment and does not write it back to libc's, so a path the VM set
/// is not in `std::env`. The VM's value arrives as an argument instead. A
/// process of its own, like the probe binary, reads its real environment.
pub fn with_runtime<T>(library: Option<OsString>, open: impl FnOnce() -> T) -> T {
    struct Restore(Option<OsString>);

    impl Drop for Restore {
        fn drop(&mut self) {
            LIBRARY.set(self.0.take());
        }
    }

    let library = library.unwrap_or_else(|| OsString::from(DEFAULT_LIBRARY));
    let _restore = Restore(LIBRARY.replace(Some(library)));
    open()
}

/// The runtime [`RknnBackend::open`] loads on this thread.
pub(crate) fn runtime() -> OsString {
    LIBRARY
        .with_borrow(Clone::clone)
        .or_else(|| std::env::var_os("CAIRN_RKNN_LIBRARY"))
        .unwrap_or_else(|| OsString::from(DEFAULT_LIBRARY))
}

/// This backend as `Cairn.Rockchip.Board.backends/0` mirrors it.
///
/// Dynamic shapes: rknn-toolkit2 compiles to a fixed input geometry, so there
/// is nothing to leave dynamic. Fused NMS is the conservative reading: core's
/// `docs/npu-backends.md` establishes the ban for QNN only, and no source it
/// cites puts an NMS op on the RKNN NPU either. Refusing an export we may not
/// be able to run costs an operator a profile edit; accepting one that
/// silently does not run costs a deployment.
static RKNN: Descriptor = Descriptor {
    name: "rknn",
    capabilities: Capabilities {
        supports_fused_nms: false,
        supports_dynamic_shapes: false,
        artifact: ".rknn",
    },
};

/// How many contexts of the model the engine holds, each a slot a camera's
/// pass can run on while another's runs; every one after the first is a
/// duplicate of it where the runtime can make one ([`Backend::sibling`]).
/// The canary's probe-load makes as many ([`cli_provider`]). The NPU runs
/// one job at a time, so a context only fills the CPU part of another's pass:
/// two held five yolox_s 640 cameras and three six, and at `schedutil` a fourth
/// held no more than three (`docs/evidence/rk3566-capacity-20261126.md`).
pub const CONTEXTS: usize = 3;

type Open = fn(&Path, &SessionOptions) -> Result<Box<dyn Backend>>;

/// `--backend rknn` for the engine NIFs.
pub fn provider() -> Provider {
    engine_provider(|model, options| Ok(Box::new(RknnBackend::open(model, options)?)))
}

/// The engine's provider over `open`, which the tests point at stubs.
fn engine_provider(open: Open) -> Provider {
    Provider::new(&RKNN, open).with_contexts(CONTEXTS)
}

/// `--backend rknn` for [`cairn_detect::cli::run`], which the canary's
/// probe-load runs. The binary runs every pass on one context, but its open
/// first makes the engine's other [`CONTEXTS`] the way the engine does and
/// drops them: a runtime that fails or crashes making or destroying a
/// further context must do so in the canary's process, not at the VM's boot.
/// No pass runs while more than one is alive, so that is still the VM's to
/// find.
pub fn cli_provider() -> Provider {
    Provider::new(&RKNN, |model, options| {
        cli_open(|| RknnBackend::open(model, options))
    })
}

/// [`cli_provider`]'s open over `open`, which the tests point at stubs.
fn cli_open(open: impl Fn() -> Result<RknnBackend>) -> Result<Box<dyn Backend>> {
    Ok(Box::new(RknnBackend::rehearsed(CONTEXTS, open)?))
}

fn check(call: &str, code: c_int) -> Result<()> {
    if code != 0 {
        bail!("{call} returned {code} ({})", sys::code_name(code));
    }
    Ok(())
}

/// A mem descriptor the runtime returned on a [`Session`]'s context.
struct MemPtr(NonNull<sys::TensorMem>);

// SAFETY: the descriptor is only read, and handed back to the runtime, by
// calls on the context that owns it; `MemPtr` is not `Sync`, so neither is a
// `Session`, and no two threads hold a reference to it at once.
unsafe impl Send for MemPtr {}

/// One live `rknn_context` and the mems created on it, all destroyed on drop.
struct Session {
    library: sys::Library,
    ctx: sys::Context,
    /// Input mems, by [`InputMem`].
    mems: Vec<MemPtr>,
    /// One per output in the model's order when the open bound them
    /// ([`Fetch::Int8`]), else none.
    output_mems: Vec<MemPtr>,
    /// The artifact bytes `rknn_init` was handed. rk.py keeps its copy for the
    /// context's lifetime and the API does not say the runtime copies it, so
    /// this one is freed only after `rknn_destroy`. A duplicate holds its
    /// parent's ([`duplicate`]): the API does not say whether it reads them
    /// either, and shared they outlive whichever of the two goes last.
    model: Arc<Vec<u8>>,
}

impl Session {
    /// # Safety
    /// `T` must be the struct `cmd` writes.
    unsafe fn query<T>(&self, cmd: c_int, info: &mut T) -> Result<()> {
        let size = std::mem::size_of::<T>() as u32;
        // SAFETY: `ctx` is live, and `info` is a `T` of `size` bytes, the
        // struct the caller vouches `cmd` fills.
        let code = unsafe { (self.library.query)(self.ctx, cmd, ptr::from_mut(info).cast(), size) };
        check(&format!("rknn_query({cmd})"), code)
    }

    fn input_attr(&self, index: u32) -> Result<sys::TensorAttr> {
        // SAFETY: the input-attr command fills a tensor attr.
        unsafe { self.attr(sys::QUERY_INPUT_ATTR, index) }
    }

    fn output_attr(&self, index: u32) -> Result<sys::TensorAttr> {
        // SAFETY: the output-attr command fills a tensor attr.
        unsafe { self.attr(sys::QUERY_OUTPUT_ATTR, index) }
    }

    /// # Safety
    /// `cmd` must be a command that fills a tensor attr.
    unsafe fn attr(&self, cmd: c_int, index: u32) -> Result<sys::TensorAttr> {
        let mut attr = sys::TensorAttr::zeroed();
        attr.index = index;
        // SAFETY: the caller vouches `cmd` fills a tensor attr.
        unsafe { self.query(cmd, &mut attr) }?;
        Ok(attr)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // A mem is freed through its context, so the mems go first. One
        // exists only where the mem entry points loaded.
        if let Ok(api) = &self.library.mem {
            for mem in self.mems.drain(..).chain(self.output_mems.drain(..)) {
                // SAFETY: a mem the runtime returned on the live `ctx`,
                // destroyed once, here.
                let code = unsafe { (api.destroy_mem)(self.ctx, mem.0.as_ptr()) };
                if code != 0 {
                    cairn_detect::note!(
                        "rknn: rknn_destroy_mem returned {code} ({})",
                        sys::code_name(code)
                    );
                }
            }
        }
        // SAFETY: `ctx` came from a successful `rknn_init` or
        // `rknn_dup_context` and is destroyed once, here; no output borrowed
        // from it outlives the backend.
        let code = unsafe { (self.library.destroy)(self.ctx) };
        if code != 0 {
            cairn_detect::note!(
                "rknn: rknn_destroy returned {code} ({})",
                sys::code_name(code)
            );
        }
    }
}

/// An output as the run serves it.
struct OutputMeta {
    name: String,
    dims: Vec<i64>,
    elems: usize,
}

/// Where a context's outputs are read from after `rknn_run`.
enum Fetch {
    /// `rknn_outputs_get` with `want_float`.
    Float,
    /// The bound output mems, with each output's zero point and scale, and
    /// the input mem the frames are copied into: beside bound output mems a
    /// frame must reach the run through a bound input mem, not
    /// `rknn_inputs_set` (see [`int8_outputs`]).
    Int8 {
        quant: Vec<(i32, f32)>,
        input: InputMem,
    },
}

/// How an open may read a model's outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputPath {
    /// From bound output mems as int8 where the model qualifies, else as
    /// floats.
    Auto,
    /// Always `rknn_outputs_get` as floats, no output mem made: a reference
    /// to compare the int8 path against on the board.
    Float,
}

/// `Send` through `MemPtr`'s `unsafe impl` alone: the context is an
/// integer handle, the output mems are `MemPtr`s, and a float run's output
/// pointers live in the `RunOutputs` that borrows it.
///
/// Two backends run at once on two contexts, from two threads, with nothing
/// mutable between them: each has its own context, mems, held input and
/// output buffers. What a duplicate shares with its parent is the entry
/// points, which are plain addresses, and the artifact bytes, which nothing
/// here touches after `rknn_init`. That the runtime runs several contexts at
/// once is the board's finding (the probe's `--contexts`), not the API's.
pub struct RknnBackend {
    session: Session,
    /// For a duplicate's messages, which name the artifact as an open's do.
    artifact: PathBuf,
    io: ModelIo,
    input_size: InputSize,
    outputs: Vec<OutputMeta>,
    /// What the open was asked for, which a duplicate is opened with too.
    path: OutputPath,
    fetch: Fetch,
    /// The native input attr, queried at the first use.
    native: Option<sys::TensorAttr>,
    /// The last [`RknnBackend::set_input`]'s tensor, whose bytes the runtime
    /// was handed or copied into the input mem, until the next
    /// [`RknnBackend::infer`] takes it.
    held: Option<InputTensor>,
    /// The input mem `rknn_set_io_mem` bound last, so a frame for
    /// [`Fetch::Int8`]'s own mem rebinds it only after the probe bound
    /// another.
    bound_input: Option<InputMem>,
}

/// An input mem the backend created; it destroys every one before its
/// context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InputMem(usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemSync {
    ToDevice,
    FromDevice,
}

impl Backend for RknnBackend {
    fn open(model: &Path, _: &SessionOptions) -> Result<Self> {
        Self::with_library(sys::Library::load(&runtime())?, model)
    }

    fn descriptor(&self) -> &'static Descriptor {
        &RKNN
    }

    fn io(&self) -> &ModelIo {
        &self.io
    }

    fn run(&mut self, input: InputTensor) -> Result<Box<dyn Tensors + '_>> {
        self.set_input(input)?;
        // The API does not say when the runtime is done with the bytes, so
        // they live until the outputs are fetched.
        let _input = self.infer()?;
        self.outputs()
    }

    /// `rknn_dup_context` of this context, for the engine's next slot. On a
    /// runtime without the entry point `None`, and the engine opens the
    /// artifact again: a context of its own, as the probe's
    /// `--context-mode load` makes, at a full load's memory, so that is said.
    ///
    /// The engine drops its slots back to front, so every duplicate is
    /// destroyed before the context it was made from. On the board both
    /// orders were clean (the probe's `--destroy-order`), but the API does
    /// not say a duplicate may outlive its parent, and duplicates first is
    /// the order that asks nothing of it.
    fn sibling(&mut self) -> Result<Option<Box<dyn Backend>>> {
        if let Err(missing) = &self.session.library.dup_context {
            cairn_detect::note!("rknn: {missing}; this context is another load of the artifact");
            return Ok(None);
        }
        Ok(Some(Box::new(duplicate(self)?)))
    }
}

impl RknnBackend {
    /// The frame's bytes to the runtime: on the int8 output path copied into
    /// its input mem and synced to the device, as the P4-T4 spike handed
    /// them, else through `rknn_inputs_set`. The API does not say the
    /// runtime has copied them by the time `rknn_inputs_set` returns, so the
    /// backend holds them until [`Self::infer`] takes them, either way.
    pub fn set_input(&mut self, mut input: InputTensor) -> Result<()> {
        let bytes = check_input(&mut input, self.input_size)?;
        if let Fetch::Int8 { input: mem, .. } = self.fetch {
            let ptr = self.mem(mem)?;
            // SAFETY: a live descriptor; mems are destroyed only on drop.
            let (virt, size) = unsafe { (ptr.as_ref().virt_addr, ptr.as_ref().size) };
            // Checked at open: `virt` is non-null and `size` the packed
            // input's, which `check_input` has just held `bytes` to.
            debug_assert!(!virt.is_null() && size as usize >= bytes.len());
            // SAFETY: the runtime's host mapping of the mem, at least
            // `bytes.len()` long, which nothing else writes outside a run.
            unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), virt.cast::<u8>(), bytes.len()) };
            self.sync_input(mem, MemSync::ToDevice)?;
            if self.bound_input != Some(mem) {
                self.bind_input(mem)?;
            }
            self.held = Some(input);
            return Ok(());
        }
        let (library, ctx) = (&self.session.library, self.session.ctx);
        let size = u32::try_from(bytes.len()).context("rknn input over 4 GiB")?;
        let mut set = sys::Input {
            index: 0,
            buf: bytes.as_mut_ptr().cast(),
            size,
            pass_through: 0,
            type_: sys::TENSOR_UINT8,
            fmt: sys::TENSOR_NHWC,
        };
        // SAFETY: one input, as `ctx` was checked to have at open; `buf` is
        // `size` bytes of `input`, which `held` keeps until `infer` has
        // called `rknn_run` (moving the tensor does not move its bytes).
        check("rknn_inputs_set", unsafe {
            (library.inputs_set)(ctx, 1, &mut set)
        })?;
        self.held = Some(input);
        Ok(())
    }

    /// `rknn_run`, blocking. Takes the last [`Self::set_input`]'s tensor and
    /// hands it back when the run succeeds; a failed run drops it.
    pub fn infer(&mut self) -> Result<Option<InputTensor>> {
        let held = self.held.take();
        // SAFETY: `ctx` is live; a null extend is the blocking run.
        check("rknn_run", unsafe {
            (self.session.library.run)(self.session.ctx, ptr::null_mut())
        })?;
        Ok(held)
    }

    /// The outputs as the open settled: each output mem synced from the
    /// device, or `rknn_outputs_get` with the buffers checked and released
    /// when the result drops.
    pub fn outputs(&mut self) -> Result<Box<dyn Tensors + '_>> {
        if let Fetch::Int8 { quant, .. } = &self.fetch {
            // Here, inside `run`, not in `get_i8`: the detector times `run`,
            // and without the sync the CPU can read the codes of an earlier
            // run (seen on the board by the P4-T4 spike).
            let api = self.mem_api()?;
            for mem in &self.session.output_mems {
                // SAFETY: a live mem of the live `ctx`; the mode is a plain
                // value.
                check("rknn_mem_sync", unsafe {
                    (api.mem_sync)(self.session.ctx, mem.0.as_ptr(), sys::MEM_SYNC_FROM_DEVICE)
                })?;
            }
            let floats = quant.iter().map(|_| OnceCell::new()).collect();
            return Ok(Box::new(MemOutputs {
                backend: self,
                quant,
                floats,
            }));
        }
        let (library, ctx) = (&self.session.library, self.session.ctx);
        let mut outs: Vec<sys::Output> = (0..self.outputs.len() as u32)
            .map(|index| sys::Output {
                want_float: 1,
                is_prealloc: 0,
                index,
                buf: ptr::null_mut(),
                size: 0,
            })
            .collect();
        // SAFETY: `outs` is one entry per output the context reported.
        check("rknn_outputs_get", unsafe {
            (library.outputs_get)(ctx, outs.len() as u32, outs.as_mut_ptr(), ptr::null_mut())
        })?;
        // From here the runtime owns buffers only `rknn_outputs_release`
        // frees, so the guard that calls it exists before anything can fail.
        // A failed `rknn_outputs_get` builds no guard and releases nothing,
        // as rk.py does: whether the runtime hands back anything to free on
        // that path is not documented.
        let run = RunOutputs {
            backend: self,
            outs,
        };
        for (out, meta) in run.outs.iter().zip(&run.backend.outputs) {
            if out.buf.is_null() {
                bail!(
                    "rknn_outputs_get returned no buffer for output {:?}",
                    meta.name
                );
            }
            if !(out.buf as usize).is_multiple_of(std::mem::align_of::<f32>()) {
                bail!(
                    "rknn_outputs_get returned a misaligned buffer for output {:?}",
                    meta.name
                );
            }
            if meta.elems.checked_mul(4) != Some(out.size as usize) {
                bail!(
                    "rknn_outputs_get returned {} bytes for output {:?}, whose {:?} is {} f32 values",
                    out.size,
                    meta.name,
                    meta.dims,
                    meta.elems
                );
            }
        }
        Ok(Box::new(run))
    }
}

impl RknnBackend {
    /// [`Backend::open`] over a runtime already loaded, so the runtime's path
    /// is chosen in one place. No [`SessionOptions`]: none of it is this
    /// runtime's — the artifact folds its input's quantisation in, and its
    /// outputs' is in their own attrs.
    pub fn with_library(library: sys::Library, model: &Path) -> Result<Self> {
        Self::with_outputs(library, model, OutputPath::Auto)
    }

    /// [`Self::with_library`] reading the outputs as `path` says.
    pub fn with_outputs(library: sys::Library, model: &Path, path: OutputPath) -> Result<Self> {
        // An unbounded read of a stream or a growing file would exhaust a
        // board's memory, so the read is capped at the size the open file
        // reports.
        let reading = || format!("reading artifact {}", model.display());
        let too_big = || anyhow::anyhow!("artifact {} is over 4 GiB", model.display());
        let mut file = std::fs::File::open(model).with_context(reading)?;
        let metadata = file.metadata().with_context(reading)?;
        if !metadata.is_file() {
            bail!("artifact {} is not a regular file", model.display());
        }
        if u32::try_from(metadata.len()).is_err() {
            return Err(too_big());
        }
        let mut bytes = Vec::new();
        (&mut file)
            .take(metadata.len() + 1)
            .read_to_end(&mut bytes)
            .with_context(reading)?;
        if bytes.len() as u64 > metadata.len() {
            bail!("artifact {} grew while it was read", model.display());
        }
        // `rknn_init` reads `model` as a file path when size is 0.
        if bytes.is_empty() {
            bail!("artifact {} is empty", model.display());
        }
        let len = u32::try_from(bytes.len()).map_err(|_| too_big())?;
        let mut ctx: sys::Context = 0;
        // SAFETY: `bytes` is `len` bytes, non-zero (so `model` is read as
        // bytes, not a path), and outlives the context (it moves into the
        // `Session` that destroys it); flag 0 and a null extend are rk.py's
        // call.
        check("rknn_init", unsafe {
            (library.init)(
                &mut ctx,
                bytes.as_mut_ptr().cast::<c_void>(),
                len,
                0,
                ptr::null_mut(),
            )
        })
        .with_context(|| format!("loading artifact {}", model.display()))?;
        let session = Session {
            library,
            ctx,
            mems: Vec::new(),
            output_mems: Vec::new(),
            model: Arc::new(bytes),
        };

        let mut sdk = sys::SdkVersion::zeroed();
        // SAFETY: the SDK-version command fills an `SdkVersion`.
        unsafe { session.query(sys::QUERY_SDK_VERSION, &mut sdk) }?;
        cairn_detect::note!(
            "rknn: api {} driver {}",
            c_text(&sdk.api_version),
            c_text(&sdk.drv_version),
        );
        Self::describe(session, model, path)
    }

    /// `open`'s backend, after making `contexts - 1` more the way the engine
    /// makes its slots' backends — by [`Backend::sibling`], or by `open` again
    /// where that gives none — and dropping them back to front, as the engine
    /// drops its slots.
    fn rehearsed(contexts: usize, open: impl Fn() -> Result<Self>) -> Result<Self> {
        let mut first = open()?;
        let mut rest: Vec<Box<dyn Backend>> = Vec::new();
        let made = (1..contexts).try_for_each(|_| {
            let next = match first.sibling()? {
                Some(sibling) => sibling,
                None => Box::new(open()?),
            };
            rest.push(next);
            Ok(())
        });
        while let Some(sibling) = rest.pop() {
            drop(sibling);
        }
        made.map(|()| first)
    }

    /// The backend over `session`, from what its own context reports.
    fn describe(session: Session, model: &Path, path: OutputPath) -> Result<Self> {
        let mut num = sys::IoNum::default();
        // SAFETY: the in/out-count command fills an `IoNum`.
        unsafe { session.query(sys::QUERY_IN_OUT_NUM, &mut num) }?;
        if num.n_input != 1 || num.n_output == 0 {
            bail!(
                "artifact {} has {} inputs and {} outputs; a detector takes one input and \
                 reads at least one output",
                model.display(),
                num.n_input,
                num.n_output
            );
        }
        let input = session.input_attr(0)?;
        let attrs = (0..num.n_output)
            .map(|index| session.output_attr(index))
            .collect::<Result<Vec<_>>>()?;
        let (io, input_size, outputs) = model_io(model, &input, &attrs)?;
        let mut backend = Self {
            session,
            artifact: model.to_path_buf(),
            io,
            input_size,
            outputs,
            path,
            fetch: Fetch::Float,
            native: None,
            held: None,
            bound_input: None,
        };
        let quant = int8_outputs(&attrs).filter(|_| path == OutputPath::Auto);
        match (quant, &backend.session.library.mem) {
            (Some(quant), Ok(_)) => match backend.packed_input() {
                // Before any mem: the whole model then stays on the floats.
                Err(e) => {
                    cairn_detect::note!(
                        "rknn: {e:#}, which the int8 outputs' input mem needs; they are \
                         fetched as floats"
                    );
                }
                Ok(_) => {
                    let input = backend.bind_own_input()?;
                    backend.bind_outputs(&attrs)?;
                    backend.fetch = Fetch::Int8 { quant, input };
                }
            },
            (Some(_), Err(missing)) => {
                cairn_detect::note!("rknn: {missing}; the int8 outputs are fetched as floats");
            }
            (None, _) => {}
        }
        Ok(backend)
    }

    /// [`Fetch::Int8`]'s input mem, made and bound. A mem without a host
    /// mapping is refused: the frames are copied in through it.
    fn bind_own_input(&mut self) -> Result<InputMem> {
        let mem = self.create_input()?;
        // SAFETY: a live descriptor; mems are destroyed only on drop.
        if unsafe { self.mem(mem)?.as_ref() }.virt_addr.is_null() {
            bail!("rknn_create_mem returned the input mem without a host mapping");
        }
        self.bind_input(mem)?;
        Ok(mem)
    }

    /// An output mem per output, bound under its plain attr, NCHW INT8, which
    /// asks the runtime to convert from the native NC1HWC2 into the dense
    /// layout [`RawI8`] lends. That it writes exactly that was observed for
    /// the YOLOv9 split heads at 640 on the RK3566 (the P4-T4 spike), not
    /// promised by the API. Each mem is the session's before it is checked,
    /// so a failure part-way destroys what was made, once.
    fn bind_outputs(&mut self, attrs: &[sys::TensorAttr]) -> Result<()> {
        let api = self.mem_api()?.clone();
        for (attr, meta) in attrs.iter().zip(&self.outputs) {
            // Type and format are already INT8 and NCHW (`int8_outputs`);
            // pass-through would hand over the native layout unconverted.
            let mut attr = *attr;
            attr.pass_through = 0;
            let elems = u32::try_from(meta.elems).context("rknn output over 4 GiB")?;
            // The attr's two sizes disagree for some outputs (a padded
            // `size_with_stride`), and the API does not say which the runtime
            // writes to, so the mem holds the larger; only `elems` is lent.
            let size = attr.size.max(attr.size_with_stride).max(elems);
            // SAFETY: `ctx` is live; a size is all the call takes.
            let mem = unsafe { (api.create_mem)(self.session.ctx, size) };
            let mem = NonNull::new(mem).context("rknn_create_mem returned no mem")?;
            self.session.output_mems.push(MemPtr(mem));
            // SAFETY: a descriptor the runtime just returned, live until drop.
            let (given, virt) = unsafe { (mem.as_ref().size, mem.as_ref().virt_addr) };
            if given < size || virt.is_null() {
                bail!(
                    "rknn_create_mem returned a {given}-byte mem at {virt:?} for output {:?}, \
                     which needs {size} bytes",
                    meta.name
                );
            }
            // A refusal fails the open rather than falling back to floats:
            // the outputs already bound would stay bound, and
            // `rknn_outputs_get` beside bound output mems has never run.
            // SAFETY: a live mem of the live `ctx` and a live attr, both read
            // during the call.
            check("rknn_set_io_mem", unsafe {
                (api.set_io_mem)(self.session.ctx, mem.as_ptr(), &mut attr)
            })
            .with_context(|| format!("binding output {:?}", meta.name))?;
        }
        Ok(())
    }

    /// `int8` when runs read the output mems, `float` when they call
    /// `rknn_outputs_get`.
    pub fn output_path(&self) -> &'static str {
        match self.fetch {
            Fetch::Int8 { .. } => "int8",
            Fetch::Float => "float",
        }
    }

    /// The index of the output the artifact calls `name`.
    fn output_index(&self, name: &str) -> Result<usize> {
        self.outputs
            .iter()
            .position(|meta| meta.name == name)
            .with_context(|| format!("the artifact has no output {name:?}"))
    }

    /// The input attr `rknn_query` reports for the NPU's own layout.
    pub fn native_input(&mut self) -> Result<sys::TensorAttr> {
        if let Some(attr) = self.native {
            return Ok(attr);
        }
        // SAFETY: the native-input-attr command fills a tensor attr.
        let attr = unsafe { self.session.attr(sys::QUERY_NATIVE_INPUT_ATTR, 0) }?;
        self.native = Some(attr);
        Ok(attr)
    }

    fn mem_api(&self) -> Result<&sys::MemApi> {
        self.session
            .library
            .mem
            .as_ref()
            .map_err(|missing| anyhow::anyhow!("{missing}"))
    }

    fn mem(&self, mem: InputMem) -> Result<NonNull<sys::TensorMem>> {
        let found = self.session.mems.get(mem.0).map(|m| m.0);
        found.with_context(|| format!("no input mem {}", mem.0))
    }

    /// The native input's `size_with_stride`, refused unless its rows are
    /// packed RGB888, as an RGA slot's are.
    fn packed_input(&mut self) -> Result<u32> {
        let attr = self.native_input()?;
        let InputSize { w, h } = self.input_size;
        let packed = w * h * 3;
        let row_ok = attr.w_stride == 0 || attr.w_stride as usize == w;
        if !row_ok || attr.size_with_stride as usize != packed {
            bail!(
                "the native input is not packed {w}x{h} RGB888: w_stride {} (want 0 or {w}), \
                 size_with_stride {} (want {packed})",
                attr.w_stride,
                attr.size_with_stride
            );
        }
        Ok(attr.size_with_stride)
    }

    /// Owns what `call` returned before checking it, so a mem refused here
    /// is still destroyed.
    fn keep(&mut self, call: &str, mem: *mut sys::TensorMem, size: u32) -> Result<InputMem> {
        let mem = NonNull::new(mem).with_context(|| format!("{call} returned no mem"))?;
        self.session.mems.push(MemPtr(mem));
        // SAFETY: a descriptor the runtime just returned, live until drop.
        let given = unsafe { mem.as_ref() }.size;
        if given < size {
            bail!("{call} returned a {given}-byte mem for a {size}-byte input");
        }
        Ok(InputMem(self.session.mems.len() - 1))
    }

    /// The dma-buf `fd`, mapped at `virt`, wrapped as an input mem
    /// (`rknn_create_mem_from_fd`).
    ///
    /// # Safety
    /// `fd` and a mapping of at least the input's size at `virt` must stay
    /// valid until the backend drops. The runtime is never asked to write an
    /// input, so the mapping may be read-only. Whether `rknn_destroy_mem`
    /// closes `fd` is not documented.
    pub unsafe fn import_input(&mut self, fd: RawFd, virt: *mut c_void) -> Result<InputMem> {
        let size = self.packed_input()?;
        let create = self.mem_api()?.create_mem_from_fd;
        // SAFETY: `ctx` is live; the caller vouches for `fd` and `virt`.
        let mem = unsafe { create(self.session.ctx, fd, virt, size, 0) };
        self.keep("rknn_create_mem_from_fd", mem, size)
    }

    /// An input mem the runtime allocates (`rknn_create_mem`).
    pub fn create_input(&mut self) -> Result<InputMem> {
        let size = self.packed_input()?;
        let create = self.mem_api()?.create_mem;
        // SAFETY: `ctx` is live; a size is all the call takes.
        let mem = unsafe { create(self.session.ctx, size) };
        self.keep("rknn_create_mem", mem, size)
    }

    /// `mem`'s dma-buf and the input's `size_with_stride`: for a
    /// [`Self::create_input`] mem the runtime's fd, for an imported one the
    /// caller's own. Valid while the backend lives, never to be closed here;
    /// dup it to keep it.
    pub fn input_fd(&self, mem: InputMem) -> Result<(BorrowedFd<'_>, usize)> {
        let ptr = self.mem(mem)?;
        // SAFETY: a live descriptor; mems are destroyed only on drop.
        let mem_ref = unsafe { ptr.as_ref() };
        let (fd, size) = (mem_ref.fd, self.native.map_or(0, |a| a.size_with_stride));
        if fd < 0 {
            bail!("input mem {} has no fd ({fd})", mem.0);
        }
        // SAFETY: the runtime's open descriptor, closed only by
        // `rknn_destroy_mem`, which runs on drop, after this borrow ends.
        Ok((unsafe { BorrowedFd::borrow_raw(fd) }, size as usize))
    }

    /// `rknn_set_io_mem` of `mem` as the input, typed UINT8 NHWC with no
    /// pass-through, as `zcin.py` bound it.
    pub fn bind_input(&mut self, mem: InputMem) -> Result<()> {
        let mut attr = self.native_input()?;
        attr.type_ = sys::TENSOR_UINT8;
        attr.fmt = sys::TENSOR_NHWC;
        attr.pass_through = 0;
        let (ptr, api) = (self.mem(mem)?, self.mem_api()?);
        // SAFETY: a live mem of the live `ctx` and a live attr, both read
        // during the call.
        check("rknn_set_io_mem", unsafe {
            (api.set_io_mem)(self.session.ctx, ptr.as_ptr(), &mut attr)
        })?;
        self.bound_input = Some(mem);
        Ok(())
    }

    /// `rknn_mem_sync` of `mem`.
    pub fn sync_input(&mut self, mem: InputMem, mode: MemSync) -> Result<()> {
        let mode = match mode {
            MemSync::ToDevice => sys::MEM_SYNC_TO_DEVICE,
            MemSync::FromDevice => sys::MEM_SYNC_FROM_DEVICE,
        };
        let (ptr, api) = (self.mem(mem)?, self.mem_api()?);
        // SAFETY: a live mem of the live `ctx`; the mode is a plain value.
        check("rknn_mem_sync", unsafe {
            (api.mem_sync)(self.session.ctx, ptr.as_ptr(), mode)
        })
    }
}

/// `rknn_dup_context` of `parent`, then its own attrs queried and its own
/// outputs and mems, as an opened backend's. The runtime is not asked
/// whether a duplicate needs its parent alive, so that is the caller's
/// destroy order; the artifact bytes it may need are shared with it.
fn duplicate(parent: &RknnBackend) -> Result<RknnBackend> {
    let model = &parent.artifact;
    let duplicating = || format!("duplicating the context of artifact {}", model.display());
    let library = &parent.session.library;
    let dup = *library
        .dup_context
        .as_ref()
        .map_err(|missing| anyhow::anyhow!("{missing}"))?;
    // A copy: the prototype takes the parent by pointer, and the runtime
    // writing to it would otherwise lose the handle `parent` destroys.
    let (mut from, mut ctx): (sys::Context, sys::Context) = (parent.session.ctx, 0);
    // SAFETY: two live `Context`s, the first a live context's handle.
    check("rknn_dup_context", unsafe { dup(&mut from, &mut ctx) }).with_context(duplicating)?;
    // Not destroyed twice: the parent's handle is the parent's alone.
    if ctx == parent.session.ctx {
        bail!("rknn_dup_context returned its parent's handle");
    }
    let session = Session {
        library: library.clone(),
        ctx,
        mems: Vec::new(),
        output_mems: Vec::new(),
        model: Arc::clone(&parent.session.model),
    };
    if from != parent.session.ctx {
        bail!("rknn_dup_context rewrote its input context");
    }
    let backend = RknnBackend::describe(session, model, parent.path).with_context(duplicating)?;
    if backend.input_size != parent.input_size || backend.io.outputs != parent.io.outputs {
        bail!("rknn_dup_context's context reports other attrs than its parent");
    }
    Ok(backend)
}

/// How the probe's `--contexts` opens its contexts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextMode {
    /// One `rknn_init` of the artifact per context.
    Load,
    /// One `rknn_init`, the rest `rknn_dup_context` of it.
    Dup(DestroyOrder),
}

/// Which goes first when a [`ContextMode::Dup`] set is destroyed: the API
/// does not say whether a duplicate outlives its parent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DestroyOrder {
    DupFirst,
    ParentFirst,
}

/// Contexts of one artifact for the probe's `--contexts`, destroyed in the
/// [`DestroyOrder`] asked for. The engine's slots are never this: it makes
/// them through [`Backend::sibling`] and destroys them duplicates first.
pub struct Contexts {
    /// Every context; the first is the one `rknn_init` made first, the
    /// parent in [`ContextMode::Dup`].
    backends: Vec<RknnBackend>,
    mode: ContextMode,
}

impl Contexts {
    /// Over the runtime [`RknnBackend::open`] would load on this thread.
    pub fn open(model: &Path, count: usize, mode: ContextMode, path: OutputPath) -> Result<Self> {
        Self::with_library(sys::Library::load(&runtime())?, model, count, mode, path)
    }

    fn with_library(
        library: sys::Library,
        model: &Path,
        count: usize,
        mode: ContextMode,
        path: OutputPath,
    ) -> Result<Self> {
        if count == 0 {
            bail!("no contexts asked for");
        }
        if let (ContextMode::Dup(_), Err(missing)) = (mode, &library.dup_context) {
            bail!("{missing}");
        }
        let first = RknnBackend::with_outputs(library.clone(), model, path)?;
        // Built before any other context, so a failure part-way is torn down
        // in the asked-for order too.
        let mut contexts = Self {
            backends: vec![first],
            mode,
        };
        for _ in 1..count {
            let next = match mode {
                ContextMode::Load => RknnBackend::with_outputs(library.clone(), model, path)?,
                ContextMode::Dup(_) => duplicate(&contexts.backends[0])?,
            };
            contexts.backends.push(next);
        }
        Ok(contexts)
    }

    /// The first, the parent in [`ContextMode::Dup`].
    pub fn first(&mut self) -> &mut RknnBackend {
        &mut self.backends[0]
    }

    /// Every context, the first first, each lent to one borrower at a time.
    pub fn all(&mut self) -> &mut [RknnBackend] {
        &mut self.backends
    }
}

impl Drop for Contexts {
    fn drop(&mut self) {
        if self.mode == ContextMode::Dup(DestroyOrder::DupFirst) {
            self.backends.truncate(1);
        }
        self.backends.clear();
    }
}

/// A run's outputs, in the runtime's buffers until drop releases them.
struct RunOutputs<'a> {
    backend: &'a RknnBackend,
    outs: Vec<sys::Output>,
}

impl Tensors for RunOutputs<'_> {
    fn get(&self, name: &str) -> Result<Raw<'_>> {
        #[cfg(test)]
        GETS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let index = self.backend.output_index(name)?;
        let meta = &self.backend.outputs[index];
        // SAFETY: `outputs` checked this buffer is non-null, f32-aligned and
        // exactly `elems` f32s before returning `self`, and the runtime keeps
        // it until `rknn_outputs_release`, which only drop calls — and drop
        // cannot run while this borrow of `self` lives.
        let values =
            unsafe { std::slice::from_raw_parts(self.outs[index].buf as *const f32, meta.elems) };
        Ok(Raw {
            dims: meta.dims.clone(),
            values,
        })
    }

    fn get_i8(&self, name: &str) -> Result<Option<RawI8<'_>>> {
        self.backend.output_index(name).map(|_| None)
    }
}

impl Drop for RunOutputs<'_> {
    fn drop(&mut self) {
        let session = &self.backend.session;
        // SAFETY: `outs` is exactly what a successful `rknn_outputs_get`
        // filled, released once, here.
        let code = unsafe {
            (session.library.outputs_release)(
                session.ctx,
                self.outs.len() as u32,
                self.outs.as_mut_ptr(),
            )
        };
        if code != 0 {
            cairn_detect::note!(
                "rknn: rknn_outputs_release returned {code} ({})",
                sys::code_name(code)
            );
        }
    }
}

/// How many times either [`Tensors::get`] here ran, so a test can tell a
/// frame decoded from int8 from one that fell back to floats.
#[cfg(test)]
static GETS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// A run's outputs in the context's output mems, synced from the device.
struct MemOutputs<'a> {
    backend: &'a RknnBackend,
    quant: &'a [(i32, f32)],
    /// [`Tensors::get`]'s values, made at its first ask for each output,
    /// which the detector makes only for a frame it does not decode from
    /// int8.
    floats: Vec<OnceCell<Vec<f32>>>,
}

impl MemOutputs<'_> {
    fn codes(&self, index: usize) -> RawI8<'_> {
        let meta = &self.backend.outputs[index];
        let mem = self.backend.session.output_mems[index].0;
        let (zero_point, scale) = self.quant[index];
        // SAFETY: `bind_outputs` checked the mem holds at least `elems` bytes
        // at a non-null `virt_addr`, live until the session drops. Assumed,
        // as the API does not say: the runtime writes a bound output only
        // inside `rknn_run` on its context, which takes the backend mutably,
        // and this borrows it for as long as the codes live.
        let codes =
            unsafe { std::slice::from_raw_parts(mem.as_ref().virt_addr.cast::<i8>(), meta.elems) };
        RawI8::new(meta.dims.clone(), codes, zero_point, scale)
    }
}

impl Tensors for MemOutputs<'_> {
    fn get(&self, name: &str) -> Result<Raw<'_>> {
        #[cfg(test)]
        GETS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let index = self.backend.output_index(name)?;
        let codes = self.codes(index);
        let values = self.floats[index]
            .get_or_init(|| codes.values.iter().map(|&q| codes.dequantize(q)).collect());
        Ok(Raw {
            dims: codes.dims,
            values,
        })
    }

    fn get_i8(&self, name: &str) -> Result<Option<RawI8<'_>>> {
        Ok(Some(self.codes(self.backend.output_index(name)?)))
    }
}

/// The text of a fixed `char` array, which a foreign runtime may leave
/// without its NUL.
fn c_text(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// An attr's dims, refusing a rank its own array cannot hold.
fn attr_dims(attr: &sys::TensorAttr) -> Result<&[u32]> {
    attr.dims.get(..attr.n_dims as usize).with_context(|| {
        format!(
            "tensor {:?} reports {} dims, more than {}",
            c_text(&attr.name),
            attr.n_dims,
            sys::MAX_DIMS
        )
    })
}

/// Each output's zero point and scale when every output is reported 4-D
/// NCHW INT8 under affine quantization, which is when the backend may bind
/// output mems and lend int8 codes; `None` puts the whole model on
/// `rknn_outputs_get` (a 3-D head such as YOLOX's, an NHWC output whose dims
/// the NCHW binding would contradict, or one output of another type or
/// quantization). All or none, because the split decode takes all six int8
/// or none.
///
/// Beside the bound output mems the frame goes in through a bound input mem
/// ([`RknnBackend::set_input`]), as the P4-T4 spike handed it. Handed to
/// `rknn_inputs_set` instead (librknnrt 2.3.2 on the RK3566, 2026-11-30),
/// the output mems read back the same codes whatever the frame (v9-t 640
/// and 640x384, by the probe's hashes), where an input mem bound from the
/// slot, or one the runtime made, gave codes that follow it; and on v9-t,
/// v9-s, v9-m, yolov8n and yolo26n every frame's codes stood up to 128
/// steps from the float fetch's. `rknn_outputs_get` beside bound output
/// mems has not run.
fn int8_outputs(attrs: &[sys::TensorAttr]) -> Option<Vec<(i32, f32)>> {
    let int8 = |a: &sys::TensorAttr| {
        a.n_dims == 4
            && a.fmt == sys::TENSOR_NCHW
            && a.type_ == sys::TENSOR_INT8
            && a.qnt_type == sys::TENSOR_QNT_AFFINE_ASYMMETRIC
    };
    attrs
        .iter()
        .map(|a| int8(a).then_some((a.zp, a.scale)))
        .collect()
}

/// What the artifact's attrs say, as [`ModelIo`] and the geometry the run
/// checks against.
fn model_io(
    model: &Path,
    input: &sys::TensorAttr,
    outputs: &[sys::TensorAttr],
) -> Result<(ModelIo, InputSize, Vec<OutputMeta>)> {
    let artifact = model.display();
    if input.fmt != sys::TENSOR_NHWC || input.type_ != sys::TENSOR_INT8 {
        bail!(
            "artifact {artifact} takes {} {} input; this backend feeds NHWC INT8 artifacts \
             (rknn-toolkit2 quantized, mean/std folded in)",
            sys::format_name(input.fmt),
            sys::type_name(input.type_)
        );
    }
    let size = match *attr_dims(input)? {
        [1, h, w, 3] if h > 0 && w > 0 => InputSize {
            w: w as usize,
            h: h as usize,
        },
        ref dims => bail!("artifact {artifact} input is {dims:?}; this backend feeds [1, H, W, 3]"),
    };
    let outputs = outputs
        .iter()
        .map(|attr| {
            let name = c_text(&attr.name);
            let dims: Vec<i64> = attr_dims(attr)?.iter().map(|&d| i64::from(d)).collect();
            if dims.is_empty() || dims.contains(&0) {
                bail!("artifact {artifact} output {name:?} is {dims:?}");
            }
            let elems = dims
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d as usize))
                .with_context(|| format!("artifact {artifact} output {name:?} is {dims:?}"))?;
            Ok(OutputMeta { name, dims, elems })
        })
        .collect::<Result<Vec<_>>>()?;
    let io = ModelIo {
        input_name: c_text(&input.name),
        declared_input_size: Some(size),
        declared_input_batch: Some(1),
        outputs: outputs
            .iter()
            .map(|meta| Declared {
                name: meta.name.clone(),
                dims: Some(meta.dims.clone()),
            })
            .collect(),
        input_element: InputElement::U8Pixels,
        u8_outputs: Vec::new(),
        input_layout: TensorLayout::Nhwc,
    };
    Ok((io, size, outputs))
}

/// The one input shape this artifact takes, checked here because librknnrt
/// does not: handed NCHW uint8 through `rknn_inputs_set` it returns 0 and
/// runs the previous frame again (observed on the board).
fn check_input(input: &mut InputTensor, size: InputSize) -> Result<&mut [u8]> {
    let want = [1, size.h as i64, size.w as i64, 3];
    if input.layout != TensorLayout::Nhwc || input.shape != want {
        bail!(
            "rknn input must be NHWC {want:?}, got {:?} {:?}",
            input.layout,
            input.shape
        );
    }
    let TensorValues::U8(bytes) = &mut input.values else {
        bail!("rknn input must be u8 pixel bytes, got f32");
    };
    if bytes.len() != size.tensor_len() {
        bail!(
            "rknn input must be {} bytes, got {}",
            size.tensor_len(),
            bytes.len()
        );
    }
    Ok(bytes)
}

/// The stubs are the probe's tests' too, for its `--contexts` run.
#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::atomic::{
        AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering::SeqCst,
    };
    use std::sync::{Condvar, Mutex, MutexGuard};
    use std::thread::ThreadId;
    use std::time::Duration;

    /// The descriptor's values, in the form `Cairn.Rockchip.Board.backends/0`
    /// mirrors; [`RKNN`]'s note says which are established and which are a
    /// conservative reading. A change here is a change to what a profile may
    /// declare, not a refactor.
    #[test]
    fn the_descriptor_pins_what_a_profile_may_declare() {
        assert_eq!(RKNN.name, "rknn");
        assert!(!RKNN.capabilities.supports_fused_nms);
        assert!(!RKNN.capabilities.supports_dynamic_shapes);
        assert_eq!(
            RKNN.capabilities.to_string(),
            "artifact=.rknn fused-nms=no dynamic-shapes=no"
        );
    }

    /// The engine's `--backend` and the probe binary's, as the canary passes
    /// it: `rknn` is this provider and the core names stay the core's.
    #[test]
    fn the_provider_answers_its_own_name_and_no_other() {
        use cairn_detect::infer::{select, BackendKind, Selected};

        for providers in [[provider()], [cli_provider()]] {
            assert!(matches!(
                select("rknn", &providers),
                Ok(Selected::Provided(p)) if std::ptr::eq(p.descriptor, &RKNN)
            ));
            assert!(matches!(
                select("ort", &providers),
                Ok(Selected::Core(BackendKind::Ort))
            ));
            let err = match select("tensorrt", &providers) {
                Ok(_) => panic!("an unknown name selected a backend"),
                Err(err) => err.to_string(),
            };
            assert!(err.ends_with("(rknn, ort, qnn)"), "{err}");
        }
    }

    /// The binary asks core for one backend; its open makes [`CONTEXTS`]
    /// contexts itself and keeps the first.
    #[test]
    fn the_engine_holds_contexts_and_the_binary_rehearses_as_many() {
        assert_eq!(provider().contexts, CONTEXTS);
        assert_eq!(cli_provider().contexts, 1);

        let _guard = stubs();
        let path = std::env::temp_dir().join(format!("rknn-cli-{}.rknn", std::process::id()));
        std::fs::write(&path, b"stub").unwrap();
        let kept = cli_open(|| RknnBackend::with_library(stub_library(), &path));
        std::fs::remove_file(&path).unwrap();
        let kept = kept.unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!(called_on("rknn_dup_context").len(), CONTEXTS - 1);
        assert_eq!(called_on("rknn_destroy").len(), CONTEXTS - 1);
        drop(kept);
        assert_eq!(called_on("rknn_destroy").last(), Some(&PARENT));
    }

    fn attr(fmt: c_int, type_: c_int, dims: &[u32], name: &[u8]) -> sys::TensorAttr {
        let mut attr = sys::TensorAttr::zeroed();
        attr.fmt = fmt;
        attr.type_ = type_;
        attr.n_dims = dims.len() as u32;
        attr.dims[..dims.len()].copy_from_slice(dims);
        attr.name[..name.len()].copy_from_slice(name);
        attr
    }

    fn input(dims: &[u32]) -> sys::TensorAttr {
        attr(sys::TENSOR_NHWC, sys::TENSOR_INT8, dims, b"images\0")
    }

    fn output(name: &[u8], dims: &[u32]) -> sys::TensorAttr {
        attr(sys::TENSOR_NCHW, sys::TENSOR_FLOAT16, dims, name)
    }

    fn err<T>(result: Result<T>) -> String {
        match result {
            Ok(_) => panic!("accepted"),
            Err(err) => format!("{err:#}"),
        }
    }

    /// Without the environment, which `lib.rs`'s one test owns.
    #[test]
    fn with_runtime_names_the_runtime_and_restores_the_outer_one() {
        with_runtime(None, || {
            assert_eq!(runtime(), DEFAULT_LIBRARY);
            assert_eq!(with_runtime(Some("/inner.so".into()), runtime), "/inner.so");
            assert_eq!(runtime(), DEFAULT_LIBRARY);
        });
        assert_eq!(LIBRARY.with_borrow(Clone::clone), None);
    }

    #[test]
    fn attrs_map_to_a_pixel_byte_nhwc_model_io() {
        let outs = [
            output(b"dets\0", &[1, 300, 4]),
            output(b"labels\0", &[1, 300, 91]),
        ];
        let (io, size, metas) =
            model_io(Path::new("m.rknn"), &input(&[1, 384, 640, 3]), &outs).unwrap();
        assert_eq!(size, InputSize { w: 640, h: 384 });
        assert_eq!(io.input_name, "images");
        assert_eq!(io.declared_input_size, Some(size));
        assert_eq!(io.declared_input_batch, Some(1));
        assert_eq!(io.input_element, InputElement::U8Pixels);
        assert_eq!(io.input_layout, TensorLayout::Nhwc);
        assert!(io.u8_outputs.is_empty());
        // The model's own order, which a single-output layout reads from.
        let names: Vec<_> = io.outputs.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(names, ["dets", "labels"]);
        assert_eq!(io.outputs[1].dims, Some(vec![1, 300, 91]));
        assert_eq!(metas[1].elems, 300 * 91);
    }

    #[test]
    fn a_split_export_reports_its_nine_rank_four_outputs_in_order() {
        let names = [
            "box0", "cls0", "sum0", "box1", "cls1", "sum1", "box2", "cls2", "sum2",
        ];
        let channels = [64, 80, 1];
        let outs: Vec<_> = names
            .iter()
            .enumerate()
            .map(|(i, name)| {
                let side = 80 >> (i / 3);
                let text = format!("{name}\0");
                output(text.as_bytes(), &[1, channels[i % 3], side, side])
            })
            .collect();
        let (io, _, metas) =
            model_io(Path::new("m.rknn"), &input(&[1, 640, 640, 3]), &outs).unwrap();
        let got: Vec<_> = io.outputs.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(got, names);
        assert_eq!(io.outputs[3].dims, Some(vec![1, 64, 40, 40]));
        assert_eq!(io.outputs[8].dims, Some(vec![1, 1, 20, 20]));
        assert_eq!(metas[4].elems, 80 * 40 * 40);
    }

    #[test]
    fn an_input_that_is_not_nhwc_int8_is_refused_by_what_it_is() {
        let outs = [output(b"output\0", &[1, 84, 85])];
        let nchw = attr(sys::TENSOR_NCHW, sys::TENSOR_INT8, &[1, 3, 64, 64], b"x\0");
        let msg = err(model_io(Path::new("m.rknn"), &nchw, &outs));
        assert!(msg.contains("m.rknn") && msg.contains("NCHW INT8"), "{msg}");
        let fp16 = attr(
            sys::TENSOR_NHWC,
            sys::TENSOR_FLOAT16,
            &[1, 64, 64, 3],
            b"x\0",
        );
        let msg = err(model_io(Path::new("m.rknn"), &fp16, &outs));
        assert!(msg.contains("NHWC FP16"), "{msg}");
        for dims in [
            &[1, 64, 64][..],
            &[1, 64, 64, 4],
            &[2, 64, 64, 3],
            &[1, 0, 64, 3],
        ] {
            let msg = err(model_io(Path::new("m.rknn"), &input(dims), &outs));
            assert!(msg.contains("[1, H, W, 3]"), "{dims:?}: {msg}");
        }
    }

    /// Attrs come from a foreign runtime: nonsense in them is an error, not a
    /// panic.
    #[test]
    fn malformed_attrs_are_errors() {
        let good_in = input(&[1, 64, 64, 3]);
        let mut deep = input(&[1, 64, 64, 3]);
        deep.n_dims = 17;
        assert!(err(model_io(Path::new("m.rknn"), &deep, &[])).contains("17 dims"));

        let mut deep = output(b"o\0", &[1, 84, 85]);
        deep.n_dims = u32::MAX;
        assert!(err(model_io(Path::new("m.rknn"), &good_in, &[deep])).contains("dims"));
        let zero = output(b"o\0", &[1, 0, 85]);
        assert!(err(model_io(Path::new("m.rknn"), &good_in, &[zero])).contains("\"o\""));
        let rankless = output(b"o\0", &[]);
        assert!(err(model_io(Path::new("m.rknn"), &good_in, &[rankless])).contains("\"o\""));

        // A name filling its array with no NUL is read to the end.
        let unterminated = output(&[b'a'; sys::MAX_NAME_LEN], &[1, 84, 85]);
        let (io, ..) = model_io(Path::new("m.rknn"), &good_in, &[unterminated]).unwrap();
        assert_eq!(io.outputs[0].name, "a".repeat(sys::MAX_NAME_LEN));
    }

    #[test]
    fn only_nhwc_u8_bytes_of_the_opened_size_pass_the_input_check() {
        let size = InputSize { w: 6, h: 4 };
        let bytes = || TensorValues::U8(vec![0; 6 * 4 * 3]);
        let mut ok = InputTensor::new(size, TensorLayout::Nhwc, bytes());
        assert_eq!(check_input(&mut ok, size).unwrap().len(), 72);

        let mut nchw = InputTensor::new(size, TensorLayout::Nchw, bytes());
        assert!(err(check_input(&mut nchw, size)).contains("NHWC"));
        let mut swapped = InputTensor::new(InputSize { w: 4, h: 6 }, TensorLayout::Nhwc, bytes());
        assert!(err(check_input(&mut swapped, size)).contains("NHWC"));
        let mut short = InputTensor::new(size, TensorLayout::Nhwc, TensorValues::U8(vec![0; 71]));
        assert!(err(check_input(&mut short, size)).contains("72 bytes"));
        let mut float =
            InputTensor::new(size, TensorLayout::Nhwc, TensorValues::F32(vec![0.0; 72]));
        assert!(err(check_input(&mut float, size)).contains("f32"));
    }

    // The stubs' counters and knobs are process-global, so every test using
    // them holds `STUBS` for its whole body. What a context holds between
    // calls is in `PER_CTX`, by handle, as a runtime holds it.
    static STUBS: Mutex<()> = Mutex::new(());
    static RELEASED: AtomicUsize = AtomicUsize::new(0);
    static DESTROYED: AtomicUsize = AtomicUsize::new(0);
    static N_INPUT: AtomicU32 = AtomicU32::new(1);
    static N_OUTPUT: AtomicU32 = AtomicU32::new(1);
    /// `[h, w]` of the `[1, h, w, 3]` input every context reports.
    static INPUT_HW: Mutex<[u32; 2]> = Mutex::new([4, 6]);
    static OUTPUT_DIMS: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    /// The size `rknn_outputs_get` reports, if not its buffer's.
    static OUT_BYTES: AtomicU32 = AtomicU32::new(0);
    static RUN_CODE: AtomicI32 = AtomicI32::new(0);
    static INITS: AtomicUsize = AtomicUsize::new(0);
    static CALLS: Mutex<Vec<String>> = Mutex::new(Vec::new());
    static SET_INPUT: Mutex<Option<SetInput>> = Mutex::new(None);
    static NATIVE_W_STRIDE: AtomicU32 = AtomicU32::new(0);
    static NATIVE_SIZE: AtomicU32 = AtomicU32::new(72);
    static CREATE_NULL: AtomicBool = AtomicBool::new(false);
    /// The fd of the one create that returns no mem, -1 for none.
    static CREATE_NULL_AT: AtomicI32 = AtomicI32::new(-1);
    /// The fd of the one mem made with a null `virt_addr`, -1 for none.
    static NULL_VIRT_AT: AtomicI32 = AtomicI32::new(-1);
    static SYNC_CODE: AtomicI32 = AtomicI32::new(0);
    /// The sync mode [`SYNC_CODE`] applies to, -1 for both directions.
    static SYNC_FAIL_MODE: AtomicI32 = AtomicI32::new(-1);
    static SET_IO_CODE: AtomicI32 = AtomicI32::new(0);
    /// [`SET_IO_CODE`] for output bindings alone.
    static SET_IO_OUTPUT_CODE: AtomicI32 = AtomicI32::new(0);
    static NEXT_FD: AtomicI32 = AtomicI32::new(0);
    static MEM_SHORT: AtomicU32 = AtomicU32::new(0);
    /// The fd of the one mem `MEM_SHORT` applies to, -1 for every mem.
    static MEM_SHORT_AT: AtomicI32 = AtomicI32::new(-1);
    /// Per context, for the tests that open more than one: `CALLS` cannot
    /// tell them apart.
    static BY_CTX: Mutex<Vec<(sys::Context, &str)>> = Mutex::new(Vec::new());
    static RUN_THREADS: Mutex<Vec<(sys::Context, ThreadId)>> = Mutex::new(Vec::new());
    static LOADS: AtomicU64 = AtomicU64::new(0);
    static DUPS: AtomicU64 = AtomicU64::new(0);
    static DUP_CODE: AtomicI32 = AtomicI32::new(0);
    /// How many duplicates succeed before `DUP_CODE` applies.
    static DUP_FAIL_FROM: AtomicU64 = AtomicU64::new(0);
    static PER_CTX: Mutex<BTreeMap<sys::Context, CtxState>> = Mutex::new(BTreeMap::new());
    /// The outputs every context reports, when set; else `N_OUTPUT` copies
    /// of one FP16 `output` of `OUTPUT_DIMS`.
    static STUB_OUTPUTS: Mutex<Vec<sys::TensorAttr>> = Mutex::new(Vec::new());
    /// Every output mem `rknn_set_io_mem` bound and not yet destroyed.
    static BOUND: Mutex<Vec<Bound>> = Mutex::new(Vec::new());
    /// Each context's bound input mem, by address, until destroyed.
    static BOUND_INPUT: Mutex<BTreeMap<sys::Context, usize>> = Mutex::new(BTreeMap::new());
    /// What the last run wrote to each bound mem, by address, which only a
    /// sync from the device makes visible at its `virt_addr`.
    static DEVICE: Mutex<BTreeMap<usize, Vec<i8>>> = Mutex::new(BTreeMap::new());
    /// Every mem created and not yet destroyed, by address.
    static LIVE_MEMS: Mutex<BTreeSet<usize>> = Mutex::new(BTreeSet::new());
    static DOUBLE_DESTROYS: AtomicUsize = AtomicUsize::new(0);
    /// Each `rknn_outputs_get` entry's `want_float`.
    static WANT_FLOAT: Mutex<Vec<u8>> = Mutex::new(Vec::new());
    /// How many `rknn_run`s must be inside at once before any returns; 0 for
    /// none. A run that waits `GATE_BOUND` without seeing them all fails.
    static RUN_GATE: AtomicUsize = AtomicUsize::new(0);
    static ARRIVED: Mutex<usize> = Mutex::new(0);
    static ARRIVAL: Condvar = Condvar::new();
    const GATE_BOUND: Duration = Duration::from_secs(10);
    /// What `stub_init` hands out first, the next load one more; a duplicate
    /// is numbered from `FIRST_DUP`.
    pub(crate) const PARENT: sys::Context = 7;
    pub(crate) const FIRST_DUP: sys::Context = 1000;

    /// One context's input and the output buffers it lent, if any are out.
    #[derive(Default)]
    struct CtxState {
        input: Vec<u8>,
        out: Option<Vec<Box<[f32]>>>,
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Bound {
        ctx: sys::Context,
        output: usize,
        mem: usize,
        type_: c_int,
        fmt: c_int,
        pass_through: u8,
    }

    struct SetInput {
        n_inputs: u32,
        index: u32,
        size: u32,
        pass_through: u8,
        type_: c_int,
        fmt: c_int,
        bytes: Vec<u8>,
    }

    fn call(name: impl Into<String>) {
        CALLS.lock().unwrap().push(name.into());
    }

    fn on(ctx: sys::Context, name: &'static str) {
        BY_CTX.lock().unwrap().push((ctx, name));
    }

    pub(crate) fn stubs() -> MutexGuard<'static, ()> {
        let guard = STUBS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        RELEASED.store(0, SeqCst);
        DESTROYED.store(0, SeqCst);
        INITS.store(0, SeqCst);
        CALLS.lock().unwrap().clear();
        *SET_INPUT.lock().unwrap() = None;
        N_INPUT.store(1, SeqCst);
        N_OUTPUT.store(1, SeqCst);
        *INPUT_HW.lock().unwrap() = [4, 6];
        *OUTPUT_DIMS.lock().unwrap() = vec![1, 2, 3];
        OUT_BYTES.store(0, SeqCst);
        RUN_CODE.store(0, SeqCst);
        NATIVE_W_STRIDE.store(0, SeqCst);
        NATIVE_SIZE.store(72, SeqCst);
        CREATE_NULL.store(false, SeqCst);
        CREATE_NULL_AT.store(-1, SeqCst);
        NULL_VIRT_AT.store(-1, SeqCst);
        SYNC_CODE.store(0, SeqCst);
        SYNC_FAIL_MODE.store(-1, SeqCst);
        SET_IO_CODE.store(0, SeqCst);
        SET_IO_OUTPUT_CODE.store(0, SeqCst);
        NEXT_FD.store(0, SeqCst);
        MEM_SHORT.store(0, SeqCst);
        MEM_SHORT_AT.store(-1, SeqCst);
        BY_CTX.lock().unwrap().clear();
        RUN_THREADS.lock().unwrap().clear();
        LOADS.store(0, SeqCst);
        DUPS.store(0, SeqCst);
        DUP_CODE.store(0, SeqCst);
        DUP_FAIL_FROM.store(0, SeqCst);
        PER_CTX.lock().unwrap().clear();
        RUN_GATE.store(0, SeqCst);
        *ARRIVED.lock().unwrap() = 0;
        STUB_OUTPUTS.lock().unwrap().clear();
        BOUND.lock().unwrap().clear();
        BOUND_INPUT.lock().unwrap().clear();
        DEVICE.lock().unwrap().clear();
        LIVE_MEMS.lock().unwrap().clear();
        DOUBLE_DESTROYS.store(0, SeqCst);
        WANT_FLOAT.lock().unwrap().clear();
        guard
    }

    fn reported_outputs() -> Vec<sys::TensorAttr> {
        let set = STUB_OUTPUTS.lock().unwrap().clone();
        if !set.is_empty() {
            return set;
        }
        let one = output(b"output\0", &OUTPUT_DIMS.lock().unwrap());
        vec![one; N_OUTPUT.load(SeqCst) as usize]
    }

    fn elems(attr: &sys::TensorAttr) -> usize {
        attr_dims(attr).unwrap().iter().product::<u32>() as usize
    }

    fn quantized(attr: &sys::TensorAttr) -> bool {
        attr.type_ == sys::TENSOR_INT8 && attr.qnt_type == sys::TENSOR_QNT_AFFINE_ASYMMETRIC
    }

    /// Code `i` of output `k` after a run on `input`: its byte `i + k`, less
    /// 128, so each output differs and a code tracks its own frame.
    fn stub_code(input: &[u8], k: usize, i: usize) -> i8 {
        input.get(i + k).map_or(0, |&b| b.wrapping_sub(128) as i8)
    }

    /// Value `i` of output `k` as `rknn_outputs_get` hands it back as a
    /// float: an int8 output's code dequantized, else byte `i + k`.
    fn stub_value(input: &[u8], attr: &sys::TensorAttr, k: usize, i: usize) -> f32 {
        if quantized(attr) {
            let code = stub_code(input, k, i);
            RawI8::new(Vec::new(), &[], attr.zp, attr.scale).dequantize(code)
        } else {
            input.get(i + k).map_or(0.0, |&b| f32::from(b))
        }
    }

    unsafe extern "C" fn stub_init(
        ctx: *mut sys::Context,
        _: *mut c_void,
        _: u32,
        _: u32,
        _: *mut c_void,
    ) -> c_int {
        INITS.fetch_add(1, SeqCst);
        // SAFETY: `with_library` passes the address of a live `Context`.
        unsafe { *ctx = PARENT + LOADS.fetch_add(1, SeqCst) };
        0
    }

    unsafe extern "C" fn stub_dup_context(from: *mut sys::Context, to: *mut sys::Context) -> c_int {
        // SAFETY: `duplicate` passes two live `Context`s.
        let from = unsafe { *from };
        on(from, "rknn_dup_context");
        let code = if DUPS.load(SeqCst) < DUP_FAIL_FROM.load(SeqCst) {
            0
        } else {
            DUP_CODE.load(SeqCst)
        };
        if code == 0 {
            // SAFETY: as above.
            unsafe { *to = FIRST_DUP + DUPS.fetch_add(1, SeqCst) };
        }
        code
    }

    unsafe extern "C" fn stub_destroy(ctx: sys::Context) -> c_int {
        on(ctx, "rknn_destroy");
        call("rknn_destroy");
        DESTROYED.fetch_add(1, SeqCst);
        0
    }

    unsafe extern "C" fn stub_query(
        ctx: sys::Context,
        cmd: c_int,
        info: *mut c_void,
        _: u32,
    ) -> c_int {
        on(ctx, "rknn_query");
        // SAFETY: `Session::query` passes a live struct of the type `cmd`
        // fills, which is the one written here.
        unsafe {
            match cmd {
                sys::QUERY_SDK_VERSION => {
                    let mut sdk = sys::SdkVersion::zeroed();
                    sdk.api_version[..3].copy_from_slice(b"1.0");
                    sdk.drv_version[..3].copy_from_slice(b"2.0");
                    *info.cast() = sdk;
                }
                sys::QUERY_IN_OUT_NUM => {
                    *info.cast() = sys::IoNum {
                        n_input: N_INPUT.load(SeqCst),
                        n_output: reported_outputs().len() as u32,
                    };
                }
                sys::QUERY_INPUT_ATTR => {
                    let [h, w] = *INPUT_HW.lock().unwrap();
                    *info.cast() = input(&[1, h, w, 3]);
                }
                sys::QUERY_OUTPUT_ATTR => {
                    let index = (*info.cast::<sys::TensorAttr>()).index;
                    let Some(&attr) = reported_outputs().get(index as usize) else {
                        return -1;
                    };
                    *info.cast() = sys::TensorAttr { index, ..attr };
                }
                sys::QUERY_NATIVE_INPUT_ATTR => {
                    let mut native = input(&[1, 4, 6, 3]);
                    native.w_stride = NATIVE_W_STRIDE.load(SeqCst);
                    native.size_with_stride = NATIVE_SIZE.load(SeqCst);
                    *info.cast() = native;
                }
                _ => return -1,
            }
        }
        0
    }

    unsafe extern "C" fn stub_inputs_set(
        ctx: sys::Context,
        n_inputs: u32,
        input: *mut sys::Input,
    ) -> c_int {
        on(ctx, "rknn_inputs_set");
        call("rknn_inputs_set");
        // SAFETY: `set_input` passes one live `Input`.
        let input = unsafe { &*input };
        // SAFETY: its `buf` is `size` bytes the backend holds past the call.
        let bytes =
            unsafe { std::slice::from_raw_parts(input.buf.cast::<u8>(), input.size as usize) };
        PER_CTX.lock().unwrap().entry(ctx).or_default().input = bytes.to_vec();
        *SET_INPUT.lock().unwrap() = Some(SetInput {
            n_inputs,
            index: input.index,
            size: input.size,
            pass_through: input.pass_through,
            type_: input.type_,
            fmt: input.fmt,
            bytes: bytes.to_vec(),
        });
        0
    }

    unsafe extern "C" fn stub_run(ctx: sys::Context, _: *mut c_void) -> c_int {
        on(ctx, "rknn_run");
        RUN_THREADS
            .lock()
            .unwrap()
            .push((ctx, std::thread::current().id()));
        call("rknn_run");
        let gate = RUN_GATE.load(SeqCst);
        if gate > 0 {
            let mut arrived = ARRIVED.lock().unwrap();
            *arrived += 1;
            ARRIVAL.notify_all();
            let (_arrived, waited) = ARRIVAL
                .wait_timeout_while(arrived, GATE_BOUND, |n| *n < gate)
                .unwrap();
            if waited.timed_out() {
                return -2;
            }
        }
        let code = RUN_CODE.load(SeqCst);
        if code == 0 {
            // A bound input mem is read at its host buffer, which is what
            // the run then answers, `rknn_outputs_get` included.
            let from_mem = BOUND_INPUT.lock().unwrap().get(&ctx).map(|&mem| {
                // SAFETY: a live `stub_mem` box and its host buffer.
                let mem = unsafe { &*(mem as *const sys::TensorMem) };
                // SAFETY: `virt_addr` holds `size` bytes.
                unsafe { std::slice::from_raw_parts(mem.virt_addr.cast::<u8>(), mem.size as usize) }
                    .to_vec()
            });
            let mut per_ctx = PER_CTX.lock().unwrap();
            let state = per_ctx.entry(ctx).or_default();
            if let Some(bytes) = &from_mem {
                state.input = bytes.clone();
            }
            let input = state.input.clone();
            drop(per_ctx);
            // Observed with librknnrt 2.3.2 on the RK3566 (2026-11-30): a
            // frame handed over by `rknn_inputs_set` beside bound output
            // mems leaves those mems as they were, every frame the same
            // codes, where a bound input mem gets them written.
            if from_mem.is_none() {
                return code;
            }
            let outputs = reported_outputs();
            let bound: Vec<Bound> = BOUND.lock().unwrap().clone();
            for b in bound.iter().filter(|b| b.ctx == ctx) {
                let n = elems(&outputs[b.output]);
                let codes = (0..n).map(|i| stub_code(&input, b.output, i)).collect();
                DEVICE.lock().unwrap().insert(b.mem, codes);
            }
        }
        code
    }

    unsafe extern "C" fn stub_outputs_get(
        ctx: sys::Context,
        n: u32,
        outs: *mut sys::Output,
        _: *mut c_void,
    ) -> c_int {
        on(ctx, "rknn_outputs_get");
        call("rknn_outputs_get");
        // Every output from this context's last input ([`stub_value`]): what
        // a context returns is its own input's, and nobody else's.
        let reported = reported_outputs();
        let mut per_ctx = PER_CTX.lock().unwrap();
        let state = per_ctx.entry(ctx).or_default();
        let given = OUT_BYTES.load(SeqCst);
        let mut lent = Vec::new();
        for j in 0..n as usize {
            // SAFETY: `outputs` passes `n` live `Output`s; each buffer is
            // boxed in `PER_CTX` until its release.
            let out = unsafe { &mut *outs.add(j) };
            WANT_FLOAT.lock().unwrap().push(out.want_float);
            let k = out.index as usize;
            let attr = &reported[k];
            let mut values: Box<[f32]> = (0..elems(attr))
                .map(|i| stub_value(&state.input, attr, k, i))
                .collect();
            out.buf = values.as_mut_ptr().cast();
            out.size = if given == 0 {
                values.len() as u32 * 4
            } else {
                given
            };
            lent.push(values);
        }
        if state.out.is_some() {
            return -1;
        }
        state.out = Some(lent);
        0
    }

    unsafe extern "C" fn stub_outputs_release(
        ctx: sys::Context,
        _: u32,
        _: *mut sys::Output,
    ) -> c_int {
        on(ctx, "rknn_outputs_release");
        call("rknn_outputs_release");
        // Counted only when this context had lent buffers, so a release on
        // the wrong context shows in the count.
        let lent = PER_CTX
            .lock()
            .unwrap()
            .get_mut(&ctx)
            .and_then(|s| s.out.take());
        if lent.is_none() {
            return -9;
        }
        RELEASED.fetch_add(1, SeqCst);
        0
    }

    /// A boxed descriptor over a zeroed host buffer of its size, whose fd
    /// numbers it so the log tells mems apart.
    fn stub_mem(ctx: sys::Context, call_name: &str, size: u32) -> *mut sys::TensorMem {
        on(ctx, "rknn_create_mem");
        let fd = NEXT_FD.fetch_add(1, SeqCst);
        call(format!("{call_name} {size} -> {fd}"));
        if CREATE_NULL.load(SeqCst) || CREATE_NULL_AT.load(SeqCst) == fd {
            return ptr::null_mut();
        }
        // SAFETY: null pointers and zeros are valid for every field.
        let mut mem: sys::TensorMem = unsafe { std::mem::zeroed() };
        let at = MEM_SHORT_AT.load(SeqCst);
        let short = if at < 0 || at == fd {
            MEM_SHORT.load(SeqCst)
        } else {
            0
        };
        (mem.fd, mem.size) = (fd, size - short);
        if NULL_VIRT_AT.load(SeqCst) != fd {
            let host: Box<[u8]> = vec![0; mem.size as usize].into();
            mem.virt_addr = Box::into_raw(host).cast();
        }
        let mem = Box::into_raw(Box::new(mem));
        LIVE_MEMS.lock().unwrap().insert(mem as usize);
        mem
    }

    unsafe extern "C" fn stub_create_mem(ctx: sys::Context, size: u32) -> *mut sys::TensorMem {
        stub_mem(ctx, "rknn_create_mem", size)
    }

    unsafe extern "C" fn stub_create_mem_from_fd(
        ctx: sys::Context,
        fd: c_int,
        _: *mut c_void,
        size: u32,
        _: c_int,
    ) -> *mut sys::TensorMem {
        stub_mem(ctx, &format!("rknn_create_mem_from_fd({fd})"), size)
    }

    unsafe extern "C" fn stub_destroy_mem(ctx: sys::Context, mem: *mut sys::TensorMem) -> c_int {
        on(ctx, "rknn_destroy_mem");
        // Counted instead of freed, so a second destroy fails a test rather
        // than the process.
        if !LIVE_MEMS.lock().unwrap().remove(&(mem as usize)) {
            DOUBLE_DESTROYS.fetch_add(1, SeqCst);
            return -1;
        }
        DEVICE.lock().unwrap().remove(&(mem as usize));
        BOUND.lock().unwrap().retain(|b| b.mem != mem as usize);
        BOUND_INPUT
            .lock()
            .unwrap()
            .retain(|_, m| *m != mem as usize);
        // SAFETY: a live `stub_mem` box and its host buffer, freed once.
        let mem = unsafe { Box::from_raw(mem) };
        if !mem.virt_addr.is_null() {
            let host = ptr::slice_from_raw_parts_mut(mem.virt_addr.cast::<u8>(), mem.size as usize);
            // SAFETY: as above.
            drop(unsafe { Box::from_raw(host) });
        }
        call(format!("rknn_destroy_mem {}", mem.fd));
        0
    }

    unsafe extern "C" fn stub_set_io_mem(
        ctx: sys::Context,
        mem: *mut sys::TensorMem,
        attr: *mut sys::TensorAttr,
    ) -> c_int {
        // SAFETY: `bind_input` and `bind_outputs` pass a live mem and a live
        // attr.
        let (mem_ref, a) = unsafe { (&*mem, &*attr) };
        let (ty, fmt) = (sys::type_name(a.type_), sys::format_name(a.fmt));
        call(format!(
            "rknn_set_io_mem {} {ty} {fmt} pt{} {}",
            mem_ref.fd, a.pass_through, a.size_with_stride
        ));
        // An output is told from the input by its name, as no attr field
        // says which it is.
        let name = c_text(&a.name);
        let output = reported_outputs()
            .iter()
            .position(|o| c_text(&o.name) == name);
        let code = match (SET_IO_CODE.load(SeqCst), output) {
            (0, Some(_)) => SET_IO_OUTPUT_CODE.load(SeqCst),
            (code, _) => code,
        };
        if let (0, None) = (code, output) {
            BOUND_INPUT.lock().unwrap().insert(ctx, mem as usize);
        }
        if let (0, Some(output)) = (code, output) {
            BOUND.lock().unwrap().push(Bound {
                ctx,
                output,
                mem: mem as usize,
                type_: a.type_,
                fmt: a.fmt,
                pass_through: a.pass_through,
            });
        }
        code
    }

    unsafe extern "C" fn stub_mem_sync(
        ctx: sys::Context,
        mem: *mut sys::TensorMem,
        mode: c_int,
    ) -> c_int {
        on(ctx, "rknn_mem_sync");
        // SAFETY: `sync_input` and `outputs` pass a live mem.
        let mem_ref = unsafe { &*mem };
        call(format!("rknn_mem_sync {} {mode}", mem_ref.fd));
        let code = SYNC_CODE.load(SeqCst);
        let only = SYNC_FAIL_MODE.load(SeqCst);
        if code != 0 && (only < 0 || only == mode) {
            return code;
        }
        if mode == sys::MEM_SYNC_FROM_DEVICE {
            if let Some(codes) = DEVICE.lock().unwrap().get(&(mem as usize)) {
                // SAFETY: a bound output mem's host buffer, at least as long
                // as the output's codes.
                unsafe {
                    ptr::copy_nonoverlapping(
                        codes.as_ptr(),
                        mem_ref.virt_addr.cast::<i8>(),
                        codes.len(),
                    )
                };
            }
        }
        0
    }

    fn stub_library() -> sys::Library {
        sys::Library {
            init: stub_init,
            destroy: stub_destroy,
            query: stub_query,
            inputs_set: stub_inputs_set,
            run: stub_run,
            outputs_get: stub_outputs_get,
            outputs_release: stub_outputs_release,
            mem: Ok(sys::MemApi {
                create_mem: stub_create_mem,
                create_mem_from_fd: stub_create_mem_from_fd,
                destroy_mem: stub_destroy_mem,
                set_io_mem: stub_set_io_mem,
                mem_sync: stub_mem_sync,
            }),
            dup_context: Ok(stub_dup_context),
        }
    }

    fn open_path(path: &Path) -> Result<RknnBackend> {
        open_path_with(path, stub_library())
    }

    fn open_path_with(path: &Path, library: sys::Library) -> Result<RknnBackend> {
        RknnBackend::with_library(library, path)
    }

    fn open_stub(tag: &str) -> Result<RknnBackend> {
        open_stub_with(tag, b"stub", stub_library())
    }

    fn open_stub_with(tag: &str, artifact: &[u8], library: sys::Library) -> Result<RknnBackend> {
        let path =
            std::env::temp_dir().join(format!("rknn-stub-{}-{tag}.rknn", std::process::id()));
        std::fs::write(&path, artifact).unwrap();
        let opened = open_path_with(&path, library);
        std::fs::remove_file(&path).unwrap();
        opened
    }

    fn frame() -> InputTensor {
        let size = InputSize { w: 6, h: 4 };
        InputTensor::new(
            size,
            TensorLayout::Nhwc,
            TensorValues::U8((0..72).collect()),
        )
    }

    fn calls() -> Vec<String> {
        CALLS.lock().unwrap().clone()
    }

    #[test]
    fn a_run_serves_the_outputs_and_releases_them_once_on_drop() {
        let _guard = stubs();
        let mut backend = open_stub("happy").unwrap();
        let outputs = backend.run(frame()).unwrap();
        assert_eq!(RELEASED.load(SeqCst), 0);
        assert_eq!(calls(), ["rknn_inputs_set", "rknn_run", "rknn_outputs_get"]);
        let raw = outputs.get("output").unwrap();
        assert_eq!(raw.dims, [1, 2, 3]);
        assert_eq!(raw.values, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        assert!(err(outputs.get("missing")).contains("no output \"missing\""));
        drop(outputs);
        assert_eq!(RELEASED.load(SeqCst), 1);
        assert_eq!(
            calls(),
            [
                "rknn_inputs_set",
                "rknn_run",
                "rknn_outputs_get",
                "rknn_outputs_release"
            ]
        );
        assert_eq!(DESTROYED.load(SeqCst), 0);
        drop(backend);
        assert_eq!(DESTROYED.load(SeqCst), 1);
    }

    #[test]
    fn a_run_hands_the_runtime_the_frame_as_one_uint8_nhwc_input() {
        let _guard = stubs();
        let mut backend = open_stub("descriptor").unwrap();
        drop(backend.run(frame()).unwrap());
        // Taken, not borrowed: a failed assert below must not poison the mutex
        // for the next test.
        let set = SET_INPUT.lock().unwrap().take();
        let set = set.expect("rknn_inputs_set was not called");
        assert_eq!(set.n_inputs, 1);
        assert_eq!(set.index, 0);
        assert_eq!(set.size, 72);
        assert_eq!(set.pass_through, 0);
        assert_eq!(set.type_, sys::TENSOR_UINT8);
        assert_eq!(set.fmt, sys::TENSOR_NHWC);
        assert_eq!(set.bytes, (0..72).collect::<Vec<u8>>());
    }

    #[test]
    fn an_empty_artifact_is_refused_before_the_runtime_sees_it() {
        let _guard = stubs();
        let msg = err(open_stub_with("empty", b"", stub_library()));
        assert!(
            msg.contains("rknn-stub-") && msg.contains("is empty"),
            "{msg}"
        );
        assert_eq!(INITS.load(SeqCst), 0);
    }

    #[test]
    fn a_directory_as_the_artifact_is_refused_before_the_runtime_sees_it() {
        let _guard = stubs();
        let msg = err(open_path(&std::env::temp_dir()));
        assert!(msg.contains("is not a regular file"), "{msg}");
        assert_eq!(INITS.load(SeqCst), 0);
    }

    /// A device that streams without end reports length 0; reading it would
    /// not return.
    #[test]
    fn an_endless_stream_as_the_artifact_is_refused_before_the_runtime_sees_it() {
        let _guard = stubs();
        let msg = err(open_path(Path::new("/dev/zero")));
        assert!(msg.contains("is not a regular file"), "{msg}");
        assert_eq!(INITS.load(SeqCst), 0);
    }

    #[test]
    fn a_wrong_sized_output_buffer_is_refused_and_still_released() {
        let _guard = stubs();
        let mut backend = open_stub("size").unwrap();
        OUT_BYTES.store(20, SeqCst);
        let msg = err(backend.run(frame()));
        assert!(
            msg.contains("20 bytes") && msg.contains("\"output\""),
            "{msg}"
        );
        assert_eq!(RELEASED.load(SeqCst), 1);
    }

    #[test]
    fn a_failed_rknn_run_is_named_and_releases_nothing() {
        let _guard = stubs();
        let mut backend = open_stub("run").unwrap();
        RUN_CODE.store(-1, SeqCst);
        let msg = err(backend.run(frame()));
        assert!(
            msg.contains("rknn_run returned -1 (RKNN_ERR_FAIL)"),
            "{msg}"
        );
        assert_eq!(RELEASED.load(SeqCst), 0);
        assert_eq!(calls(), ["rknn_inputs_set", "rknn_run"]);
        assert!(backend.held.is_none());
    }

    #[test]
    fn an_artifact_that_is_not_one_in_n_out_is_refused_and_destroyed() {
        let _guard = stubs();
        for (n_input, n_output, what) in [(2, 1, "2 inputs"), (1, 0, "0 outputs")] {
            N_INPUT.store(n_input, SeqCst);
            N_OUTPUT.store(n_output, SeqCst);
            DESTROYED.store(0, SeqCst);
            let msg = err(open_stub("io"));
            assert!(msg.contains(what), "{msg}");
            assert_eq!(DESTROYED.load(SeqCst), 1, "{what}");
        }
    }

    #[test]
    fn a_bound_pass_sets_the_mem_as_uint8_nhwc_and_never_calls_inputs_set() {
        let _guard = stubs();
        let mut backend = open_stub("bound").unwrap();
        let mem = backend.create_input().unwrap();
        assert_eq!(backend.input_fd(mem).unwrap().1, 72);
        backend.sync_input(mem, MemSync::ToDevice).unwrap();
        backend.bind_input(mem).unwrap();
        assert!(backend.infer().unwrap().is_none());
        drop(backend.outputs().unwrap());
        drop(backend);
        let expected = [
            "rknn_create_mem 72 -> 0",
            "rknn_mem_sync 0 1",
            "rknn_set_io_mem 0 UINT8 NHWC pt0 72",
            "rknn_run",
            "rknn_outputs_get",
            "rknn_outputs_release",
            "rknn_destroy_mem 0",
            "rknn_destroy",
        ];
        assert_eq!(calls(), expected);
    }

    #[test]
    fn mems_are_destroyed_once_each_before_the_context_even_after_a_failed_bind() {
        let _guard = stubs();
        let mut backend = open_stub("teardown").unwrap();
        backend.create_input().unwrap();
        // SAFETY: the stub never reads the fd or the address.
        let imported = unsafe { backend.import_input(9, ptr::null_mut()) }.unwrap();
        SET_IO_CODE.store(-5, SeqCst);
        let msg = err(backend.bind_input(imported));
        assert!(msg.contains("rknn_set_io_mem returned -5"), "{msg}");
        drop(backend);
        let calls = calls();
        let teardown = ["rknn_destroy_mem 0", "rknn_destroy_mem 1", "rknn_destroy"];
        assert_eq!(calls[calls.len() - 3..], teardown, "{calls:?}");
        assert_eq!(calls[1], "rknn_create_mem_from_fd(9) 72 -> 1");
    }

    #[test]
    fn a_padded_native_input_or_a_null_mem_is_refused_by_what_it_is() {
        let _guard = stubs();
        let mut backend = open_stub("refused").unwrap();
        CREATE_NULL.store(true, SeqCst);
        assert!(err(backend.create_input()).contains("rknn_create_mem returned no mem"));
        // SAFETY: the stub never reads the fd or the address.
        let msg = err(unsafe { backend.import_input(9, ptr::null_mut()) });
        assert!(
            msg.contains("rknn_create_mem_from_fd returned no mem"),
            "{msg}"
        );

        let mut backend = open_stub("padded").unwrap();
        NATIVE_W_STRIDE.store(8, SeqCst);
        NATIVE_SIZE.store(96, SeqCst);
        let says = "not packed 6x4 RGB888: w_stride 8 (want 0 or 6), size_with_stride 96 (want 72)";
        assert!(err(backend.create_input()).contains(says));
        // SAFETY: refused before the runtime is called.
        assert!(err(unsafe { backend.import_input(9, ptr::null_mut()) }).contains(says));
        assert_eq!(NEXT_FD.load(SeqCst), 2, "a create past the refusal");
    }

    #[test]
    fn a_mem_smaller_than_the_input_is_refused_and_still_destroyed() {
        let _guard = stubs();
        let mut backend = open_stub("short").unwrap();
        MEM_SHORT.store(1, SeqCst);
        let msg = err(backend.create_input());
        assert!(
            msg.contains("returned a 71-byte mem for a 72-byte input"),
            "{msg}"
        );
        drop(backend);
        assert!(calls().contains(&"rknn_destroy_mem 0".to_string()));
    }

    #[test]
    fn a_runtime_without_the_mem_entry_points_runs_by_copy_and_names_the_missing_one() {
        let _guard = stubs();
        let library = sys::Library {
            mem: Err("the RKNN runtime stub has no rknn_create_mem".into()),
            ..stub_library()
        };
        let mut backend = open_stub_with("nomem", b"stub", library).unwrap();
        drop(backend.run(frame()).unwrap());
        assert!(err(backend.create_input()).contains("has no rknn_create_mem"));
        // SAFETY: refused before the runtime is called.
        let msg = err(unsafe { backend.import_input(9, ptr::null_mut()) });
        assert!(msg.contains("has no rknn_create_mem"), "{msg}");
        drop(backend);
        assert_eq!(calls().last().unwrap(), "rknn_destroy");
    }

    const SPLIT: [&str; 9] = [
        "box0", "cls0", "sum0", "box1", "cls1", "sum1", "box2", "cls2", "sum2",
    ];

    /// A 64x64 split head's outputs as the board reports them: NCHW INT8,
    /// affine, each with its own zero point and scale, and a
    /// `size_with_stride` past the element count, as the board's `box2` and
    /// `sum*` have.
    fn split_outputs() -> Vec<sys::TensorAttr> {
        SPLIT
            .iter()
            .enumerate()
            .map(|(k, name)| {
                let side = 8 >> (k / 3);
                let channels = [64, 80, 1][k % 3];
                let text = format!("{name}\0");
                let dims = [1, channels, side, side];
                let mut a = attr(sys::TENSOR_NCHW, sys::TENSOR_INT8, &dims, text.as_bytes());
                a.qnt_type = sys::TENSOR_QNT_AFFINE_ASYMMETRIC;
                let n = channels * side * side;
                (a.n_elems, a.size, a.size_with_stride) = (n, n, n + 8 * side);
                // Not what the backend binds: it must ask for conversion.
                a.pass_through = 1;
                (a.zp, a.scale) = match k % 3 {
                    0 => (k as i32 - 3, 0.05 + k as f32 / 100.0),
                    1 => (-128, 1.0 / 255.0),
                    _ => (-128, 0.004),
                };
                a
            })
            .collect()
    }

    fn split_model(outputs: Vec<sys::TensorAttr>) {
        *INPUT_HW.lock().unwrap() = [64, 64];
        // Packed, as the int8 path's input mem needs.
        NATIVE_SIZE.store(64 * 64 * 3, SeqCst);
        *STUB_OUTPUTS.lock().unwrap() = outputs;
    }

    fn split_bytes(seed: u8) -> Vec<u8> {
        (0..64 * 64 * 3)
            .map(|j: usize| (j as u8).wrapping_mul(7).wrapping_add(seed))
            .collect()
    }

    fn split_frame(bytes: Vec<u8>) -> InputTensor {
        InputTensor::new(
            InputSize::square(64),
            TensorLayout::Nhwc,
            TensorValues::U8(bytes),
        )
    }

    /// The codes output `k` holds after a run on `bytes`.
    fn codes_of(bytes: &[u8], k: usize) -> Vec<i8> {
        let n = elems(&split_outputs()[k]);
        (0..n).map(|i| stub_code(bytes, k, i)).collect()
    }

    fn without_mem() -> sys::Library {
        sys::Library {
            mem: Err("the RKNN runtime stub has no rknn_create_mem".into()),
            ..stub_library()
        }
    }

    #[test]
    fn a_split_head_binds_a_mem_per_output_and_lends_its_codes() {
        let _guard = stubs();
        split_model(split_outputs());
        let mut backend = open_stub("split").unwrap();
        let bound = BOUND.lock().unwrap().clone();
        let outputs: Vec<_> = bound.iter().map(|b| b.output).collect();
        assert_eq!(outputs, (0..9).collect::<Vec<_>>());
        for b in &bound {
            assert_eq!(
                (b.ctx, b.type_, b.fmt, b.pass_through),
                (PARENT, sys::TENSOR_INT8, sys::TENSOR_NCHW, 0)
            );
        }
        // The input mem first, bound UINT8 NHWC; each output mem holds the
        // larger of the attr's sizes.
        let sizes: Vec<_> = calls()
            .iter()
            .filter_map(|c| c.strip_prefix("rknn_create_mem ").map(str::to_string))
            .collect();
        assert_eq!(sizes[0], "12288 -> 0", "the packed 64x64 input");
        assert!(calls().contains(&"rknn_set_io_mem 0 UINT8 NHWC pt0 12288".to_string()));
        assert_eq!(sizes[3], "128 -> 3", "sum0: 64 codes, size_with_stride 128");

        let bytes = split_bytes(3);
        let outputs = backend.run(split_frame(bytes.clone())).unwrap();
        for absent in ["rknn_outputs_get", "rknn_inputs_set"] {
            assert!(!calls().contains(&absent.to_string()), "{absent}");
        }
        for (k, name) in SPLIT.iter().enumerate() {
            let attr = split_outputs()[k];
            let codes = outputs.get_i8(name).unwrap().expect("not lent as int8");
            let want: Vec<i64> = attr_dims(&attr)
                .unwrap()
                .iter()
                .map(|&d| i64::from(d))
                .collect();
            assert_eq!(codes.dims, want, "{name}");
            assert_eq!(codes.values.len(), elems(&attr), "{name}: C*H*W codes");
            assert_eq!(
                (codes.zero_point, codes.scale),
                (attr.zp, attr.scale),
                "{name}"
            );
            assert_eq!(codes.values, codes_of(&bytes, k), "{name}");
        }
        assert!(err(outputs.get_i8("missing")).contains("no output \"missing\""));
        assert!(err(outputs.get("missing")).contains("no output \"missing\""));
    }

    /// The stub shows a run's codes at a mem's `virt_addr` only after a sync
    /// from the device, so a run without one lends the previous run's.
    #[test]
    fn every_run_syncs_each_output_mem_from_the_device_before_lending_it() {
        let _guard = stubs();
        split_model(split_outputs());
        let mut backend = open_stub("sync").unwrap();
        for seed in [1, 2] {
            CALLS.lock().unwrap().clear();
            let bytes = split_bytes(seed);
            let outputs = backend.run(split_frame(bytes.clone())).unwrap();
            let syncs: Vec<_> = calls()
                .into_iter()
                .filter(|c| c.starts_with("rknn_mem_sync"))
                .collect();
            // The input mem to the device, then each output mem from it.
            let mut want = vec!["rknn_mem_sync 0 1".to_string()];
            want.extend((1..10).map(|fd| format!("rknn_mem_sync {fd} 2")));
            assert_eq!(syncs, want);
            for (k, name) in SPLIT.iter().enumerate() {
                let codes = outputs.get_i8(name).unwrap().unwrap();
                assert_eq!(codes.values, codes_of(&bytes, k), "{name}, frame {seed}");
            }
        }
    }

    /// `get` is the same on either path for the same run, dims included,
    /// and on the int8 path it is the lent codes dequantized, made once.
    /// Equal values are the stub's doing, which dequantizes its floats by
    /// the same formula; the board's `want_float` differs slightly from
    /// ours (the P4-T4 spike: scores by up to 7.6e-5, boxes 6.8e-3).
    #[test]
    fn get_serves_the_same_floats_and_dims_on_either_path() {
        let _guard = stubs();
        split_model(split_outputs());
        let mut int8 = open_stub("get-i8").unwrap();
        let mut float = open_stub_with("get-f32", b"stub", without_mem()).unwrap();
        assert_eq!(int8.io().outputs, float.io().outputs);
        let bytes = split_bytes(5);
        let lent = int8.run(split_frame(bytes.clone())).unwrap();
        let fetched = float.run(split_frame(bytes)).unwrap();
        for name in SPLIT {
            let (ours, theirs) = (lent.get(name).unwrap(), fetched.get(name).unwrap());
            assert_eq!(ours.dims, theirs.dims, "{name}");
            assert_eq!(ours.values, theirs.values, "{name}");
            let codes = lent.get_i8(name).unwrap().unwrap();
            assert_eq!(codes.dims, theirs.dims, "{name}");
            let dequantized: Vec<f32> = codes.values.iter().map(|&q| codes.dequantize(q)).collect();
            assert_eq!(ours.values, dequantized, "{name}");
            assert!(std::ptr::eq(ours.values, lent.get(name).unwrap().values));
            assert!(fetched.get_i8(name).unwrap().is_none(), "{name}");
        }
    }

    /// YOLOX's head is one 3-D output; int8 and affine are not enough.
    #[test]
    fn a_three_d_head_fetches_floats_as_before_and_lends_no_int8() {
        let _guard = stubs();
        let mut head = attr(
            sys::TENSOR_NCHW,
            sys::TENSOR_INT8,
            &[1, 126, 85],
            b"output\0",
        );
        head.qnt_type = sys::TENSOR_QNT_AFFINE_ASYMMETRIC;
        (head.zp, head.scale) = (-27, 0.024);
        *STUB_OUTPUTS.lock().unwrap() = vec![head];
        let mut backend = open_stub("yolox").unwrap();
        assert!(!calls().iter().any(|c| c.starts_with("rknn_create_mem")));
        assert!(BOUND.lock().unwrap().is_empty());
        let outputs = backend.run(frame()).unwrap();
        assert_eq!(calls(), ["rknn_inputs_set", "rknn_run", "rknn_outputs_get"]);
        assert_eq!(*WANT_FLOAT.lock().unwrap(), [1]);
        assert!(outputs.get_i8("output").unwrap().is_none());
        assert_eq!(outputs.get("output").unwrap().dims, [1, 126, 85]);
        assert!(err(outputs.get_i8("missing")).contains("no output \"missing\""));
    }

    #[test]
    fn a_split_head_with_one_output_that_is_not_4d_affine_int8_fetches_every_output_as_floats() {
        let _guard = stubs();
        let mut fp16 = split_outputs();
        fp16[2].type_ = sys::TENSOR_FLOAT16;
        let mut unquantized = split_outputs();
        unquantized[7].qnt_type = 0;
        let mut flat = split_outputs();
        flat[3] = sys::TensorAttr {
            n_dims: 3,
            ..flat[3]
        };
        let mut nhwc = split_outputs();
        nhwc[1].fmt = sys::TENSOR_NHWC;
        let mut dfp = split_outputs();
        dfp[5].qnt_type = 1;
        for (what, outputs) in [
            ("fp16 sum0", fp16),
            ("cls2 unquantized", unquantized),
            ("3-D box1", flat),
            ("NHWC cls0", nhwc),
            ("DFP sum1", dfp),
        ] {
            CALLS.lock().unwrap().clear();
            WANT_FLOAT.lock().unwrap().clear();
            split_model(outputs);
            let mut backend = open_stub("mixed").unwrap();
            assert!(
                !calls().iter().any(|c| c.starts_with("rknn_create_mem")),
                "{what}"
            );
            let outputs = backend.run(split_frame(split_bytes(0))).unwrap();
            assert_eq!(*WANT_FLOAT.lock().unwrap(), [1; 9], "{what}");
            for name in SPLIT {
                assert!(outputs.get_i8(name).unwrap().is_none(), "{what}: {name}");
            }
        }
    }

    /// Per context, ordered: every mem a context made is destroyed on it,
    /// before it.
    fn assert_mems_destroyed_before(ctx: sys::Context, mems: usize) {
        let events: Vec<_> = BY_CTX
            .lock()
            .unwrap()
            .iter()
            .filter(|e| e.0 == ctx && e.1.contains("destroy"))
            .map(|e| e.1)
            .collect();
        let mut want = vec!["rknn_destroy_mem"; mems];
        want.push("rknn_destroy");
        assert_eq!(events, want, "context {ctx}");
    }

    #[test]
    fn every_context_binds_and_destroys_its_own_output_mems() {
        let _guard = stubs();
        split_model(split_outputs());
        let mut contexts =
            open_contexts("split", 3, ContextMode::Dup(DestroyOrder::DupFirst)).unwrap();
        let ctxs = [PARENT, FIRST_DUP, FIRST_DUP + 1];
        for ctx in ctxs {
            assert_eq!(
                called_on("rknn_create_mem")
                    .iter()
                    .filter(|&&c| c == ctx)
                    .count(),
                10,
                "an input and nine output mems"
            );
        }
        let bound = BOUND.lock().unwrap().clone();
        let mems: BTreeSet<_> = bound.iter().map(|b| b.mem).collect();
        assert_eq!(mems.len(), 27, "a mem shared between contexts");
        let inputs: BTreeSet<_> = BOUND_INPUT.lock().unwrap().values().copied().collect();
        assert_eq!(inputs.len(), 3, "an input mem shared between contexts");
        for (i, backend) in contexts.all().iter_mut().enumerate() {
            let bytes = split_bytes(10 * i as u8);
            let outputs = backend.run(split_frame(bytes.clone())).unwrap();
            assert_eq!(
                outputs.get_i8("cls1").unwrap().unwrap().values,
                codes_of(&bytes, 4)
            );
        }
        drop(contexts);
        for ctx in ctxs {
            assert_mems_destroyed_before(ctx, 10);
        }
        assert!(LIVE_MEMS.lock().unwrap().is_empty());
        assert_eq!(DOUBLE_DESTROYS.load(SeqCst), 0);
    }

    #[test]
    fn an_open_failing_part_way_through_the_output_mems_destroys_those_made_once() {
        let _guard = stubs();
        split_model(split_outputs());
        CREATE_NULL_AT.store(4, SeqCst);
        assert!(err(open_stub("null")).contains("rknn_create_mem returned no mem"));
        assert_mems_destroyed_before(PARENT, 4);

        BY_CTX.lock().unwrap().clear();
        CREATE_NULL_AT.store(-1, SeqCst);
        SET_IO_OUTPUT_CODE.store(-5, SeqCst);
        let msg = err(open_stub("unbound"));
        assert!(
            msg.contains("binding output \"box0\"") && msg.contains("returned -5"),
            "{msg}"
        );
        assert_mems_destroyed_before(PARENT + 1, 2);

        // The input mem's own binding refused fails the open too.
        BY_CTX.lock().unwrap().clear();
        SET_IO_OUTPUT_CODE.store(0, SeqCst);
        SET_IO_CODE.store(-5, SeqCst);
        assert!(err(open_stub("input-unbound")).contains("rknn_set_io_mem returned -5"));
        assert_mems_destroyed_before(PARENT + 2, 1);

        // A duplicate's own failure leaves its parent whole.
        BY_CTX.lock().unwrap().clear();
        SET_IO_CODE.store(0, SeqCst);
        let mut parent = open_stub("parent").unwrap();
        CREATE_NULL_AT.store(NEXT_FD.load(SeqCst) + 2, SeqCst);
        assert!(err(parent.sibling()).contains("rknn_create_mem returned no mem"));
        assert_mems_destroyed_before(FIRST_DUP, 2);
        drop(parent);
        assert_mems_destroyed_before(PARENT + 3, 10);
        assert!(LIVE_MEMS.lock().unwrap().is_empty());
        assert_eq!(DOUBLE_DESTROYS.load(SeqCst), 0);
    }

    fn open_as(tag: &str, outputs: OutputPath) -> Result<RknnBackend> {
        let path = std::env::temp_dir().join(format!("rknn-as-{}-{tag}.rknn", std::process::id()));
        std::fs::write(&path, b"stub").unwrap();
        let opened = RknnBackend::with_outputs(stub_library(), &path, outputs);
        std::fs::remove_file(&path).unwrap();
        opened
    }

    /// The board comparison's reference: a qualifying model read as floats,
    /// its duplicates too, with no output mem made.
    #[test]
    fn a_split_head_asked_for_floats_makes_no_output_mem_and_lends_no_int8() {
        let _guard = stubs();
        split_model(split_outputs());
        let mut backend = open_as("float", OutputPath::Float).unwrap();
        assert_eq!(backend.output_path(), "float");
        assert_eq!(
            open_as("auto", OutputPath::Auto).unwrap().output_path(),
            "int8"
        );
        CALLS.lock().unwrap().clear();
        let mut dup = backend.sibling().unwrap().expect("no duplicate");
        drop(dup.run(split_frame(split_bytes(1))).unwrap());
        let outputs = backend.run(split_frame(split_bytes(1))).unwrap();
        assert_eq!(*WANT_FLOAT.lock().unwrap(), [1; 18]);
        for name in SPLIT {
            assert!(outputs.get_i8(name).unwrap().is_none(), "{name}");
        }
        drop(outputs);
        assert!(!calls().iter().any(|c| c.starts_with("rknn_create_mem")));
        assert_eq!(
            called_on("rknn_create_mem"),
            [PARENT + 1; 10],
            "only the auto open's"
        );
    }

    /// The refusals of a mem the runtime hands back unusable, each mem made
    /// so far destroyed once.
    #[test]
    fn a_short_or_unmapped_output_mem_is_refused_and_destroyed() {
        let _guard = stubs();
        split_model(split_outputs());
        MEM_SHORT.store(1, SeqCst);
        MEM_SHORT_AT.store(1, SeqCst);
        let msg = err(open_stub("short-out"));
        assert!(
            msg.contains("returned a 4159-byte mem") && msg.contains("\"box0\", which needs 4160"),
            "{msg}"
        );
        assert_mems_destroyed_before(PARENT, 2);

        BY_CTX.lock().unwrap().clear();
        MEM_SHORT_AT.store(NEXT_FD.load(SeqCst), SeqCst);
        let msg = err(open_stub("short-in"));
        assert!(
            msg.contains("12287-byte mem for a 12288-byte input"),
            "{msg}"
        );
        assert_mems_destroyed_before(PARENT + 1, 1);

        BY_CTX.lock().unwrap().clear();
        MEM_SHORT.store(0, SeqCst);
        NULL_VIRT_AT.store(NEXT_FD.load(SeqCst), SeqCst);
        let msg = err(open_stub("unmapped-in"));
        assert!(msg.contains("input mem without a host mapping"), "{msg}");
        assert_mems_destroyed_before(PARENT + 2, 1);

        BY_CTX.lock().unwrap().clear();
        NULL_VIRT_AT.store(NEXT_FD.load(SeqCst) + 2, SeqCst);
        let msg = err(open_stub("unmapped"));
        assert!(msg.contains("at 0x0 for output \"cls0\""), "{msg}");
        assert_mems_destroyed_before(PARENT + 3, 3);
        assert!(LIVE_MEMS.lock().unwrap().is_empty());
        assert_eq!(DOUBLE_DESTROYS.load(SeqCst), 0);
    }

    /// A run after the probe bound an input mem of its own rebinds the
    /// backend's, once, and answers the frame it was handed.
    #[test]
    fn a_run_rebinds_its_own_input_mem_after_another_was_bound() {
        let _guard = stubs();
        split_model(split_outputs());
        let mut backend = open_stub("rebind").unwrap();
        let other = backend.create_input().unwrap();
        backend.bind_input(other).unwrap();
        for seed in [6, 7] {
            CALLS.lock().unwrap().clear();
            let bytes = split_bytes(seed);
            let outputs = backend.run(split_frame(bytes.clone())).unwrap();
            let codes = outputs.get_i8("box1").unwrap().unwrap();
            assert_eq!(codes.values, codes_of(&bytes, 3), "frame {seed}");
            drop(outputs);
            let binds = calls()
                .iter()
                .filter(|c| c.starts_with("rknn_set_io_mem 0 "))
                .count();
            assert_eq!(binds, usize::from(seed == 6), "frame {seed}");
        }
    }

    /// The int8 path copies frames into a packed input mem, so a padded
    /// native input keeps the whole model on the floats, no mem made.
    #[test]
    fn a_padded_native_input_keeps_a_split_head_on_the_floats() {
        let _guard = stubs();
        split_model(split_outputs());
        NATIVE_W_STRIDE.store(80, SeqCst);
        let mut backend = open_stub("padded").unwrap();
        assert_eq!(backend.output_path(), "float");
        assert!(!calls().iter().any(|c| c.starts_with("rknn_create_mem")));
        let outputs = backend.run(split_frame(split_bytes(2))).unwrap();
        assert!(outputs.get_i8("cls0").unwrap().is_none());
        drop(outputs);
        assert!(calls().contains(&"rknn_inputs_set".to_string()));
    }

    /// The two errors read alike, so the call log says which sync failed.
    #[test]
    fn a_failed_output_sync_fails_the_run_and_the_next_run_recovers() {
        let _guard = stubs();
        split_model(split_outputs());
        let mut backend = open_stub("sync-fail").unwrap();
        SYNC_CODE.store(-1, SeqCst);
        SYNC_FAIL_MODE.store(sys::MEM_SYNC_FROM_DEVICE, SeqCst);
        CALLS.lock().unwrap().clear();
        let msg = err(backend.run(split_frame(split_bytes(1))));
        assert!(msg.contains("rknn_mem_sync returned -1"), "{msg}");
        let log = calls();
        let run_at = log.iter().position(|c| c == "rknn_run").expect("ran");
        assert_eq!(log[run_at + 1], "rknn_mem_sync 1 2", "{log:?}");
        assert_eq!(log.len(), run_at + 2, "{log:?}");
        SYNC_CODE.store(0, SeqCst);
        let bytes = split_bytes(2);
        let outputs = backend.run(split_frame(bytes.clone())).unwrap();
        let codes = outputs.get_i8("box2").unwrap().unwrap();
        assert_eq!(codes.values, codes_of(&bytes, 6));
    }

    #[test]
    fn a_failed_input_sync_fails_the_run_before_it_starts_and_the_next_run_recovers() {
        let _guard = stubs();
        split_model(split_outputs());
        let mut backend = open_stub("in-sync-fail").unwrap();
        SYNC_CODE.store(-1, SeqCst);
        SYNC_FAIL_MODE.store(sys::MEM_SYNC_TO_DEVICE, SeqCst);
        CALLS.lock().unwrap().clear();
        let msg = err(backend.run(split_frame(split_bytes(1))));
        assert!(msg.contains("rknn_mem_sync returned -1"), "{msg}");
        let log = calls();
        assert!(!log.contains(&"rknn_run".to_string()), "{log:?}");
        assert_eq!(log.last().unwrap(), "rknn_mem_sync 0 1", "{log:?}");
        SYNC_CODE.store(0, SeqCst);
        let bytes = split_bytes(2);
        let outputs = backend.run(split_frame(bytes.clone())).unwrap();
        let codes = outputs.get_i8("box2").unwrap().unwrap();
        assert_eq!(codes.values, codes_of(&bytes, 6));
    }

    #[test]
    fn a_duplicate_whose_output_bind_fails_is_destroyed_and_its_parent_runs_on() {
        let _guard = stubs();
        split_model(split_outputs());
        let mut parent = open_stub("dup-bind").unwrap();
        SET_IO_OUTPUT_CODE.store(-5, SeqCst);
        let msg = err(parent.sibling());
        assert!(
            msg.contains("duplicating the context") && msg.contains("binding output \"box0\""),
            "{msg}"
        );
        assert_mems_destroyed_before(FIRST_DUP, 2);
        SET_IO_OUTPUT_CODE.store(0, SeqCst);
        let bytes = split_bytes(4);
        let outputs = parent.run(split_frame(bytes.clone())).unwrap();
        assert_eq!(
            outputs.get_i8("cls0").unwrap().unwrap().values,
            codes_of(&bytes, 1)
        );
        drop(outputs);
        drop(parent);
        assert_mems_destroyed_before(PARENT, 10);
        assert_eq!(DOUBLE_DESTROYS.load(SeqCst), 0);
    }

    /// The detector on a `yolov9split` profile finds the same objects
    /// whether the backend lends codes or fetches floats.
    #[test]
    fn the_detector_finds_the_same_objects_from_int8_codes_as_from_floats() {
        use cairn_detect::infer::{Detector, Fit, Labels, ModelProfile, ScoreFloors};

        let _guard = stubs();
        split_model(split_outputs());
        // A class score is a byte over 255, so some cells clear the floor,
        // and the box codes vary from cell to cell.
        let bytes = split_bytes(9);
        let detect = |library: sys::Library, tag: &str| {
            let backend = open_stub_with(tag, b"stub", library).unwrap();
            let labels = Labels::load(None).unwrap();
            let mut detector = Detector::with_backend(
                Box::new(backend),
                Path::new("m.rknn"),
                None,
                Some(ModelProfile::parse("yolov9split").unwrap()),
                &labels,
                false,
                None,
            )
            .unwrap_or_else(|e| panic!("{e:#}"));
            let size = InputSize::square(64);
            let projection = Fit {
                inner: size,
                offset: (0, 0),
                pad: 0,
            }
            .projection(size);
            let floors = ScoreFloors::parse(r#"{"default": 0.9}"#).unwrap();
            detector
                .detect(
                    TensorValues::U8(bytes.clone()),
                    projection,
                    &labels,
                    &floors,
                )
                .unwrap_or_else(|e| panic!("{e:#}"))
        };
        GETS.store(0, SeqCst);
        let from_codes = detect(stub_library(), "e2e-i8");
        assert!(!calls().contains(&"rknn_outputs_get".to_string()));
        assert_eq!(GETS.load(SeqCst), 0, "the int8 frame fell back to floats");
        let from_floats = detect(without_mem(), "e2e-f32");
        assert!(calls().contains(&"rknn_outputs_get".to_string()));
        assert_eq!(GETS.load(SeqCst), 6, "the float frame read its six tensors");
        assert!(!from_codes.is_empty());
        assert_eq!(from_codes, from_floats);
    }

    pub(crate) fn open_contexts(tag: &str, count: usize, mode: ContextMode) -> Result<Contexts> {
        open_contexts_with(tag, count, mode, stub_library(), OutputPath::Auto)
    }

    fn open_contexts_with(
        tag: &str,
        count: usize,
        mode: ContextMode,
        library: sys::Library,
        outputs: OutputPath,
    ) -> Result<Contexts> {
        let path = std::env::temp_dir().join(format!("rknn-ctx-{}-{tag}.rknn", std::process::id()));
        std::fs::write(&path, b"stub").unwrap();
        let opened = Contexts::with_library(library, &path, count, mode, outputs);
        std::fs::remove_file(&path).unwrap();
        opened
    }

    /// Each `rknn_run`'s context and the thread it ran on, in call order.
    pub(crate) fn run_threads() -> Vec<(sys::Context, ThreadId)> {
        RUN_THREADS.lock().unwrap().clone()
    }

    /// The contexts `name` was called on, in call order.
    pub(crate) fn called_on(name: &str) -> Vec<sys::Context> {
        let by_ctx = BY_CTX.lock().unwrap();
        by_ctx.iter().filter(|c| c.1 == name).map(|c| c.0).collect()
    }

    #[test]
    fn a_duplicate_is_its_own_context_queried_and_run_on_its_own() {
        let _guard = stubs();
        let mut contexts =
            open_contexts("dup", 3, ContextMode::Dup(DestroyOrder::DupFirst)).unwrap();
        assert_eq!(INITS.load(SeqCst), 1);
        assert_eq!(called_on("rknn_dup_context"), [PARENT, PARENT]);
        let queried = called_on("rknn_query");
        for ctx in [PARENT, FIRST_DUP, FIRST_DUP + 1] {
            assert!(queried.contains(&ctx), "{ctx} was not queried: {queried:?}");
        }
        // The parent's bytes, shared by every duplicate.
        let [first, rest @ ..] = contexts.all() else {
            panic!("no contexts")
        };
        assert_eq!(*first.session.model, b"stub");
        for dup in rest {
            assert!(Arc::ptr_eq(&first.session.model, &dup.session.model));
        }

        let [_, a, b] = contexts.all() else {
            panic!("not three contexts")
        };
        drop(a.run(frame()).unwrap());
        drop(b.run(frame()).unwrap());
        drop(b.run(frame()).unwrap());
        assert_eq!(
            called_on("rknn_run"),
            [FIRST_DUP, FIRST_DUP + 1, FIRST_DUP + 1]
        );
        let released = called_on("rknn_outputs_release");
        assert_eq!(released, [FIRST_DUP, FIRST_DUP + 1, FIRST_DUP + 1]);
    }

    #[test]
    fn both_destroy_orders_destroy_every_context_once() {
        let _guard = stubs();
        let dups = [FIRST_DUP, FIRST_DUP + 1];
        for (order, expected) in [
            (DestroyOrder::DupFirst, [dups[0], dups[1], PARENT]),
            (DestroyOrder::ParentFirst, [PARENT, dups[0], dups[1]]),
        ] {
            BY_CTX.lock().unwrap().clear();
            LOADS.store(0, SeqCst);
            DUPS.store(0, SeqCst);
            drop(open_contexts("order", 3, ContextMode::Dup(order)).unwrap());
            assert_eq!(called_on("rknn_destroy"), expected, "{order:?}");
        }
        drop(open_contexts("load", 2, ContextMode::Load).unwrap());
        assert_eq!(INITS.load(SeqCst), 4, "one init per loaded context");
        assert_eq!(DESTROYED.load(SeqCst), 8);
    }

    #[test]
    fn a_dup_without_the_symbol_is_refused_before_any_context_opens() {
        let _guard = stubs();
        let library = sys::Library {
            dup_context: Err("the RKNN runtime stub has no rknn_dup_context".into()),
            ..stub_library()
        };
        let mode = ContextMode::Dup(DestroyOrder::DupFirst);
        let msg = err(open_contexts_with(
            "nodup",
            2,
            mode,
            library,
            OutputPath::Auto,
        ));
        assert_eq!(msg, "the RKNN runtime stub has no rknn_dup_context");
        assert_eq!(INITS.load(SeqCst), 0);
    }

    #[test]
    fn a_failed_dup_is_named_and_what_opened_is_destroyed_in_order() {
        let _guard = stubs();
        DUP_CODE.store(-5, SeqCst);
        let mode = ContextMode::Dup(DestroyOrder::ParentFirst);
        let msg = err(open_contexts("dupfail", 2, mode));
        assert!(
            msg.contains("rknn_dup_context returned -5 (RKNN_ERR_PARAM_INVALID)"),
            "{msg}"
        );
        assert_eq!(called_on("rknn_destroy"), [PARENT]);
    }

    fn without_dup() -> sys::Library {
        sys::Library {
            dup_context: Err("the RKNN runtime stub has no rknn_dup_context".into()),
            ..stub_library()
        }
    }

    fn stub_open(model: &Path, _: &SessionOptions) -> Result<Box<dyn Backend>> {
        Ok(Box::new(RknnBackend::with_library(stub_library(), model)?))
    }

    fn stub_open_without_dup(model: &Path, _: &SessionOptions) -> Result<Box<dyn Backend>> {
        Ok(Box::new(RknnBackend::with_library(without_dup(), model)?))
    }

    fn values(outputs: Result<Box<dyn Tensors + '_>>) -> Vec<f32> {
        outputs.unwrap().get("output").unwrap().values.to_vec()
    }

    fn frame_from(first: u8) -> InputTensor {
        let bytes = (0..72).map(|i| first.wrapping_add(i)).collect();
        InputTensor::new(
            InputSize { w: 6, h: 4 },
            TensorLayout::Nhwc,
            TensorValues::U8(bytes),
        )
    }

    #[test]
    fn a_sibling_is_a_duplicate_that_serves_what_its_parent_does() {
        let _guard = stubs();
        let mut parent = open_stub("sibling").unwrap();
        let mut dup = parent.sibling().unwrap().expect("no duplicate");
        assert_eq!(INITS.load(SeqCst), 1);
        assert_eq!(called_on("rknn_dup_context"), [PARENT]);
        assert_eq!(dup.io().outputs, parent.io().outputs);
        assert_eq!(
            dup.io().declared_input_size,
            parent.io().declared_input_size
        );
        let ours = values(parent.run(frame()));
        assert_eq!(values(dup.run(frame())), ours);
        assert_eq!(called_on("rknn_run"), [PARENT, FIRST_DUP]);
        drop(dup);
        assert_eq!(called_on("rknn_destroy"), [FIRST_DUP]);
        assert_eq!(values(parent.run(frame())), ours, "the parent outlives it");
    }

    /// The stub's run waits until both are inside it, so a backend that
    /// serialised its contexts would time out here, not pass slowly.
    #[test]
    fn a_duplicate_and_its_parent_run_at_once_each_on_its_own_input() {
        let _guard = stubs();
        let mut parent = open_stub("overlap").unwrap();
        let mut dup = parent.sibling().unwrap().expect("no duplicate");
        RUN_GATE.store(2, SeqCst);
        let (ours, theirs) = std::thread::scope(|scope| {
            let ours = scope.spawn(|| values(parent.run(frame_from(10))));
            let theirs = scope.spawn(|| values(dup.run(frame_from(20))));
            (ours.join().unwrap(), theirs.join().unwrap())
        });
        assert_eq!(ours, [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]);
        assert_eq!(theirs, [20.0, 21.0, 22.0, 23.0, 24.0, 25.0]);
        assert_eq!(RELEASED.load(SeqCst), 2);
    }

    /// A yolox-shaped artifact, for the detector the engine opens on each
    /// slot.
    fn engine(tag: &str, provider: &Provider) -> cairn_ort::Result<cairn_ort::Engine> {
        *INPUT_HW.lock().unwrap() = [64, 96];
        *OUTPUT_DIMS.lock().unwrap() = vec![1, 126, 85];
        let path = std::env::temp_dir().join(format!("rknn-eng-{}-{tag}.rknn", std::process::id()));
        std::fs::write(&path, b"stub").unwrap();
        let config = cairn_ort::RawInitConfig {
            model: path.to_string_lossy().into_owned(),
            backend: "rknn".into(),
            model_profile: None,
            input_size: None,
            labels: None,
            allow_label_mismatch: false,
            embedder_model: None,
            qnn: cairn_ort::RawQnnOptions {
                library: None,
                soc_model: None,
                htp_arch: None,
                performance_mode: None,
                vtcm_mb: None,
            },
        };
        let opened = config
            .resolve()
            .and_then(|config| cairn_ort::Engine::with_provider(config, provider));
        std::fs::remove_file(&path).unwrap();
        opened
    }

    #[test]
    fn the_engine_duplicates_its_first_context_and_destroys_duplicates_first() {
        let _guard = stubs();
        let engine = match engine("slots", &engine_provider(stub_open).with_contexts(3)) {
            Ok(engine) => engine,
            Err(error) => panic!("{error:?}"),
        };
        assert_eq!(INITS.load(SeqCst), 1);
        assert_eq!(called_on("rknn_dup_context"), [PARENT, PARENT]);
        drop(engine);
        assert_eq!(
            called_on("rknn_destroy"),
            [FIRST_DUP + 1, FIRST_DUP, PARENT]
        );
    }

    /// Sound because a loaded context is the probe's `--context-mode load`,
    /// which needs nothing of any other.
    #[test]
    fn without_rknn_dup_context_the_engine_loads_every_context() {
        let _guard = stubs();
        let provider = engine_provider(stub_open_without_dup).with_contexts(3);
        drop(engine("nodup", &provider).unwrap_or_else(|e| panic!("{e:?}")));
        assert_eq!(INITS.load(SeqCst), 3);
        assert!(called_on("rknn_dup_context").is_empty());
        assert_eq!(called_on("rknn_destroy"), [PARENT + 2, PARENT + 1, PARENT]);
    }

    #[test]
    fn a_failed_duplicate_refuses_the_engine_and_destroys_what_opened() {
        let _guard = stubs();
        DUP_FAIL_FROM.store(1, SeqCst);
        DUP_CODE.store(-5, SeqCst);
        let error = match engine("dupfail", &engine_provider(stub_open).with_contexts(3)) {
            Ok(_) => panic!("the engine opened"),
            Err(error) => error,
        };
        assert_eq!(error.reason(), "model_load");
        let msg = error.message();
        assert!(
            msg.contains("duplicating the context of artifact")
                && msg.contains("rknn_dup_context returned -5 (RKNN_ERR_PARAM_INVALID)"),
            "{msg}"
        );
        assert_eq!(called_on("rknn_destroy"), [FIRST_DUP, PARENT]);
    }

    fn rehearse(tag: &str, library: fn() -> sys::Library) -> Result<RknnBackend> {
        let path = std::env::temp_dir().join(format!("rknn-reh-{}-{tag}.rknn", std::process::id()));
        std::fs::write(&path, b"stub").unwrap();
        let rehearsed = RknnBackend::rehearsed(3, || RknnBackend::with_library(library(), &path));
        std::fs::remove_file(&path).unwrap();
        rehearsed
    }

    /// The binary's open: the engine's contexts made and gone, back to
    /// front, before it serves on the first.
    #[test]
    fn the_binary_rehearses_the_engine_open_and_keeps_the_first() {
        let _guard = stubs();
        let mut first = rehearse("dup", stub_library).unwrap();
        assert_eq!(called_on("rknn_destroy"), [FIRST_DUP + 1, FIRST_DUP]);
        assert_eq!(values(first.run(frame())).len(), 6);
        drop(first);
        assert_eq!(called_on("rknn_destroy").last(), Some(&PARENT));

        BY_CTX.lock().unwrap().clear();
        LOADS.store(0, SeqCst);
        drop(rehearse("nodup", without_dup).unwrap());
        assert_eq!(called_on("rknn_destroy"), [PARENT + 2, PARENT + 1, PARENT]);

        BY_CTX.lock().unwrap().clear();
        LOADS.store(0, SeqCst);
        DUPS.store(0, SeqCst);
        DUP_FAIL_FROM.store(1, SeqCst);
        DUP_CODE.store(-1, SeqCst);
        let msg = err(rehearse("dupfail", stub_library));
        assert!(msg.contains("rknn_dup_context returned -1"), "{msg}");
        assert_eq!(called_on("rknn_destroy"), [FIRST_DUP, PARENT]);
    }
}

//! The slice of the RKNN3 1.2.0 runtime C API (`rknn3_api.h`) this tool
//! calls, written from the header and pinned by `size_of`/`offset_of!`
//! numbers a C program compiled against it printed (gcc, LP64; the aarch64
//! compiler accepts the same layout). Enums are C `int`s.
//!
//! Opened with `dlopen` at [`Library::load`], never linked.

use std::ffi::{c_char, c_int, c_void, OsStr, OsString};
use std::mem::{offset_of, size_of};
use std::path::Path;

use anyhow::{Context as _, Result};

/// `rknn3_context` on a 64-bit target.
pub type Context = u64;

pub const SUCCESS: c_int = 0;

pub const QUERY_IN_OUT_NUM: c_int = 0;
pub const QUERY_INPUT_ATTR: c_int = 1;
pub const QUERY_OUTPUT_ATTR: c_int = 2;
pub const QUERY_SDK_VERSION: c_int = 5;
pub const QUERY_CORE_NUMBER: c_int = 13;

pub const TENSOR_FLOAT32: c_int = 0;
pub const TENSOR_FLOAT16: c_int = 1;
pub const TENSOR_INT8: c_int = 2;
pub const TENSOR_UINT8: c_int = 3;
pub const TENSOR_INT16: c_int = 4;
pub const LAYOUT_NHWC: c_int = 2;
pub const LAYOUT_NC1HWC2: c_int = 3;

pub const MEMORY_CACHEABLE: c_int = 1;
pub const SYNC_TO_DEVICE: c_int = 1;
pub const SYNC_FROM_DEVICE: c_int = 2;

pub const MAX_DIMS: usize = 16;

/// The header's `RKNN3_ERR_*` names, for error lines.
pub fn code_name(code: c_int) -> &'static str {
    match code {
        -1 => "FAIL",
        -2 => "ARGUMENT_INVALID",
        -3 => "MODEL_INVALID",
        -4 => "CTX_INVALID",
        -5 => "RUN_TASK_FAILED",
        -6 => "OUT_OF_MEMORY",
        -7 => "TIMEOUT",
        -8 => "INPUT_INVALID",
        -9 => "OUTPUT_INVALID",
        -10 => "DEVICE_UNAVAILABLE",
        -11 => "DEVICE_UNMATCH",
        -12 => "TARGET_PLATFORM_UNMATCH",
        -13 => "COMMUNICATION",
        -14 => "MEM_SYNC_FAILED",
        -17 => "WEIGHT_LOAD_NOT_PREPARED",
        -18 => "INCOMPATIBLE_VERSION",
        -100 => "WARN_NPU_CORE_UNUSED",
        _ => "unknown",
    }
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct InputOutputNum {
    pub n_input: u32,
    pub n_output: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TensorAttr {
    pub index: u32,
    pub name: [c_char; 256],
    pub n_dims: u32,
    pub shape: [u32; MAX_DIMS],
    pub aligned_size: u64,
    pub n_stride: u32,
    pub stride: [u64; MAX_DIMS + 1],
    pub n_elems: u32,
    pub dtype: c_int,
    pub layout: c_int,
    pub qnt_type: c_int,
    pub qnt_scale: f32,
    pub qnt_zero_point: i32,
    pub n_orig_dims: u32,
    pub orig_shape: [u32; MAX_DIMS],
    pub orig_layout: c_int,
    pub core_id: i32,
}

#[repr(C)]
pub struct TensorMem {
    pub virt_addr: *mut c_void,
    pub phys_addr: u64,
    pub fd: i32,
    pub buffer_id: u64,
    pub offset: u64,
    pub size: u64,
    pub flags: u64,
    pub core_id: i32,
    pub priv_data: *mut c_void,
    pub mem_type: c_int,
}

#[repr(C)]
pub struct Config {
    pub priority: i32,
    pub run_timeout: u32,
    pub run_core_mask: u32,
    pub user_mem_weight: u8,
    pub user_mem_internal: u8,
    pub user_sram: u8,
    pub reserved: [u8; 128],
}

#[repr(C)]
pub struct InitExtend {
    pub device_id: *mut c_char,
    pub reserved: [u8; 128],
}

#[repr(C)]
pub struct SdkVersion {
    pub api: [c_char; 256],
    pub drv: [c_char; 256],
}

#[repr(C)]
pub struct Tensor {
    pub mem: *mut TensorMem,
    pub attr: *mut TensorAttr,
}

const _: () = {
    assert!(size_of::<TensorAttr>() == 584);
    assert!(offset_of!(TensorAttr, n_dims) == 260);
    assert!(offset_of!(TensorAttr, shape) == 264);
    assert!(offset_of!(TensorAttr, aligned_size) == 328);
    assert!(offset_of!(TensorAttr, n_stride) == 336);
    assert!(offset_of!(TensorAttr, stride) == 344);
    assert!(offset_of!(TensorAttr, n_elems) == 480);
    assert!(offset_of!(TensorAttr, dtype) == 484);
    assert!(offset_of!(TensorAttr, layout) == 488);
    assert!(offset_of!(TensorAttr, qnt_scale) == 496);
    assert!(offset_of!(TensorAttr, n_orig_dims) == 504);
    assert!(offset_of!(TensorAttr, orig_layout) == 572);
    assert!(offset_of!(TensorAttr, core_id) == 576);
    assert!(size_of::<TensorMem>() == 80);
    assert!(offset_of!(TensorMem, fd) == 16);
    assert!(offset_of!(TensorMem, buffer_id) == 24);
    assert!(offset_of!(TensorMem, offset) == 32);
    assert!(offset_of!(TensorMem, size) == 40);
    assert!(offset_of!(TensorMem, core_id) == 56);
    assert!(offset_of!(TensorMem, priv_data) == 64);
    assert!(offset_of!(TensorMem, mem_type) == 72);
    assert!(size_of::<Config>() == 144);
    assert!(offset_of!(Config, run_core_mask) == 8);
    assert!(offset_of!(Config, reserved) == 15);
    assert!(size_of::<InitExtend>() == 136);
    assert!(size_of::<InputOutputNum>() == 8);
    assert!(size_of::<SdkVersion>() == 512);
    assert!(size_of::<Tensor>() == 16);
};

type InitFn = unsafe extern "C" fn(*mut Context, *mut InitExtend) -> c_int;
type LoadFn = unsafe extern "C" fn(Context, *const c_char, *const c_char) -> c_int;
type ModelInitFn = unsafe extern "C" fn(Context, *mut Config) -> c_int;
type DestroyFn = unsafe extern "C" fn(Context) -> c_int;
type QueryFn = unsafe extern "C" fn(Context, c_int, *mut c_void, u64) -> c_int;
type RunFn = unsafe extern "C" fn(Context, *const Tensor, u32, *mut Tensor, u32) -> c_int;
type CreateMemFn = unsafe extern "C" fn(Context, u64, i32, c_int) -> *mut TensorMem;
type CreateMemFromFdFn =
    unsafe extern "C" fn(Context, i32, *mut c_void, u64, u64) -> *mut TensorMem;
type DestroyMemFn = unsafe extern "C" fn(Context, *mut TensorMem) -> c_int;
type MemSyncFn = unsafe extern "C" fn(Context, *mut TensorMem, c_int) -> c_int;

/// The entry points, valid for the process: the library is never unloaded.
#[derive(Clone, Copy)]
pub struct Library {
    pub init: InitFn,
    pub load_model_from_path: LoadFn,
    pub model_init: ModelInitFn,
    pub destroy: DestroyFn,
    pub query: QueryFn,
    pub run: RunFn,
    pub create_mem: CreateMemFn,
    pub create_mem_from_fd: CreateMemFromFdFn,
    pub destroy_mem: DestroyMemFn,
    pub mem_sync: MemSyncFn,
}

/// `librknn3_api.so` opens its transport, `librknn3_api_rkcp.so`, by name
/// (the directory of the process, `./lib`, the loader's path, `/usr/lib`);
/// loading the sibling of the given path first, globally, is what makes
/// that name resolve to it wherever the bundle is mounted.
fn preload_transport(path: &OsStr) {
    let Some(dir) = Path::new(path)
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
    else {
        return;
    };
    let rkcp = dir.join("librknn3_api_rkcp.so");
    if rkcp.exists() {
        let flags = libloading::os::unix::RTLD_NOW | libloading::os::unix::RTLD_GLOBAL;
        // SAFETY: the vendor's own library, loaded as its API library would.
        match unsafe { libloading::os::unix::Library::open(Some(&rkcp), flags) } {
            Ok(lib) => std::mem::forget(lib),
            Err(err) => eprintln!("preloading {}: {err}", rkcp.display()),
        }
    }
}

impl Library {
    pub fn load(path: &OsStr) -> Result<Self> {
        preload_transport(path);
        let shown = OsString::from(path).to_string_lossy().into_owned();
        // SAFETY: loading runs the runtime's initialisers, as linking it would.
        let library = unsafe { libloading::Library::new(path) }
            .with_context(|| format!("loading the RKNN3 runtime {shown}"))?;
        let library = std::mem::ManuallyDrop::new(library);
        macro_rules! symbol {
            ($name:literal) => {
                // SAFETY: the type is the header's prototype for this symbol;
                // the library is never unloaded.
                *unsafe { library.get(concat!($name, "\0").as_bytes()) }
                    .with_context(|| format!("{shown} has no {}", $name))?
            };
        }
        Ok(Self {
            init: symbol!("rknn3_init"),
            load_model_from_path: symbol!("rknn3_load_model_from_path"),
            model_init: symbol!("rknn3_model_init"),
            destroy: symbol!("rknn3_destroy"),
            query: symbol!("rknn3_query"),
            run: symbol!("rknn3_run"),
            create_mem: symbol!("rknn3_create_mem"),
            create_mem_from_fd: symbol!("rknn3_create_mem_from_fd"),
            destroy_mem: symbol!("rknn3_destroy_mem"),
            mem_sync: symbol!("rknn3_mem_sync"),
        })
    }
}

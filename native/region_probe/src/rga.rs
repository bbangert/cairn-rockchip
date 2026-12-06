//! The RGA blits: the decoded NV12 picture, or a rectangle of it, scaled
//! into an imported destination — a small NV12 image for motion, an RGB888
//! model input — through librga's im2d C API, bound by `cairn_rockchip`'s
//! `rga/sys.rs`. Every call is synchronous (`IM_SYNC`). The source is
//! imported per blit: MPP recycles its buffers, so a descriptor names no
//! picture for long.

#[path = "../../cairn_rockchip/src/rga/sys.rs"]
#[allow(dead_code)]
mod sys;

use std::ffi::{c_int, CStr, OsString};
use std::os::fd::RawFd;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard};

use anyhow::{bail, ensure, Result};

pub use sys::Rect;

pub const RGB888: c_int = sys::FORMAT_RGB_888;
pub const NV12: c_int = sys::FORMAT_YCBCR_420_SP;

fn text(ptr: *const std::ffi::c_char) -> String {
    if ptr.is_null() {
        return "(no text)".into();
    }
    // SAFETY: librga's NUL-terminated text, valid until this thread's next
    // call into it.
    let s = unsafe { CStr::from_ptr(ptr) }.to_string_lossy();
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(200)
        .collect()
}

/// `--rga-lock`: one process-wide lock around every librga call, so the
/// context threads' blits never overlap. Whether librga needs it is what the
/// switch is for.
static LOCK_ON: AtomicBool = AtomicBool::new(true);
static LOCK: Mutex<()> = Mutex::new(());

pub fn set_lock(on: bool) {
    LOCK_ON.store(on, Relaxed);
}

pub fn lock_on() -> bool {
    LOCK_ON.load(Relaxed)
}

fn guard() -> Option<MutexGuard<'static, ()>> {
    lock_on().then(|| LOCK.lock().unwrap_or_else(|e| e.into_inner()))
}

#[derive(Clone, Copy)]
pub struct Rga {
    lib: sys::Library,
}

/// A decoded picture: its dma-buf and layout, live while the MPP frame is.
#[derive(Debug, Clone, Copy)]
pub struct Picture {
    pub fd: RawFd,
    pub width: u32,
    pub height: u32,
    pub hor_stride: u32,
    pub ver_stride: u32,
    pub full_range: bool,
}

/// An imported destination, released on drop.
pub struct Target {
    lib: sys::Library,
    handle: sys::Handle,
    /// A blit's own source import is released under the blit's guard.
    guarded: bool,
    pub size: [u32; 4],
    pub format: c_int,
}

impl Drop for Target {
    fn drop(&mut self) {
        let _g = if self.guarded { guard() } else { None };
        // SAFETY: a handle `importbuffer_fd` returned, released once.
        unsafe { (self.lib.release)(self.handle) };
    }
}

impl Rga {
    /// Without `/dev/rga` librga crashes instead of failing, so that is
    /// checked first. `CAIRN_RGA_LIBRARY` overrides the loader's search.
    pub fn open() -> Result<Self> {
        ensure!(Path::new("/dev/rga").exists(), "/dev/rga is missing");
        let path =
            std::env::var_os("CAIRN_RGA_LIBRARY").unwrap_or_else(|| OsString::from("librga.so.2"));
        Ok(Self {
            lib: sys::Library::load(&path)?,
        })
    }

    /// librga's version line. Its text is process-global, so this is read
    /// once, before any blit thread starts.
    pub fn version(&self) -> String {
        // SAFETY: an integer argument.
        text(unsafe { (self.lib.query)(sys::INFO_VERSION) })
    }

    fn check(&self, call: &str, status: c_int) -> Result<()> {
        if !matches!(status, sys::STATUS_SUCCESS | sys::STATUS_NOERROR) {
            // SAFETY: an integer argument, on the thread whose call failed.
            let msg = text(unsafe { (self.lib.str_error)(status) });
            bail!("{call} returned {status}: {msg}");
        }
        Ok(())
    }

    /// `size` is width, height and their strides in pixels; the kernel
    /// refuses a dma-buf smaller than the strides need.
    pub fn import(&self, fd: RawFd, size: [u32; 4], format: c_int) -> Result<Target> {
        let _g = guard();
        self.import_unguarded(fd, size, format, true)
    }

    fn import_unguarded(
        &self,
        fd: RawFd,
        size: [u32; 4],
        format: c_int,
        guarded: bool,
    ) -> Result<Target> {
        let mut param = sys::HandleParam {
            width: size[2],
            height: size[3],
            format: format as u32,
        };
        // SAFETY: a live parameter struct; the kernel validates `fd`.
        let handle = unsafe { (self.lib.import_fd)(fd, &mut param) };
        if handle == 0 || handle == u32::MAX {
            bail!(
                "importbuffer_fd(fd {fd}, {}x{}, format {format:#x}) failed",
                size[2],
                size[3]
            );
        }
        Ok(Target {
            lib: self.lib,
            handle,
            guarded,
            size,
            format,
        })
    }

    fn wrap(&self, t: &Target) -> sys::Buffer {
        let [w, h, ws, hs] = t.size.map(|v| v as c_int);
        // SAFETY: fills a struct from its arguments.
        unsafe { (self.lib.wrap_handle)(t.handle, w, h, ws, hs, t.format) }
    }

    /// Every byte of `rect` to `value`; the order of the channels is moot.
    pub fn fill(&self, t: &Target, rect: Rect, value: u8) -> Result<()> {
        let color = (u32::from(value) * 0x0101_0101) as c_int;
        let _g = guard();
        // SAFETY: the buffer wraps a live handle; synchronous.
        let status = unsafe { (self.lib.fill)(self.wrap(t), rect, color, 1) };
        self.check("imfill_t", status)
    }

    /// `src` of the picture scaled into `dst` of the target; to RGB in the
    /// picture's own BT.601 range, as the software path's swscale converts.
    pub fn blit(&self, p: &Picture, src: Rect, t: &Target, dst: Rect) -> Result<()> {
        let size = [p.width, p.height, p.hor_stride, p.ver_stride];
        // Declared before `source`, so it is dropped after its release.
        let _g = guard();
        let source = self.import_unguarded(p.fd, size, NV12, false)?;
        let mut d = self.wrap(t);
        if t.format != NV12 {
            d.color_space_mode = if p.full_range {
                sys::YUV_TO_RGB_BT601_FULL
            } else {
                sys::YUV_TO_RGB_BT601_LIMIT
            };
        }
        let none = sys::Buffer::EMPTY;
        // SAFETY: both buffers wrap live handles; `IM_SYNC`, so the hardware
        // is done on return and `source` may be released.
        let status = unsafe {
            (self.lib.process)(
                self.wrap(&source),
                d,
                none,
                src,
                dst,
                Rect::default(),
                sys::SYNC,
            )
        };
        self.check("improcess", status)
    }
}

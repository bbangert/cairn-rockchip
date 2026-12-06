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

use crate::board::dma::{DmaBuf, DmaHeap};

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
/// context threads' blits never overlap. Off by default: the board gave the
/// same rows without it, and with it a frame's crops queue on each other.
static LOCK_ON: AtomicBool = AtomicBool::new(false);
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

/// RGA scales 1/16x to 16x per axis in one blit; this keeps a margin.
pub const MAX_RATIO: f64 = 15.9;

fn in_range(from: u32, to: u32) -> bool {
    let r = f64::from(from) / f64::from(to.max(1));
    (1.0 / MAX_RATIO..=MAX_RATIO).contains(&r)
}

fn fits(from: (u32, u32), to: (u32, u32)) -> bool {
    in_range(from.0, to.0) && in_range(from.1, to.1)
}

fn even_up(v: f64) -> u32 {
    ((v / 2.0).ceil() * 2.0).max(2.0) as u32
}

/// The size, (w, h), of the picture between two blits when one blit from
/// `src` to `dst` would scale past RGA's range; `None` when one is enough.
/// A quarter of the source where that puts both blits in range (2560x1920
/// and 3840x2160 to the motion size), else the geometric mean; both even.
pub fn intermediate(src: (u32, u32), dst: (u32, u32)) -> Result<Option<(u32, u32)>> {
    if fits(src, dst) {
        return Ok(None);
    }
    let (sw, sh) = (f64::from(src.0), f64::from(src.1));
    let quarter = (even_up(sw / 4.0), even_up(sh / 4.0));
    let mean = (
        even_up((sw * f64::from(dst.0)).sqrt()),
        even_up((sh * f64::from(dst.1)).sqrt()),
    );
    for mid in [quarter, mean] {
        if fits(src, mid) && fits(mid, dst) {
            return Ok(Some(mid));
        }
    }
    bail!(
        "RGA scales 1/16x to 16x per blit, and {}x{} -> {}x{} does not fit in two",
        src.0,
        src.1,
        dst.0,
        dst.1
    )
}

/// The NV12 picture between the two blits of a scale past RGA's range,
/// allocated on first need and kept while its size holds.
pub struct Scratch {
    // Before `buf`: the handle is released before the buffer goes.
    target: Target,
    buf: DmaBuf,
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
        let dims = |r: Rect| (r.width.max(0) as u32, r.height.max(0) as u32);
        ensure!(
            fits(dims(src), dims(dst)),
            "RGA scales 1/16x to 16x per blit: {}x{} -> {}x{}",
            src.width,
            src.height,
            dst.width,
            dst.height
        );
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

    /// [`Self::blit`] in one blit, or in two through `scratch` when one
    /// would scale past RGA's range. The ms of each blit.
    pub fn scale(
        &self,
        heap: &DmaHeap,
        scratch: &mut Option<Scratch>,
        p: &Picture,
        src: Rect,
        t: &Target,
        dst: Rect,
    ) -> Result<Vec<f64>> {
        let dims = |r: Rect| (r.width.max(0) as u32, r.height.max(0) as u32);
        let ms = |at: std::time::Instant| at.elapsed().as_secs_f64() * 1e3;
        let started = std::time::Instant::now();
        let Some(mid) = intermediate(dims(src), dims(dst))? else {
            self.blit(p, src, t, dst)?;
            return Ok(vec![ms(started)]);
        };
        if scratch
            .as_ref()
            .is_none_or(|s| (s.target.size[0], s.target.size[1]) != mid)
        {
            let stride = mid.0.next_multiple_of(16);
            let buf = heap.alloc(stride as usize * mid.1 as usize * 3 / 2)?;
            let target = self.import(buf.fd(), [mid.0, mid.1, stride, mid.1], NV12)?;
            *scratch = Some(Scratch { target, buf });
        }
        let Some(s) = scratch.as_ref() else {
            bail!("no scratch picture");
        };
        let whole = Rect {
            x: 0,
            y: 0,
            width: mid.0 as i32,
            height: mid.1 as i32,
        };
        let first = std::time::Instant::now();
        self.blit(p, src, &s.target, whole)?;
        let first_ms = ms(first);
        let inner = Picture {
            fd: s.buf.fd(),
            width: mid.0,
            height: mid.1,
            hor_stride: s.target.size[2],
            ver_stride: mid.1,
            full_range: p.full_range,
        };
        let second = std::time::Instant::now();
        self.blit(&inner, whole, t, dst)?;
        Ok(vec![first_ms, ms(second)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok(src: (u32, u32), dst: (u32, u32), mid: Option<(u32, u32)>) {
        if let Some(m) = mid {
            assert!(m.0 % 2 == 0 && m.1 % 2 == 0, "{m:?}");
            assert!(fits(src, m) && fits(m, dst), "{src:?} -> {m:?} -> {dst:?}");
        } else {
            assert!(fits(src, dst));
        }
    }

    #[test]
    fn scales_past_16x_take_two_even_steps_in_range() {
        let cases = [
            ((1920, 1080), (178, 100), None),
            ((2560, 1920), (134, 100), Some((640, 480))),
            ((3840, 2160), (178, 100), Some((960, 540))),
            ((1920, 1080), (640, 360), None),
            ((5120, 5120), (320, 320), Some((1280, 1280))),
            ((32, 32), (640, 640), Some((144, 144))),
        ];
        for (src, dst, want) in cases {
            let mid = intermediate(src, dst).expect("plannable");
            assert_eq!(mid, want, "{src:?} -> {dst:?}");
            ok(src, dst, mid);
        }
        assert!(intermediate((8192, 8192), (2, 2)).is_err());
    }
}

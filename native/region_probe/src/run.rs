//! The run: H.264 Annex-B through MPP, every access unit decoded, sampled
//! pictures through the pipeline on the hardware, one JSON line per frame and
//! the prototype's summary at the end, with the process's CPU time.
//!
//! A file is paced by its own timeline: pictures sampled at `--fps` of
//! `--src-fps` (display order) from `--skip-secs` on, fed flat out or held to
//! real time. In real time a sample is due at its place on the timeline
//! (the clock starting at the first sample); one reached when the next is
//! already due is skipped, as a camera's frame is dropped while the last is
//! still being processed, and a processed one's latency is due to result. A live
//! stream (stdin or a FIFO) is its own clock: every AU that has arrived is
//! decoded, only the newest picture is kept, and it is processed once
//! `1/--fps` has passed since the last; so a slow frame makes the next skip
//! to the newest picture instead of a backlog growing.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufWriter, Read as _, Write as _};
use std::path::Path;
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context as _, Result};
use serde_json::{json, Map, Value};

use crate::annexb::{seek, split, Splitter};
use crate::board::dma::{DmaBuf, DmaHeap};
use crate::board::mpp::{Frame, Geometry, MppDecoder, Put};
use crate::card::{collect, letterbox_crop, region_crop, Job, Keep, Pool};
use crate::geometry::{percentile, round_to};
use crate::motion::size_for;
use crate::pipeline::{Mapping, Pipeline};
use crate::regions::Kind;
use crate::rga::{Picture, Rect, Rga, Scratch, Target, NV12};
use crate::Opts;

const DEADLINE: Duration = Duration::from_secs(5);
const STAGES: [&str; 7] = [
    "decode",
    "motion_blit",
    "motion",
    "select",
    "crop",
    "detect",
    "track",
];

fn rusage(who: libc::c_int) -> libc::rusage {
    // SAFETY: plain data, filled by the call.
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: a live out-struct.
    unsafe { libc::getrusage(who, &mut u) };
    u
}

fn user_system(u: &libc::rusage) -> (f64, f64) {
    let s = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
    (s(u.ru_utime), s(u.ru_stime))
}

/// User and system CPU seconds of the whole process, all threads.
pub fn cpu_seconds() -> (f64, f64) {
    user_system(&rusage(libc::RUSAGE_SELF))
}

/// The calling thread's alone: a camera's own share where several run.
pub fn thread_cpu_seconds() -> (f64, f64) {
    user_system(&rusage(libc::RUSAGE_THREAD))
}

/// The process's peak resident set, in MiB.
pub fn peak_rss_mib() -> f64 {
    // Linux reports kilobytes.
    rusage(libc::RUSAGE_SELF).ru_maxrss as f64 / 1024.0
}

pub fn picture(frame: &Frame) -> Result<Picture> {
    ensure!(
        frame.is_nv12(),
        "MPP frame format {:#x} is not linear NV12",
        frame.format()
    );
    let g = frame.geometry();
    Ok(Picture {
        fd: frame.fd(),
        width: g.width,
        height: g.height,
        hor_stride: g.hor_stride,
        ver_stride: g.ver_stride,
        full_range: frame.is_full_range(),
    })
}

/// The motion detector's luma: an NV12 blit at an even width (RGA2's 4:2:0
/// rule) on a 16-aligned stride, of which the detector's columns are read;
/// two blits where the frame is more than 16x the motion size (1920 rows to
/// 100), through a scratch picture kept between frames.
pub struct MotionBlit {
    // Before `buf`: the handle is released before the buffer goes.
    target: Target,
    buf: DmaBuf,
    scratch: Option<Scratch>,
    h: usize,
    w: usize,
}

impl MotionBlit {
    pub fn new(rga: &Rga, heap: &DmaHeap, frame: (usize, usize)) -> Result<Self> {
        let (h, w) = size_for(frame);
        let we = w.next_multiple_of(2) as u32;
        let stride = we.next_multiple_of(16);
        let buf = heap.alloc(stride as usize * h * 3 / 2)?;
        let target = rga.import(buf.fd(), [we, h as u32, stride, h as u32], NV12)?;
        Ok(Self {
            target,
            buf,
            scratch: None,
            h,
            w,
        })
    }

    /// The luma and the ms of each blit that made it.
    pub fn luma(&mut self, rga: &Rga, heap: &DmaHeap, p: &Picture) -> Result<(Vec<u8>, Vec<f64>)> {
        let src = Rect {
            x: 0,
            y: 0,
            width: p.width as i32,
            height: p.height as i32,
        };
        let [w, h, stride, _] = self.target.size.map(|v| v as i32);
        let dst = Rect {
            x: 0,
            y: 0,
            width: w,
            height: h,
        };
        let ms = rga
            .scale(heap, &mut self.scratch, p, src, &self.target, dst)
            .context("motion blit")?;
        let (rows, cols, stride) = (self.h, self.w, stride as usize);
        let luma = self.buf.read(|b| {
            (0..rows)
                .flat_map(|y| b[y * stride..y * stride + cols].iter().copied())
                .collect()
        })?;
        Ok((luma, ms))
    }
}

/// Where a camera's samples fall when several share the pools: on
/// `epoch + offset + k * interval`, so cameras given offsets i/N of the
/// interval do not all come due together.
#[derive(Debug, Clone, Copy)]
pub struct Grid {
    pub epoch: Instant,
    pub offset: Duration,
    pub interval: Duration,
}

impl Grid {
    /// The first of this grid's instants at or after `now`.
    pub fn slot(&self, now: Instant) -> Instant {
        let first = self.epoch + self.offset;
        let Some(late) = now.checked_duration_since(first) else {
            return first;
        };
        let k = (late.as_secs_f64() / self.interval.as_secs_f64()).ceil();
        let at = first + self.interval.mul_f64(k);
        // Float rounding can land a hair before `now`.
        if at < now {
            at + self.interval
        } else {
            at
        }
    }
}

/// When the sample at `t` on the timeline is due, the clock starting
/// (`origin`) at the first one reached — then, or with a `grid` at its next
/// instant; `None` when it is reached at or past the next sample's
/// (`next_t`) due time, so a newer one is waiting and this one is skipped.
fn due_at(
    origin: &mut Option<Instant>,
    now: Instant,
    t: f64,
    next_t: f64,
    skip: f64,
    grid: Option<&Grid>,
) -> Option<Instant> {
    let since = |at: f64| Duration::from_secs_f64((at - skip).max(0.0));
    let origin = *origin.get_or_insert_with(|| {
        let first = grid.map_or(now, |g| g.slot(now));
        first.checked_sub(since(t)).unwrap_or(first)
    });
    (now < origin + since(next_t)).then(|| origin + since(t))
}

/// What the pacer makes of a picture reached on the timeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sample {
    /// Between samples: not one of the `--fps` pictures.
    Between,
    /// A sample, skipped since the next is already due.
    Skip,
    /// A sample to process, in real time held until it is due.
    Process(Option<Instant>),
}

/// `--fps` samples of a file's timeline from `--skip-secs` on, and in real
/// time when each is due, which it skips, and each processed one's latency.
#[derive(Debug, Clone)]
pub struct Pacer {
    fps: f64,
    skip: f64,
    realtime: bool,
    grid: Option<Grid>,
    next_t: f64,
    /// `--pace realtime`: when the timeline's `--skip-secs` was due.
    origin: Option<Instant>,
    /// Samples skipped because a newer one was due when they were reached.
    pub skipped: u64,
    /// Due to result, ms, per processed sample in real time.
    pub latency: Vec<f64>,
}

impl Pacer {
    pub fn new(fps: f64, skip: f64, realtime: bool, grid: Option<Grid>) -> Self {
        Self {
            fps,
            skip,
            realtime,
            grid,
            next_t: skip,
            origin: None,
            skipped: 0,
            latency: Vec::new(),
        }
    }

    /// The picture at `t` on the timeline, reached at `now`.
    pub fn offer(&mut self, t: f64, now: Instant) -> Sample {
        if t + 1e-9 < self.next_t {
            return Sample::Between;
        }
        self.next_t += 1.0 / self.fps;
        if !self.realtime {
            return Sample::Process(None);
        }
        match due_at(
            &mut self.origin,
            now,
            t,
            self.next_t,
            self.skip,
            self.grid.as_ref(),
        ) {
            Some(at) => Sample::Process(Some(at)),
            None => {
                self.skipped += 1;
                Sample::Skip
            }
        }
    }

    /// A processed sample due `at` has its result now: its latency, ms.
    pub fn done(&mut self, at: Instant) -> f64 {
        let ms = at.elapsed().as_secs_f64() * 1e3;
        self.latency.push(ms);
        ms
    }
}

/// Why a run stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
    Eof,
    MaxFrames,
    Duration,
    Stall,
    /// Another camera of the run failed.
    Stopped,
}

/// A camera of a multi-camera run: its index (its pool lane and its tag in
/// status lines), when it started, and the flag any failing camera sets.
pub struct Cam<'a> {
    pub index: usize,
    pub stop: &'a std::sync::atomic::AtomicBool,
}

/// Per label: distinct ids of tracks that became true positives, their
/// present object-frames moving and stationary (from the frame they became
/// one), and the ids of every present track.
type Labels = BTreeMap<&'static str, (BTreeSet<u64>, u64, u64, BTreeSet<u64>)>;

struct State<'a> {
    opts: &'a Opts,
    rga: Rga,
    heap: DmaHeap,
    region: &'a Pool,
    full: Option<&'a Pool>,
    pipeline: Option<(Pipeline, Option<MotionBlit>, Geometry)>,
    shown: u64,
    k: usize,
    pacer: Pacer,
    started: Instant,
    /// `--duration`'s end, for the whole run.
    deadline: Option<Instant>,
    cam: Option<Cam<'a>>,
    last: Instant,
    /// Process CPU (user, system) when the last frame's record was made.
    cpu_mark: (f64, f64),
    out: Option<BufWriter<File>>,
    recs: Vec<Value>,
    labels: Labels,
    /// The status interval's start: when, frames, region passes, CPU.
    interval: (Instant, usize, f64, f64),
    /// The AU feeding started at (`--skip-secs`).
    start_au: usize,
}

fn cpu_total(c: (f64, f64)) -> f64 {
    c.0 + c.1
}

impl<'a> State<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        opts: &'a Opts,
        rga: Rga,
        heap: DmaHeap,
        region: &'a Pool,
        full: Option<&'a Pool>,
        started: Instant,
        deadline: Option<Instant>,
        grid: Option<Grid>,
        cam: Option<Cam<'a>>,
    ) -> Result<Self> {
        let out = opts
            .out
            .as_ref()
            .map(|p| File::create(tmp(p)).map(BufWriter::new))
            .transpose()
            .context("creating --out")?;
        let mut s = Self {
            pacer: Pacer::new(opts.fps, opts.skip_secs, opts.realtime, grid),
            start_au: 0,
            opts,
            rga,
            heap,
            region,
            full,
            pipeline: None,
            shown: 0,
            k: 0,
            started,
            deadline,
            cam,
            last: started,
            cpu_mark: (0.0, 0.0),
            out,
            recs: Vec::new(),
            labels: Labels::new(),
            interval: (started, 0, 0.0, 0.0),
        };
        s.cpu_mark = s.cpu();
        s.interval.3 = cpu_total(s.cpu_mark);
        Ok(s)
    }

    /// The CPU this run's figures count: the process's, or with several
    /// cameras this camera's own thread (its pool passes are apart, in
    /// `pass_cpu_ms`).
    fn cpu(&self) -> (f64, f64) {
        if self.cam.is_some() {
            thread_cpu_seconds()
        } else {
            cpu_seconds()
        }
    }

    fn tag(&self) -> String {
        self.cam
            .as_ref()
            .map_or(String::new(), |c| format!("cam {}: ", c.index))
    }

    fn done(&self) -> Option<End> {
        if self.opts.max_frames > 0 && self.k >= self.opts.max_frames {
            return Some(End::MaxFrames);
        }
        if self
            .cam
            .as_ref()
            .is_some_and(|c| c.stop.load(std::sync::atomic::Ordering::Relaxed))
        {
            return Some(End::Stopped);
        }
        let over = self.deadline.is_some_and(|d| Instant::now() >= d);
        over.then_some(End::Duration)
    }

    /// A file's picture: processed when it is the next sample of the
    /// stream's timeline.
    fn frame(&mut self, frame: Frame) -> Result<()> {
        let i = self.shown;
        self.shown += 1;
        let t = i as f64 / self.opts.src_fps;
        if self.done().is_some() {
            return Ok(());
        }
        let decode = self.last.elapsed().as_secs_f64() * 1e3;
        let due = match self.pacer.offer(t, Instant::now()) {
            Sample::Between | Sample::Skip => return Ok(()),
            Sample::Process(due) => due,
        };
        if let Some(at) = due {
            thread::sleep(at.saturating_duration_since(Instant::now()));
        }
        let mut rec = self.process(frame, t, i, decode)?;
        if let Some(at) = due {
            let ms = self.pacer.done(at);
            rec["latency_ms"] = round_to(ms, 3).into();
        }
        self.record(rec)?;
        Ok(())
    }

    fn drain(&mut self, dec: &mut MppDecoder) -> Result<()> {
        while self.done().is_none() {
            match dec.next_frame()? {
                Some(frame) => self.frame(frame)?,
                None => return Ok(()),
            }
        }
        Ok(())
    }

    /// One sample through the pipeline. Its passes hold `frame` (`Keep`):
    /// it is released when this returns and the last pass that blits from it
    /// has gone, whichever is later, so no queued or running pass can outlive
    /// the picture it crops, even when this returns early with an error.
    fn process(&mut self, frame: Frame, t: f64, i: u64, decode: f64) -> Result<Value> {
        let held = Arc::new(Mutex::new(frame));
        let keep: Keep = held.clone();
        let guard = held.lock().unwrap_or_else(|e| e.into_inner());
        let frame: &Frame = &guard;
        let cpu_before = self.cpu();
        let p = picture(frame)?;
        let g = frame.geometry();
        let shape = (p.height as usize, p.width as usize);
        let (w, h) = (f64::from(p.width), f64::from(p.height));
        if let Some((_, _, first)) = &self.pipeline {
            ensure!(
                (first.width, first.height) == (g.width, g.height),
                "the stream changed resolution from {}x{} to {}x{} at picture {i}; this tool runs one resolution, restart it",
                first.width,
                first.height,
                g.width,
                g.height
            );
        } else {
            let mut cfg = self.opts.config.clone();
            cfg.region_size = self.region.side as usize;
            cfg.full_size = self.full.map_or(self.region.side, |f| f.side) as usize;
            let pl = Pipeline::new(shape, cfg);
            let blit = pl
                .wants_motion()
                .then(|| MotionBlit::new(&self.rga, &self.heap, shape))
                .transpose()?;
            self.pipeline = Some((pl, blit, g));
        }
        let Some((pl, blit, _)) = self.pipeline.as_mut() else {
            bail!("no pipeline");
        };
        let clock = Instant::now();
        let lap = || clock.elapsed().as_secs_f64() * 1e3;
        let mut ms = Map::new();
        ms.insert("decode".into(), round_to(decode, 3).into());
        let t0 = lap();
        let luma = match blit.as_mut() {
            Some(b) => Some(b.luma(&self.rga, &self.heap, &p)?.0),
            None => None,
        };
        let t1 = lap();
        let (motion, calibrating) = luma.map_or((Vec::new(), false), |l| pl.motion(&l));
        let t2 = lap();
        let plan = pl.plan(&motion, calibrating);
        let t3 = lap();
        let (reply, done) = channel();
        let full_pool = self.full.unwrap_or(self.region);
        let full_map = plan.full.map(|_| letterbox_crop(w, h, full_pool.side));
        let lane = self.cam.as_ref().map_or(0, |c| c.index);
        let pools: Vec<&Pool> = [Some(self.region), self.full]
            .into_iter()
            .flatten()
            .collect();
        // Giving up on this sample's answers: its passes still queued go
        // (those running keep the frame through `keep` until they end).
        let cancel = |e: anyhow::Error| {
            for p in &pools {
                p.cancel(lane);
            }
            e
        };
        if let Some((crop, _)) = full_map {
            full_pool
                .submit_on(
                    lane,
                    Job {
                        index: 0,
                        picture: p,
                        crop,
                        reply: reply.clone(),
                        keep: Some(keep.clone()),
                    },
                )
                .map_err(cancel)?;
        }
        let maps: Vec<Mapping> = plan
            .regions
            .iter()
            .enumerate()
            .map(|(j, (r, _))| {
                let (crop, m) = region_crop(*r, w, h, self.region.side);
                let job = Job {
                    index: j + 1,
                    picture: p,
                    crop,
                    reply: reply.clone(),
                    keep: Some(keep.clone()),
                };
                self.region.submit_on(lane, job).map(|()| m)
            })
            .collect::<Result<_>>()
            .map_err(cancel)?;
        drop(keep);
        drop(reply);
        let mut rows = vec![None; maps.len() + 1];
        let (mut crop_ms, mut card_ms, mut head_ms, mut pass_cpu, mut wait_ms) =
            (0.0, 0.0, 0.0, 0.0, 0.0);
        let n = maps.len() + usize::from(full_map.is_some());
        let mut failed = None;
        for d in collect(&done, n, &pools).map_err(cancel)? {
            crop_ms += d.blit_ms;
            card_ms += d.run_ms;
            head_ms += d.decode_ms;
            pass_cpu += d.cpu_ms;
            wait_ms += d.wait_ms;
            match d.rows {
                Ok(r) => rows[d.index] = Some(r),
                Err(e) => failed = failed.or(Some(e)),
            }
        }
        if let Some(e) = failed {
            return Err(e);
        }
        let t4 = lap();
        let full = full_map.map(|(_, m)| (rows[0].take().unwrap_or_default(), m));
        let regions = maps
            .into_iter()
            .zip(rows.into_iter().skip(1))
            .map(|(m, r)| (r.unwrap_or_default(), m))
            .collect();
        let mut rec = pl.finish(plan, full, regions, t);
        let t5 = lap();
        for (name, v) in [
            ("motion_blit", t1 - t0),
            ("motion", t2 - t1),
            ("select", t3 - t2),
            ("crop", crop_ms),
            ("card", card_ms),
            ("head", head_ms),
            ("wait", wait_ms),
            ("detect", t4 - t3),
            ("track", t5 - t4),
        ] {
            ms.insert(name.into(), round_to(v, 3).into());
        }
        rec["ms"] = Value::Object(ms);
        rec["src_frame"] = i.into();
        rec["pass_cpu_ms"] = round_to(pass_cpu, 3).into();
        let cpu = self.cpu();
        rec["cpu_process_ms"] = round_to((cpu_total(cpu) - cpu_total(cpu_before)) * 1e3, 3).into();
        Ok(rec)
    }

    /// The frame's line, its share of the summary, and the status line when
    /// one is due. `cpu_ms` is all the process's CPU since the last record:
    /// this frame's processing and the decoding and reading before it.
    fn record(&mut self, mut rec: Value) -> Result<()> {
        let cpu = self.cpu();
        rec["cpu_ms"] = round_to((cpu_total(cpu) - cpu_total(self.cpu_mark)) * 1e3, 3).into();
        self.cpu_mark = cpu;
        if let Some(out) = &mut self.out {
            writeln!(out, "{rec}")?;
        }
        let tracked = rec["tracked"].as_array().cloned().unwrap_or_default();
        for o in tracked.iter().filter(|o| o["present"] == true) {
            let label = crate::coco::name(o["class_id"].as_i64().unwrap_or(-1) as i32);
            let e = self.labels.entry(label).or_default();
            e.3.extend(o["id"].as_u64());
            if o["false_positive"] == true {
                continue;
            }
            e.0.extend(o["id"].as_u64());
            if o["stationary"] == true {
                e.2 += 1;
            } else {
                e.1 += 1;
            }
        }
        if !self.opts.quiet && self.k.is_multiple_of(25) {
            eprintln!(
                "{}frame {}: {} regions + {} full, {} dets, {} ms",
                self.tag(),
                self.k,
                rec["n_region_passes"],
                rec["n_full_passes"],
                rec["detections"].as_array().map_or(0, Vec::len),
                STAGES
                    .iter()
                    .filter(|&&s| s != "crop")
                    .filter_map(|s| rec["ms"][s].as_f64())
                    .sum::<f64>()
                    .round()
            );
        }
        self.recs.push(json!({
            "n_region_passes": rec["n_region_passes"], "n_full_passes": rec["n_full_passes"],
            "overflow": rec["overflow"], "regions": rec["regions"], "ms": rec["ms"],
            "n_motion": rec["n_motion"], "cpu_ms": rec["cpu_ms"], "cpu_process_ms": rec["cpu_process_ms"],
            "pass_cpu_ms": rec["pass_cpu_ms"],
        }));
        self.k += 1;
        self.last = Instant::now();
        let (since, k0, passes0, cpu0) = self.interval;
        if since.elapsed() >= self.opts.status {
            let n = self.k - k0;
            let passes: f64 = self
                .recs
                .iter()
                .map(|r| r["n_region_passes"].as_f64().unwrap_or(0.0))
                .sum();
            let mut present: BTreeMap<&str, usize> = BTreeMap::new();
            for o in tracked.iter().filter(|o| o["present"] == true) {
                *present
                    .entry(crate::coco::name(
                        o["class_id"].as_i64().unwrap_or(-1) as i32
                    ))
                    .or_default() += 1;
            }
            let wall = since.elapsed().as_secs_f64();
            eprintln!(
                "{}status {:.0} s: {n} frames in {wall:.0} s, {:.2} regions/frame, tracked now {present:?}, {:.2} cores busy",
                self.tag(),
                self.started.elapsed().as_secs_f64(),
                (passes - passes0) / n.max(1) as f64,
                (cpu_total(cpu) - cpu0) / wall
            );
            self.interval = (Instant::now(), self.k, passes, cpu_total(cpu));
        }
        Ok(())
    }
}

fn summary(s: &State, wall: f64, cpu: (f64, f64), dec: &MppDecoder, end: End) -> Value {
    let recs = &s.recs;
    let n = recs.len().max(1) as f64;
    let num = |r: &Value, k: &str| r[k].as_f64().unwrap_or(0.0);
    let rp: Vec<f64> = recs.iter().map(|r| num(r, "n_region_passes")).collect();
    let fp: Vec<f64> = recs.iter().map(|r| num(r, "n_full_passes")).collect();
    let mean = |v: &[f64]| round_to(v.iter().sum::<f64>() / n, 3);
    let share = |f: &dyn Fn(usize) -> bool| {
        round_to((0..recs.len()).filter(|&i| f(i)).count() as f64 / n, 3)
    };
    let p95 = |v: &[f64]| {
        if v.is_empty() {
            Value::Null
        } else {
            round_to(percentile(v, 95.0), 3).into()
        }
    };
    let ms = |r: &Value, st: &str| r["ms"][st].as_f64().unwrap_or(0.0);
    let mut stage = Map::new();
    for st in STAGES.iter().chain(["card", "head", "wait"].iter()) {
        let v: Vec<f64> = recs.iter().map(|r| ms(r, st)).collect();
        stage.insert((*st).into(), json!({"mean": mean(&v), "p95": p95(&v)}));
    }
    let frame_ms: Vec<f64> = recs
        .iter()
        .map(|r| {
            STAGES
                .iter()
                .filter(|&&st| st != "crop")
                .map(|st| ms(r, st))
                .sum()
        })
        .collect();
    let kinds: Map<String, Value> = Kind::ALL
        .iter()
        .map(|k| {
            (
                k.name().into(),
                mean(
                    &recs
                        .iter()
                        .map(|r| num(&r["regions"], k.name()))
                        .collect::<Vec<_>>(),
                )
                .into(),
            )
        })
        .collect();
    let by_motion = |moving: bool| {
        let part: Vec<&Value> = recs
            .iter()
            .filter(|r| (num(r, "n_motion") > 0.0) == moving)
            .collect();
        let k = part.len().max(1) as f64;
        let sum = |key: &str| part.iter().map(|r| num(r, key)).sum::<f64>();
        json!({
            "frames": part.len(), "cpu_ms_sum": round_to(sum("cpu_ms"), 1),
            "cpu_ms_mean": round_to(sum("cpu_ms") / k, 2), "cpu_process_ms_mean": round_to(sum("cpu_process_ms") / k, 2),
            "card_ms_mean": round_to(part.iter().map(|r| ms(r, "card")).sum::<f64>() / k, 2),
        })
    };
    let labels: Map<String, Value> = s
        .labels
        .iter()
        .map(|(l, (ids, moving, still, all))| {
            ((*l).into(), json!({"distinct_tracked": ids.len(), "object_frames_moving": moving, "object_frames_stationary": still,
                                 "false_positive_tracks": all.difference(ids).count()}))
        })
        .collect();
    let contexts = s.region.len() + s.full.map_or(0, Pool::len);
    let card_ms: f64 = recs.iter().map(|r| ms(r, "card")).sum();
    let stats = dec.stats();
    let o = s.opts;
    let passes = rp.iter().sum::<f64>() + fp.iter().sum::<f64>();
    let lat = &s.pacer.latency;
    let realtime = (o.realtime && !o.live).then(|| {
        json!({
            "frames_due": recs.len() as u64 + s.pacer.skipped, "frames_processed": recs.len(),
            "frames_skipped": s.pacer.skipped,
            "latency_ms": {
                "mean": (!lat.is_empty()).then(|| round_to(lat.iter().sum::<f64>() / lat.len() as f64, 2)),
                "p95": p95(lat), "max": lat.iter().copied().reduce(f64::max).map(|m| round_to(m, 2)),
            },
        })
    });
    let mut sum = json!({
        "source": if o.live { Some("live".to_string()) } else { o.input.file_name().map(|f| f.to_string_lossy().into_owned()) },
        "live": o.live, "end": format!("{end:?}").to_lowercase(),
        "mode": o.mode_name, "startup": o.startup_name, "cap": o.config.cap,
        "pace": if o.live { "arrival" } else if o.realtime { "realtime" } else { "max" },
        "region_side": s.region.side, "region_head": s.region.head(),
        "frames": recs.len(), "frames_processed": recs.len(), "pictures_decoded": stats.frames,
        "wall_s": round_to(wall, 2), "fps_achieved": round_to(recs.len() as f64 / wall, 2),
        "regions_per_frame_mean": mean(&rp), "regions_per_frame_p95": p95(&rp),
        "zero_region_frames_share": share(&|i| rp[i] == 0.0),
        "zero_pass_frames_share": share(&|i| rp[i] + fp[i] == 0.0),
        "region_passes_per_frame": mean(&rp), "full_passes_per_frame": mean(&fp),
        "passes_per_frame": round_to((rp.iter().sum::<f64>() + fp.iter().sum::<f64>()) / n, 3),
        "card_busy_share": round_to(card_ms / (wall * 1e3 * contexts.max(1) as f64), 4),
        "overflow_frames": recs.iter().filter(|r| r["overflow"] == true).count(),
        "kinds_per_frame": kinds, "stage_ms": stage,
        "frame_ms": {"mean": mean(&frame_ms), "p95": p95(&frame_ms)},
        "cpu_s_process": round_to(cpu.0 + cpu.1, 2), "cpu_s_user": round_to(cpu.0, 2), "cpu_s_system": round_to(cpu.1, 2),
        "cpu_ms_per_frame": round_to((cpu.0 + cpu.1) * 1e3 / n, 2),
        "cpu_cores_busy": round_to((cpu.0 + cpu.1) / wall, 3),
        "by_motion": {"with_motion": by_motion(true), "without_motion": by_motion(false)},
        "labels": labels,
        "decoder": {"aus_accepted": stats.accepted, "frames": stats.frames, "input_full": stats.input_full,
                    "errinfo": stats.errinfo, "discarded": stats.discarded, "info_changes": stats.info_changes,
                    "frames_shown": s.shown},
        "backends": {"region": s.region.report(), "full": s.full.map(Pool::report)},
    });
    sum["backend"] = o.backend_name().into();
    sum["skip_secs"] = o.skip_secs.into();
    sum["start_au"] = s.start_au.into();
    sum["realtime"] = realtime.into();
    sum["passes_per_s"] = round_to(passes / wall, 2).into();
    // The context threads' CPU over this frame's passes (blit, run, and on
    // rknn2 the head's decode): part of `cpu_process_ms`, which counts every
    // thread.
    let pass_cpu: Vec<f64> = recs.iter().map(|r| num(r, "pass_cpu_ms")).collect();
    sum["pass_cpu_ms_per_frame"] = json!({"mean": mean(&pass_cpu), "p95": p95(&pass_cpu)});
    sum
}

/// One AU into MPP; while MPP is full, its pictures are taken by `take`.
fn put(
    dec: &mut MppDecoder,
    au: &[u8],
    pts: i64,
    take: &mut dyn FnMut(&mut MppDecoder) -> Result<()>,
) -> Result<()> {
    let mut since = Instant::now();
    while dec.put(au, pts)? == Put::Full {
        let busy = Instant::now();
        take(dec)?;
        since += busy.elapsed();
        ensure!(
            since.elapsed() < DEADLINE,
            "MPP stayed full for {DEADLINE:?} at AU {pts}"
        );
        thread::sleep(Duration::from_millis(1));
    }
    Ok(())
}

/// A file's run; `shared` is its bytes when the run already holds them
/// (cameras on one clip read it once).
fn file(s: &mut State, dec: &mut MppDecoder, shared: Option<&[u8]>) -> Result<End> {
    let o = s.opts;
    let owned;
    let data = match shared {
        Some(d) => d,
        None => {
            owned = std::fs::read(&o.input)
                .with_context(|| format!("reading {}", o.input.display()))?;
            &owned[..]
        }
    };
    let aus = split(data);
    ensure!(
        !aus.is_empty(),
        "{} holds no H.264 access units",
        o.input.display()
    );
    let first = (o.skip_secs * o.src_fps - 1e-6).ceil().max(0.0) as usize;
    ensure!(
        first < aus.len(),
        "--skip-secs {} is picture {first}, past the file's {} access units",
        o.skip_secs,
        aus.len()
    );
    let (at, params) = seek(data, &aus, first);
    s.start_au = at;
    s.shown = at as u64;
    for (index, au) in aus.iter().enumerate().skip(at) {
        if let Some(end) = s.done() {
            return Ok(end);
        }
        let bytes = if index == at && !params.is_empty() {
            [&params[..], &data[au.clone()]].concat()
        } else {
            data[au.clone()].to_vec()
        };
        put(dec, &bytes, index as i64, &mut |d| s.drain(d))?;
        s.drain(dec)?;
    }
    let mut finishing = Instant::now();
    while s.done().is_none() && !dec.eos() && finishing.elapsed() < DEADLINE {
        dec.finish()?;
        let busy = Instant::now();
        s.drain(dec)?;
        finishing += busy.elapsed();
        thread::sleep(Duration::from_millis(1));
    }
    Ok(s.done().unwrap_or(End::Eof))
}

/// The stream's bytes as they arrive, on a thread, copied to `--tee`; the
/// channel closes at the end of the stream, with an error if reading failed.
fn reader(o: &Opts) -> Result<Receiver<Result<Vec<u8>>>> {
    let mut tee = o
        .tee
        .as_ref()
        .map(File::create)
        .transpose()
        .context("creating --tee")?;
    let path = o.input.clone();
    let (tx, rx) = channel();
    thread::spawn(move || {
        let mut src: Box<dyn std::io::Read> = if path.as_os_str() == "-" {
            Box::new(std::io::stdin())
        } else {
            match File::open(&path) {
                Ok(f) => Box::new(f),
                Err(e) => {
                    let _ = tx.send(Err(anyhow::anyhow!("opening {}: {e}", path.display())));
                    return;
                }
            }
        };
        let mut buf = vec![0u8; 1 << 16];
        loop {
            let chunk = match src.read(&mut buf) {
                Ok(0) => return,
                Ok(n) => buf[..n].to_vec(),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    let _ = tx.send(Err(anyhow::anyhow!("reading the stream: {e}")));
                    return;
                }
            };
            if let Some(t) = &mut tee {
                if let Err(e) = t.write_all(&chunk) {
                    let _ = tx.send(Err(anyhow::anyhow!("writing --tee: {e}")));
                    return;
                }
            }
            if tx.send(Ok(chunk)).is_err() {
                return;
            }
        }
    });
    Ok(rx)
}

fn live(s: &mut State, dec: &mut MppDecoder) -> Result<End> {
    let rx = reader(s.opts)?;
    let period = Duration::from_secs_f64(1.0 / s.opts.fps);
    let mut splitter = Splitter::default();
    let (mut newest, mut last_proc, mut arrived) =
        (None::<(Frame, u64)>, None::<Instant>, Instant::now());
    let mut pts = 0i64;
    // Every picture MPP has: the newest kept, the older ones returned to it.
    let take =
        |s: &mut State, d: &mut MppDecoder, newest: &mut Option<(Frame, u64)>| -> Result<()> {
            while let Some(f) = d.next_frame()? {
                *newest = Some((f, s.shown));
                s.shown += 1;
            }
            Ok(())
        };
    let end = loop {
        if let Some(end) = s.done() {
            break end;
        }
        let mut chunks = match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(c) => vec![c?],
            Err(RecvTimeoutError::Timeout) if arrived.elapsed() >= s.opts.stall => {
                break End::Stall
            }
            Err(RecvTimeoutError::Timeout) => Vec::new(),
            Err(RecvTimeoutError::Disconnected) => break End::Eof,
        };
        // Everything that has arrived is decoded before a picture is chosen.
        while let Ok(c) = rx.try_recv() {
            chunks.push(c?);
        }
        if !chunks.is_empty() {
            arrived = Instant::now();
        }
        for chunk in chunks {
            for au in splitter.push(&chunk) {
                put(dec, &au, pts, &mut |d| take(s, d, &mut newest))?;
                pts += 1;
                take(s, dec, &mut newest)?;
            }
        }
        take(s, dec, &mut newest)?;
        if newest.is_some() && last_proc.is_none_or(|t| t.elapsed() >= period) {
            let Some((frame, i)) = newest.take() else {
                continue;
            };
            last_proc = Some(Instant::now());
            let decode = s.last.elapsed().as_secs_f64() * 1e3;
            let rec = s.process(frame, s.started.elapsed().as_secs_f64(), i, decode)?;
            s.record(rec)?;
        }
    };
    if end == End::Eof {
        if let Some(au) = splitter.finish() {
            put(dec, &au, pts, &mut |d| take(s, d, &mut newest))?;
        }
    }
    Ok(end)
}

/// The region pool and, with `--full-model`, the full-frame pool.
pub fn pools(o: &Opts) -> Result<(crate::card::Hw, Pool, Option<Pool>)> {
    let hw = crate::hw(o)?;
    let region = Pool::open("region", &hw, &o.model, &o.masks, true)?;
    let full_hw = crate::card::Hw {
        kind: None,
        ..hw.clone()
    };
    let full = o
        .full_model
        .as_ref()
        .map(|m| Pool::open("full", &full_hw, m, &o.full_masks, true))
        .transpose()?;
    Ok((hw, region, full))
}

pub fn run(o: &Opts) -> Result<()> {
    let (hw, region, full) = pools(o)?;
    let mut dec = MppDecoder::open()?;
    let heap = DmaHeap::open(&hw.heap)?;
    let started = Instant::now();
    let deadline = o.duration.map(|d| started + Duration::from_secs_f64(d));
    let cpu0 = cpu_seconds();
    let mut s = State::new(
        o,
        hw.rga,
        heap,
        &region,
        full.as_ref(),
        started,
        deadline,
        None,
        None,
    )?;
    let end = if o.live {
        live(&mut s, &mut dec)?
    } else {
        file(&mut s, &mut dec, None)?
    };
    let wall = started.elapsed().as_secs_f64();
    let cpu1 = cpu_seconds();
    let sum = summary(&s, wall, (cpu1.0 - cpu0.0, cpu1.1 - cpu0.1), &dec, end);
    if let (Some(mut w), Some(p)) = (s.out.take(), &o.out) {
        w.flush()?;
        drop(w);
        std::fs::rename(tmp(p), p)?;
        std::fs::write(
            format!("{}.summary.json", p.display()),
            serde_json::to_string_pretty(&sum)?,
        )?;
    }
    println!("{}", serde_json::to_string_pretty(&sum)?);
    eprintln!("{}", result_line(&sum));
    ensure!(
        end != End::Stall,
        "watchdog: no input for {:?}; the stream stalled",
        o.stall
    );
    Ok(())
}

/// One camera of a multi-camera run, finished: its summary and the
/// latency of each processed sample (for the run's percentiles).
pub struct CamRun {
    pub summary: Value,
    pub latency: Vec<f64>,
}

/// One camera on the shared pools, on the calling thread: `o` is the run's
/// options with this camera's clip (`data`, its bytes), `--skip-secs` and
/// `--out` file. Its
/// samples fall on `grid` (in real time); it stops at `deadline`, or when
/// `cam.stop` is set. Its CPU figures are this thread's (decode feeding,
/// motion, selection, merge and tracker); its passes' are `pass_cpu_ms`.
#[allow(clippy::too_many_arguments)]
pub fn camera(
    o: &Opts,
    hw: &crate::card::Hw,
    region: &Pool,
    full: Option<&Pool>,
    deadline: Option<Instant>,
    grid: Option<Grid>,
    cam: Cam,
    data: &[u8],
) -> Result<CamRun> {
    let mut dec = MppDecoder::open()?;
    let heap = DmaHeap::open(&hw.heap)?;
    let started = Instant::now();
    let cpu0 = thread_cpu_seconds();
    let mut s = State::new(
        o,
        hw.rga,
        heap,
        region,
        full,
        started,
        deadline,
        grid,
        Some(cam),
    )?;
    let end = file(&mut s, &mut dec, Some(data))?;
    let wall = started.elapsed().as_secs_f64();
    let cpu1 = thread_cpu_seconds();
    let mut sum = summary(&s, wall, (cpu1.0 - cpu0.0, cpu1.1 - cpu0.1), &dec, end);
    if let Some(m) = sum.as_object_mut() {
        // The pools are the run's, reported once in its totals.
        m.remove("backends");
        m.insert("cpu_scope".into(), "camera thread".into());
    }
    if let (Some(mut w), Some(p)) = (s.out.take(), &o.out) {
        w.flush()?;
        drop(w);
        std::fs::rename(tmp(p), p)?;
    }
    Ok(CamRun {
        summary: sum,
        latency: std::mem::take(&mut s.pacer.latency),
    })
}

/// The summary as one `result key=value ...` line, for scripts without a
/// JSON reader: the figures as numbers, and the ones a shell totals again
/// as integers (`*100` hundredths, `_ms` whole ms).
pub fn result_line(sum: &Value) -> String {
    let f = |v: &Value| v.as_f64().unwrap_or(-1.0);
    let rt = &sum["realtime"];
    let pairs = [
        ("frames_due", f(&rt["frames_due"])),
        ("frames_processed", f(&sum["frames_processed"])),
        ("frames_skipped", f(&rt["frames_skipped"])),
        ("regions_per_frame", f(&sum["regions_per_frame_mean"])),
        ("passes_per_frame", f(&sum["passes_per_frame"])),
        ("passes_per_s", f(&sum["passes_per_s"])),
        ("latency_mean_ms", f(&rt["latency_ms"]["mean"])),
        ("latency_p95_ms", f(&rt["latency_ms"]["p95"])),
        ("latency_max_ms", f(&rt["latency_ms"]["max"])),
        ("cores_busy", f(&sum["cpu_cores_busy"])),
        ("wall_s", f(&sum["wall_s"])),
    ];
    let mut line = format!(
        "result backend={} mode={} end={}",
        sum["backend"].as_str().unwrap_or("-"),
        sum["mode"].as_str().unwrap_or("-"),
        sum["end"].as_str().unwrap_or("-")
    );
    for (k, v) in pairs {
        line.push_str(&format!(" {k}={v}"));
    }
    let int = |v: f64| if v < 0.0 { -1 } else { v.round() as i64 };
    for (k, v) in [
        ("rpf100", f(&sum["regions_per_frame_mean"]) * 100.0),
        ("pps100", f(&sum["passes_per_s"]) * 100.0),
        ("cores100", f(&sum["cpu_cores_busy"]) * 100.0),
        ("skipped_n", f(&rt["frames_skipped"])),
        ("due_n", f(&rt["frames_due"])),
        ("lat_p95_ms", f(&rt["latency_ms"]["p95"])),
        ("lat_max_ms", f(&rt["latency_ms"]["max"])),
    ] {
        line.push_str(&format!(" {k}={}", int(v)));
    }
    line
}

fn tmp(p: &Path) -> std::path::PathBuf {
    let mut s = p.as_os_str().to_owned();
    s.push(".tmp");
    s.into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sample_is_due_on_the_timeline_from_the_first_and_skipped_once_the_next_is_due() {
        let start = Instant::now();
        let ms = |v: u64| Duration::from_millis(v);
        let mut origin = None;
        // 30 s into the file at 5 fps: the first sample starts the clock.
        assert_eq!(
            due_at(&mut origin, start, 30.0, 30.2, 30.0, None),
            Some(start)
        );
        // The next, reached early, is due 200 ms on.
        assert_eq!(
            due_at(&mut origin, start + ms(50), 30.2, 30.4, 30.0, None),
            Some(start + ms(200))
        );
        // Reached late but before the one after it: processed late.
        assert_eq!(
            due_at(&mut origin, start + ms(550), 30.4, 30.6, 30.0, None),
            Some(start + ms(400))
        );
        // Reached once the one after it is due: skipped.
        assert_eq!(
            due_at(&mut origin, start + ms(800), 30.6, 30.8, 30.0, None),
            None
        );
    }
}

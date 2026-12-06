//! The run: an H.264 Annex-B file through MPP, every access unit decoded,
//! frames sampled at `--fps` of the stream's timeline (display order at
//! `--src-fps`), each sampled frame through the pipeline on the hardware,
//! one JSON line per frame and the prototype's summary at the end, with the
//! process's CPU time beside the wall time.

use std::fs::File;
use std::io::{BufWriter, Write as _};
use std::ops::Range;
use std::path::Path;
use std::sync::mpsc::channel;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context as _, Result};
use serde_json::{json, Map, Value};

use crate::board::dma::{DmaBuf, DmaHeap};
use crate::board::mpp::{Frame, MppDecoder, Put};
use crate::card::{collect, letterbox_crop, region_crop, Job, Pool};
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

/// Access units by H.264's first-NAL rules, as `cairn_rockchip`'s probe
/// splits them: an AUD, an SEI/SPS/PPS after a VCL NAL, or a slice with
/// `first_mb_in_slice` 0 after one starts the next.
pub fn split_aus(data: &[u8]) -> Vec<Range<usize>> {
    let mut aus: Vec<Range<usize>> = Vec::new();
    let (mut seen_vcl, mut i) = (false, 0);
    while i + 3 < data.len() {
        if data[i..i + 3] != [0, 0, 1] {
            i += 1;
            continue;
        }
        let at = if i > 0 && data[i - 1] == 0 { i - 1 } else { i };
        let header = i + 3;
        i = header;
        let ty = data[header] & 0x1f;
        let vcl = ty == 1 || ty == 5;
        let first_slice = data.get(header + 1).is_some_and(|b| b & 0x80 != 0);
        if aus.is_empty() || ty == 9 || (seen_vcl && (matches!(ty, 6..=8) || (vcl && first_slice)))
        {
            if let Some(last) = aus.last_mut() {
                last.end = at;
            }
            aus.push(at..data.len());
            seen_vcl = false;
        }
        seen_vcl |= vcl;
    }
    aus
}

/// User and system CPU seconds of the whole process, all threads.
pub fn cpu_seconds() -> (f64, f64) {
    // SAFETY: plain data, filled by the call.
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: a live out-struct.
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
    let s = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
    (s(u.ru_utime), s(u.ru_stime))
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

struct State<'a> {
    opts: &'a Opts,
    rga: Rga,
    heap: DmaHeap,
    region: &'a Pool,
    full: Option<&'a Pool>,
    pipeline: Option<(Pipeline, Option<MotionBlit>)>,
    shown: u64,
    k: usize,
    next_t: f64,
    started: Instant,
    last: Instant,
    out: Option<BufWriter<File>>,
    recs: Vec<Value>,
}

impl State<'_> {
    fn done(&self) -> bool {
        self.opts.max_frames > 0 && self.k >= self.opts.max_frames
    }

    fn frame(&mut self, frame: Frame) -> Result<()> {
        let i = self.shown;
        self.shown += 1;
        let t = i as f64 / self.opts.src_fps;
        if self.done() || t + 1e-9 < self.next_t {
            return Ok(());
        }
        let decode = self.last.elapsed().as_secs_f64() * 1e3;
        if self.opts.realtime {
            let due = self.started + Duration::from_secs_f64(t);
            thread::sleep(due.saturating_duration_since(Instant::now()));
        }
        let rec = self.process(&frame, t, i, decode)?;
        drop(frame);
        if let Some(out) = &mut self.out {
            writeln!(out, "{rec}")?;
        }
        if !self.opts.quiet && self.k.is_multiple_of(25) {
            eprintln!(
                "frame {}: {} regions + {} full, {} dets, {} ms",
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
        }));
        self.k += 1;
        self.next_t += 1.0 / self.opts.fps;
        self.last = Instant::now();
        Ok(())
    }

    fn process(&mut self, frame: &Frame, t: f64, i: u64, decode: f64) -> Result<Value> {
        let p = picture(frame)?;
        let shape = (p.height as usize, p.width as usize);
        let (w, h) = (f64::from(p.width), f64::from(p.height));
        if self.pipeline.is_none() {
            let mut cfg = self.opts.config.clone();
            cfg.region_size = self.region.side as usize;
            cfg.full_size = self.full.map_or(self.region.side, |f| f.side) as usize;
            let pl = Pipeline::new(shape, cfg);
            let blit = pl
                .wants_motion()
                .then(|| MotionBlit::new(&self.rga, &self.heap, shape))
                .transpose()?;
            self.pipeline = Some((pl, blit));
        }
        let Some((pl, blit)) = self.pipeline.as_mut() else {
            bail!("no pipeline");
        };
        let clock = Instant::now();
        let lap = || clock.elapsed().as_secs_f64() * 1e3;
        let mut ms = Map::new();
        ms.insert("decode".into(), decode.into());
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
        if let Some((crop, _)) = full_map {
            full_pool.submit(Job {
                index: 0,
                picture: p,
                crop,
                reply: reply.clone(),
            })?;
        }
        let maps: Vec<Mapping> = plan
            .regions
            .iter()
            .enumerate()
            .map(|(j, (r, _))| {
                let (crop, m) = region_crop(*r, w, h, self.region.side);
                self.region
                    .submit(Job {
                        index: j + 1,
                        picture: p,
                        crop,
                        reply: reply.clone(),
                    })
                    .map(|()| m)
            })
            .collect::<Result<_>>()?;
        drop(reply);
        let mut rows = vec![None; maps.len() + 1];
        let (mut crop_ms, mut card_ms) = (0.0, 0.0);
        // Every job answers before any error is raised: until then the
        // contexts may still be reading the frame this call holds.
        let n = maps.len() + usize::from(full_map.is_some());
        let pools: Vec<&Pool> = [Some(self.region), self.full]
            .into_iter()
            .flatten()
            .collect();
        let mut failed = None;
        for d in collect(&done, n, &pools)? {
            crop_ms += d.blit_ms;
            card_ms += d.run_ms;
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
            ("detect", t4 - t3),
            ("track", t5 - t4),
        ] {
            ms.insert(name.into(), round_to(v, 3).into());
        }
        rec["ms"] = Value::Object(ms);
        rec["src_frame"] = i.into();
        Ok(rec)
    }

    fn drain(&mut self, dec: &mut MppDecoder) -> Result<()> {
        while !self.done() {
            match dec.next_frame()? {
                Some(frame) => self.frame(frame)?,
                None => return Ok(()),
            }
        }
        Ok(())
    }
}

fn summary(s: &State, wall: f64, cpu: (f64, f64), dec: &MppDecoder) -> Value {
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
    let mut stage = Map::new();
    for st in STAGES.iter().chain(["card"].iter()) {
        let v: Vec<f64> = recs
            .iter()
            .map(|r| r["ms"][st].as_f64().unwrap_or(0.0))
            .collect();
        stage.insert((*st).into(), json!({"mean": mean(&v), "p95": p95(&v)}));
    }
    let frame_ms: Vec<f64> = recs
        .iter()
        .map(|r| {
            STAGES
                .iter()
                .filter(|&&st| st != "crop")
                .map(|st| r["ms"][st].as_f64().unwrap_or(0.0))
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
    let stats = dec.stats();
    let o = s.opts;
    json!({
        "source": o.input.file_name().map(|f| f.to_string_lossy().into_owned()),
        "mode": o.mode_name, "startup": o.startup_name, "cap": o.config.cap, "pace": if o.realtime { "realtime" } else { "max" },
        "frames": recs.len(), "wall_s": round_to(wall, 2),
        "fps_achieved": round_to(recs.len() as f64 / wall, 2),
        "regions_per_frame_mean": mean(&rp), "regions_per_frame_p95": p95(&rp),
        "zero_region_frames_share": share(&|i| rp[i] == 0.0),
        "zero_pass_frames_share": share(&|i| rp[i] + fp[i] == 0.0),
        "region_passes_per_frame": mean(&rp), "full_passes_per_frame": mean(&fp),
        "passes_per_frame": round_to((rp.iter().sum::<f64>() + fp.iter().sum::<f64>()) / n, 3),
        "overflow_frames": recs.iter().filter(|r| r["overflow"] == true).count(),
        "kinds_per_frame": kinds, "stage_ms": stage,
        "frame_ms": {"mean": mean(&frame_ms), "p95": p95(&frame_ms)},
        "cpu_s_process": round_to(cpu.0 + cpu.1, 2), "cpu_s_user": round_to(cpu.0, 2), "cpu_s_system": round_to(cpu.1, 2),
        "cpu_ms_per_frame": round_to((cpu.0 + cpu.1) * 1e3 / n, 2),
        "cpu_cores_busy": round_to((cpu.0 + cpu.1) / wall, 2),
        "decoder": {"aus_accepted": stats.accepted, "frames": stats.frames, "input_full": stats.input_full,
                    "errinfo": stats.errinfo, "discarded": stats.discarded, "frames_shown": s.shown},
        "backends": {"region": s.region.report(), "full": s.full.map(Pool::report)},
    })
}

pub fn run(o: &Opts) -> Result<()> {
    let data = std::fs::read(&o.input).with_context(|| format!("reading {}", o.input.display()))?;
    let aus = split_aus(&data);
    ensure!(
        !aus.is_empty(),
        "{} holds no H.264 access units",
        o.input.display()
    );
    let cpu0 = cpu_seconds();
    let hw = crate::hw(o)?;
    let region = Pool::open("region", &hw, &o.model, &o.masks, true)?;
    let full = o
        .full_model
        .as_ref()
        .map(|m| Pool::open("full", &hw, m, &o.full_masks, true))
        .transpose()?;
    let mut dec = MppDecoder::open()?;
    let out = o
        .out
        .as_ref()
        .map(|p| File::create(tmp(p)).map(BufWriter::new))
        .transpose()
        .context("creating --out")?;
    let started = Instant::now();
    let mut s = State {
        opts: o,
        rga: hw.rga,
        heap: DmaHeap::open(&hw.heap)?,
        region: &region,
        full: full.as_ref(),
        pipeline: None,
        shown: 0,
        k: 0,
        next_t: 0.0,
        started,
        last: started,
        out,
        recs: Vec::new(),
    };
    for (index, au) in aus.iter().enumerate() {
        if s.done() {
            break;
        }
        let mut full_since = Instant::now();
        while dec.put(&data[au.clone()], index as i64)? == Put::Full {
            let busy = Instant::now();
            s.drain(&mut dec)?;
            full_since += busy.elapsed();
            ensure!(
                full_since.elapsed() < DEADLINE,
                "MPP stayed full for {DEADLINE:?} at AU {index}"
            );
            thread::sleep(Duration::from_millis(1));
        }
        s.drain(&mut dec)?;
    }
    let mut finishing = Instant::now();
    while !s.done() && !dec.eos() && finishing.elapsed() < DEADLINE {
        dec.finish()?;
        let busy = Instant::now();
        s.drain(&mut dec)?;
        finishing += busy.elapsed();
        thread::sleep(Duration::from_millis(1));
    }
    let wall = started.elapsed().as_secs_f64();
    let cpu1 = cpu_seconds();
    let sum = summary(&s, wall, (cpu1.0 - cpu0.0, cpu1.1 - cpu0.1), &dec);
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
    Ok(())
}

fn tmp(p: &Path) -> std::path::PathBuf {
    let mut s = p.as_os_str().to_owned();
    s.push(".tmp");
    s.into()
}

#[cfg(test)]
mod tests {
    use super::split_aus;

    #[test]
    fn access_units_split_on_aud_parameter_sets_and_first_slices() {
        // AUD, SPS, PPS, IDR slice (first_mb 0) | slice (first_mb 0) | SEI, slice
        let data = [
            0, 0, 0, 1, 9, 0xf0, 0, 0, 1, 7, 1, 0, 0, 1, 8, 1, 0, 0, 1, 5, 0x88, 0, 0, 1, 1, 0x9a,
            0, 0, 1, 6, 5, 0, 0, 1, 1, 0x9a, 1,
        ];
        let aus = split_aus(&data);
        assert_eq!(aus, vec![0..21, 21..26, 26..data.len()]);
    }
}

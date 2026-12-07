//! Several cameras in one process (`--cam`, repeatable), the shape the
//! product has: one NPU runtime, one region pool and one full-frame pool,
//! and every camera's passes queued to them. Opening librknnrt in several
//! processes at once fails on the RK3566 and at times on the RK3576, so a
//! camera count is tested here rather than with one process per camera.
//!
//! Each camera is a thread of its own with its own MPP decoder, motion
//! detector, region selection, tracker and output file, run exactly as the
//! one-input run (`run::camera`). It submits on its own pool lane, so the
//! pools serve cameras round-robin (see `card`). In real time camera i's
//! samples fall on the run's grid offset i/N of the sample interval
//! (`--phase spread`), or all on the same instants (`--phase same`); camera
//! i starts `i * --startup-stagger` s after the pools are open, and
//! `--duration` ends every camera at the same instant. A camera that fails
//! stops the others; the summary still says what each did.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context as _, Result};
use serde_json::{json, Value};

use crate::card::Pool;
use crate::geometry::{percentile, round_to};
use crate::run::{self, cpu_seconds, peak_rss_mib, Cam, CamRun, Grid};
use crate::Opts;

/// Camera `i` of `n`'s grid: the run's `epoch`, offset `i/n` of the
/// interval when `spread`.
pub fn grid(epoch: Instant, interval: Duration, i: usize, n: usize, spread: bool) -> Grid {
    let offset = if spread && n > 0 {
        interval.mul_f64(i as f64 / n as f64)
    } else {
        Duration::ZERO
    };
    Grid {
        epoch,
        offset,
        interval,
    }
}

/// Sleeps until `at`, in steps, unless `stop` is set or `deadline` passes.
fn wait_until(at: Instant, stop: &AtomicBool, deadline: Option<Instant>) {
    loop {
        let now = Instant::now();
        if now >= at || stop.load(Relaxed) || deadline.is_some_and(|d| now >= d) {
            return;
        }
        thread::sleep((at - now).min(Duration::from_millis(100)));
    }
}

/// Every distinct clip, read once.
fn clips(o: &Opts) -> Result<BTreeMap<PathBuf, Arc<Vec<u8>>>> {
    let mut all = BTreeMap::new();
    for p in o.cams.iter().map(|c| &c.clip) {
        if !all.contains_key(p) {
            let data = std::fs::read(p).with_context(|| format!("reading {}", p.display()))?;
            all.insert(p.clone(), Arc::new(data));
        }
    }
    Ok(all)
}

fn stats(v: &[f64]) -> Value {
    if v.is_empty() {
        return json!({"mean": null, "p50": null, "p95": null, "max": null});
    }
    json!({
        "mean": round_to(v.iter().sum::<f64>() / v.len() as f64, 2),
        "p50": round_to(percentile(v, 50.0), 2),
        "p95": round_to(percentile(v, 95.0), 2),
        "max": round_to(v.iter().copied().fold(f64::MIN, f64::max), 2),
    })
}

/// One pool's load over the run: passes per second, and the share of
/// `wall x contexts` its passes' runs (`busy_share`) and whole passes, blit
/// and decode included (`occupied_share`), took.
fn pool_load(p: &Pool, wall: f64) -> Value {
    let (run_ms, whole_ms) = p.busy_ms();
    let cap = wall * 1e3 * p.len().max(1) as f64;
    json!({
        "contexts": p.len(), "passes": p.passes(),
        "passes_per_s": round_to(p.passes() as f64 / wall, 2),
        "busy_share": round_to(run_ms / cap, 4),
        "occupied_share": round_to(whole_ms / cap, 4),
    })
}

pub fn run(o: &Opts) -> Result<()> {
    let dir = o
        .out
        .clone()
        .ok_or_else(|| anyhow!("--cam needs --out DIR"))?;
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    let data = clips(o)?;
    let (hw, region, full) = run::pools(o)?;
    let n = o.cams.len();
    let interval = Duration::from_secs_f64(1.0 / o.fps);
    let started = Instant::now();
    let deadline = o.duration.map(|d| started + Duration::from_secs_f64(d));
    let cpu0 = cpu_seconds();
    let stop = AtomicBool::new(false);
    // The camera that failed first, when, and why: the others then stop.
    let first: Mutex<Option<(usize, f64, String)>> = Mutex::new(None);
    eprintln!(
        "multi: {n} cameras, phase {}, stagger {} s, region contexts {}, full contexts {}",
        if o.phase_spread { "spread" } else { "same" },
        o.stagger,
        region.len(),
        full.as_ref().map_or(0, Pool::len)
    );
    let results: Vec<Result<CamRun>> = thread::scope(|sc| {
        let handles: Vec<_> = o
            .cams
            .iter()
            .enumerate()
            .map(|(i, spec)| {
                let mut co = o.clone();
                co.input = spec.clip.clone();
                co.skip_secs = spec.skip;
                co.src_fps = spec.src_fps.unwrap_or(o.src_fps);
                let clip = &spec.clip;
                co.out = Some(dir.join(format!("cam{i}.jsonl")));
                let bytes = Arc::clone(&data[clip]);
                let (hw, region, full, stop, first) = (&hw, &region, full.as_ref(), &stop, &first);
                sc.spawn(move || {
                    let begin = started + Duration::from_secs_f64(o.stagger * i as f64);
                    wait_until(begin, stop, deadline);
                    let g = co
                        .realtime
                        .then(|| grid(started, interval, i, n, o.phase_spread));
                    let cam = Cam { index: i, stop };
                    let r = run::camera(&co, hw, region, full, deadline, g, cam, &bytes);
                    if let Err(e) = &r {
                        let at = started.elapsed().as_secs_f64();
                        eprintln!("cam {i}: failed at {at:.1} s: {e:#}");
                        let mut f = first.lock().unwrap_or_else(|e| e.into_inner());
                        if f.is_none() {
                            *f = Some((i, at, format!("{e:#}")));
                            stop.store(true, Relaxed);
                        }
                    }
                    r
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err(anyhow!("the camera's thread panicked")))
            })
            .collect()
    });
    let wall = started.elapsed().as_secs_f64();
    let cpu1 = cpu_seconds();
    let cpu = (cpu1.0 - cpu0.0) + (cpu1.1 - cpu0.1);

    let mut cams = Vec::new();
    let mut lines = Vec::new();
    let mut failed = Vec::new();
    let mut latency = Vec::new();
    let (mut due, mut processed, mut skipped) = (0u64, 0u64, 0u64);
    for (i, r) in results.into_iter().enumerate() {
        let (clip, skip) = (&o.cams[i].clip, o.cams[i].skip);
        let clip_name = clip.file_name().map_or_else(
            || clip.display().to_string(),
            |f| f.to_string_lossy().into_owned(),
        );
        let start_s = o.stagger * i as f64;
        let offset_ms = grid(started, interval, i, n, o.phase_spread)
            .offset
            .as_secs_f64()
            * 1e3;
        match r {
            Ok(c) => {
                let mut sum = c.summary;
                sum["camera"] = i.into();
                sum["start_s"] = round_to(start_s, 3).into();
                sum["phase_offset_ms"] = round_to(offset_ms, 3).into();
                let num = |v: &Value| v.as_u64().unwrap_or(0);
                processed += num(&sum["frames_processed"]);
                due += num(&sum["realtime"]["frames_due"]);
                skipped += num(&sum["realtime"]["frames_skipped"]);
                latency.extend(c.latency);
                let line = run::result_line(&sum).replacen(
                    "result ",
                    &format!("result cam={i} clip={clip_name} skip_s={skip} "),
                    1,
                );
                lines.push(line);
                cams.push(sum);
            }
            Err(e) => {
                lines.push(format!(
                    "result cam={i} clip={clip_name} skip_s={skip} end=failed"
                ));
                failed.push(format!("cam {i}: {e:#}"));
                cams.push(json!({"camera": i, "source": clip_name, "skip_secs": skip,
                                 "error": format!("{e:#}")}));
            }
        }
    }
    let region_load = pool_load(&region, wall);
    let full_load = full.as_ref().map(|p| pool_load(p, wall));
    let passes = region.passes() + full.as_ref().map_or(0, Pool::passes);
    let first = first.into_inner().unwrap_or_else(|e| e.into_inner());
    let first_failure = first.as_ref().map(|(i, at, e)| {
        json!({"camera": i, "at_s": round_to(*at, 2), "error": e,
               "others": "stopped at their next sample (end=stopped), or failed on their own after it"})
    });
    let total = json!({
        "first_failure": first_failure,
        "cameras": n, "cameras_ok": n - failed.len(), "wall_s": round_to(wall, 2),
        "mode": o.mode_name, "backend": o.backend_name(), "fps": o.fps,
        "pace": if o.realtime { "realtime" } else { "max" },
        "phase": if o.phase_spread { "spread" } else { "same" },
        "startup_stagger_s": o.stagger, "duration_s": o.duration,
        "frames_due": o.realtime.then_some(due), "frames_processed": processed,
        "frames_skipped": o.realtime.then_some(skipped),
        "latency_ms": stats(&latency),
        "passes_per_s": round_to(passes as f64 / wall, 2),
        "pools": {"region": region_load, "full": full_load},
        "cpu_s_process": round_to(cpu, 2), "cpu_cores_busy": round_to(cpu / wall, 3),
        "peak_rss_mib": round_to(peak_rss_mib(), 1),
        "backends": {"region": region.report(), "full": full.as_ref().map(Pool::report)},
    });
    let sum = json!({"total": total, "cameras": cams});
    let text = serde_json::to_string_pretty(&sum)?;
    std::fs::write(dir.join("summary.json"), &text)?;
    println!("{text}");
    for l in &lines {
        eprintln!("{l}");
    }
    if let Some((i, at, e)) = &first {
        eprintln!("first failure: cam {i} at {at:.1} s: {e}");
    }
    eprintln!("{}", total_line(&total));
    if !failed.is_empty() {
        bail!(
            "{} of {n} cameras failed:\n  {}",
            failed.len(),
            failed.join("\n  ")
        );
    }
    Ok(())
}

/// The totals flat, as `result` lines are: figures, then integers for a
/// shell (`*100` hundredths, whole ms, whole MiB); -1 where one does not
/// apply.
fn total_line(t: &Value) -> String {
    let f = |v: &Value| v.as_f64().unwrap_or(-1.0);
    let int = |v: f64| if v < 0.0 { -1 } else { v.round() as i64 };
    let lat = &t["latency_ms"];
    let (rp, fp) = (&t["pools"]["region"], &t["pools"]["full"]);
    let mut line = format!(
        "total cameras={} ok={} mode={} phase={}",
        t["cameras"],
        t["cameras_ok"],
        t["mode"].as_str().unwrap_or("-"),
        t["phase"].as_str().unwrap_or("-")
    );
    for (k, v) in [
        ("frames_due", f(&t["frames_due"])),
        ("frames_processed", f(&t["frames_processed"])),
        ("frames_skipped", f(&t["frames_skipped"])),
        ("passes_per_s", f(&t["passes_per_s"])),
        ("region_passes_per_s", f(&rp["passes_per_s"])),
        ("full_passes_per_s", f(&fp["passes_per_s"])),
        ("latency_p50_ms", f(&lat["p50"])),
        ("latency_p95_ms", f(&lat["p95"])),
        ("latency_max_ms", f(&lat["max"])),
        ("region_busy", f(&rp["busy_share"])),
        ("full_busy", f(&fp["busy_share"])),
        ("cores_busy", f(&t["cpu_cores_busy"])),
        ("peak_rss_mib", f(&t["peak_rss_mib"])),
        ("wall_s", f(&t["wall_s"])),
    ] {
        line.push_str(&format!(" {k}={v}"));
    }
    for (k, v) in [
        ("pps100", f(&t["passes_per_s"]) * 100.0),
        ("cores100", f(&t["cpu_cores_busy"]) * 100.0),
        ("skipped_n", f(&t["frames_skipped"])),
        ("due_n", f(&t["frames_due"])),
        ("lat_p50_ms", f(&lat["p50"])),
        ("lat_p95_ms", f(&lat["p95"])),
        ("lat_max_ms", f(&lat["max"])),
        ("region_busy100", f(&rp["busy_share"]) * 100.0),
        ("full_busy100", f(&fp["busy_share"]) * 100.0),
        ("rss_mib", f(&t["peak_rss_mib"])),
    ] {
        line.push_str(&format!(" {k}={}", int(v)));
    }
    let first = &t["first_failure"]["camera"];
    line.push_str(&format!(
        " first_failed_cam={}",
        first.as_i64().unwrap_or(-1)
    ));
    line
}

#[cfg(test)]
mod tests;

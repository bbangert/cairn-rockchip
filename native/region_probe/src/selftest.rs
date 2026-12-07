//! `--selftest`: each hardware step on its own, one `PASS`/`FAIL` line each
//! with its timing, every library error verbatim. A failed step skips only
//! the steps that need what it would have made.

use std::path::Path;
use std::sync::mpsc::channel;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context as _, Result};
use serde_json::{json, Value};

use crate::annexb::split as split_aus;
use crate::board::dma::DmaHeap;
use crate::board::mpp::{Frame, MppDecoder, Put};
use crate::card::{collect, letterbox_crop, region_crop, Crop, Hw, Job, Pool, Runtime};
use crate::geometry::{round_to, Row};
use crate::rga::{Picture, Rect, Rga, RGB888};
use crate::rknn2::Npu;
use crate::rknn3::{Card, InputMode};
use crate::run::{picture, MotionBlit};
use crate::Opts;

fn step<T>(failed: &mut usize, name: &str, f: impl FnOnce() -> Result<(T, String)>) -> Option<T> {
    println!("---- {name}");
    let t = Instant::now();
    match f() {
        Ok((v, detail)) => {
            println!(
                "PASS {name} ({:.1} ms): {detail}",
                t.elapsed().as_secs_f64() * 1e3
            );
            Some(v)
        }
        Err(e) => {
            println!("FAIL {name}: {e:#}");
            *failed += 1;
            None
        }
    }
}

fn per_ms(t: Instant, n: usize) -> f64 {
    round_to(t.elapsed().as_secs_f64() * 1e3 / n.max(1) as f64, 3)
}

fn rows_text(rows: &[Row]) -> String {
    let top: Vec<_> = rows
        .iter()
        .take(5)
        .map(|r| {
            let mut v: Vec<Value> = r
                .iter()
                .map(|&x| round_to(f64::from(x), 2).into())
                .collect();
            v.push(crate::coco::name(r[1] as i32).into());
            v
        })
        .collect();
    format!(
        "{} rows (score, class, x1, y1, x2, y2, label), top {}",
        rows.len(),
        json!(top)
    )
}

fn full(side: u32) -> Rect {
    Rect {
        x: 0,
        y: 0,
        width: side as i32,
        height: side as i32,
    }
}

/// The first `n` pictures of the file, flat out; the last is kept.
fn decode(file: &Path, n: usize) -> Result<(Frame, String)> {
    let data = std::fs::read(file).with_context(|| format!("reading {}", file.display()))?;
    let aus = split_aus(&data);
    let mut dec = MppDecoder::open()?;
    let (t, mut got, mut last) = (Instant::now(), 0, None);
    for (i, au) in aus.iter().enumerate() {
        let since = Instant::now();
        while dec.put(&data[au.clone()], i as i64)? == Put::Full {
            ensure!(
                since.elapsed() < Duration::from_secs(5),
                "MPP stayed full at AU {i}"
            );
            thread::sleep(Duration::from_millis(1));
            while let Some(f) = dec.next_frame()? {
                (got, last) = (got + 1, Some(f));
            }
        }
        while let Some(f) = dec.next_frame()? {
            (got, last) = (got + 1, Some(f));
        }
        if got >= n {
            break;
        }
    }
    let Some(frame) = last else {
        bail!("no picture from {} AUs ({:?})", aus.len(), dec.stats());
    };
    let (g, secs) = (frame.geometry(), t.elapsed().as_secs_f64());
    let detail = format!(
        "{got} pictures in {:.0} ms ({:.0} fps); {g:?}; nv12 {}; full range {}; {:?}",
        secs * 1e3,
        got as f64 / secs,
        frame.is_nv12(),
        frame.is_full_range(),
        dec.stats()
    );
    Ok((frame, detail))
}

/// Ten blits into a heap buffer of `side`, read back: each channel's mean.
fn blit_rgb(rga: &Rga, heap: &DmaHeap, p: &Picture, crop: Crop, side: u32) -> Result<String> {
    let buf = heap.alloc(side as usize * side as usize * 3)?;
    let target = rga.import(buf.fd(), [side, side, side, side], RGB888)?;
    rga.fill(&target, full(side), crop.pad)?;
    let mut scratch = None;
    let t = Instant::now();
    for _ in 0..10 {
        rga.scale(heap, &mut scratch, p, crop.src, &target, crop.dst)?;
    }
    let per = per_ms(t, 10);
    let (mean, varied) = buf.read(|b| {
        let mut sum = [0u64; 3];
        for px in b.as_chunks::<3>().0 {
            for (s, &v) in sum.iter_mut().zip(px) {
                *s += u64::from(v);
            }
        }
        let n = (b.len() / 3) as f64;
        (
            sum.map(|s| round_to(s as f64 / n, 1)),
            b.iter().any(|&v| v != b[0]),
        )
    })?;
    ensure!(varied, "the {side}x{side} output is one value: {mean:?}");
    Ok(format!(
        "{:?} -> {:?}: {per} ms/blit, mean RGB {mean:?}",
        crop.src, crop.dst
    ))
}

/// One context on core 0 with `mode`'s input, the crop blitted in, six runs
/// that must agree. Returns the rows and the ms per run after the first.
fn one_context(
    hw: &Hw,
    heap: &DmaHeap,
    model: &Path,
    p: &Picture,
    mode: InputMode,
) -> Result<((Vec<Row>, f64), String)> {
    let echo = |at: &str| println!("  ctx 0 (0x01): {at}");
    let Runtime::Rknn3(lib) = &hw.runtime else {
        bail!("not the card's runtime");
    };
    let mut card = Card::open(*lib, model, 0x01, hw.kind, hw.min_score, &echo)?;
    let (w, h) = (f64::from(p.width), f64::from(p.height));
    let crop = region_crop(centre(p, card.side), w, h, card.side).0;
    let info = card.info();
    let (bound, _) = card.bind(&hw.rga, heap, mode, &echo)?;
    let target = card.target.as_ref().context("no input target")?;
    hw.rga.fill(target, full(card.side), 0)?;
    hw.rga
        .scale(heap, &mut None, p, crop.src, target, crop.dst)?;
    let first = Instant::now();
    let rows = card.run()?;
    let first_ms = per_ms(first, 1);
    let t = Instant::now();
    for _ in 0..5 {
        ensure!(
            card.run()? == rows,
            "the same input gave other rows on a later run"
        );
    }
    let per = per_ms(t, 5);
    let detail = format!(
        "{} bound; first run {first_ms} ms, then {per} ms/run; {}; {info}",
        bound.name(),
        rows_text(&rows)
    );
    Ok(((rows, per), detail))
}

/// [`one_context`] on the RK3576's NPU: one context, `mode`'s input, the
/// crop blitted in, six runs that must agree, the run and the decode timed
/// apart.
fn one_npu(
    hw: &Hw,
    heap: &DmaHeap,
    model: &Path,
    p: &Picture,
    mode: InputMode,
) -> Result<((Vec<Row>, f64), String)> {
    let Runtime::Rknn2(lib) = &hw.runtime else {
        bail!("not librknnrt");
    };
    let echo = |_: usize, at: &str| println!("  ctx 0: {at}");
    let mut npus = Npu::open_all(lib, model, 1, hw.min_score, &echo)?;
    let mut npu = npus.pop().context("no context")?;
    let (w, h) = (f64::from(p.width), f64::from(p.height));
    let crop = region_crop(centre(p, npu.side), w, h, npu.side).0;
    let info = npu.info();
    let (bound, _) = npu.bind(&hw.rga, heap, mode, &|at| echo(0, at))?;
    let target = npu.target.as_ref().context("no input target")?;
    hw.rga.fill(target, full(npu.side), 0)?;
    hw.rga
        .scale(heap, &mut None, p, crop.src, target, crop.dst)?;
    let first = Instant::now();
    let rows = npu.run()?.rows;
    let first_ms = per_ms(first, 1);
    let (mut run_ms, mut decode_ms) = (0.0, 0.0);
    let t = Instant::now();
    for _ in 0..5 {
        let ran = npu.run()?;
        ensure!(
            ran.rows == rows,
            "the same input gave other rows on a later run"
        );
        (run_ms, decode_ms) = (run_ms + ran.run_ms / 5.0, decode_ms + ran.decode_ms / 5.0);
    }
    let per = per_ms(t, 5);
    let detail = format!(
        "{} bound; first run {first_ms} ms, then {per} ms/run ({} ms NPU, {} ms decode); {}; {info}",
        bound.name(),
        round_to(run_ms, 3),
        round_to(decode_ms, 3),
        rows_text(&rows)
    );
    Ok(((rows, per), detail))
}

/// A square of twice the model's side at the picture's centre.
fn centre(p: &Picture, side: u32) -> [f64; 4] {
    let s = f64::from(2 * side).min(f64::from(p.height));
    let (x, y) = (
        ((f64::from(p.width) - s) / 2.0).floor(),
        ((f64::from(p.height) - s) / 2.0).floor(),
    );
    [x, y, x + s, y + s]
}

/// `n` jobs on each pool at once, all answered: the rows of each pool's
/// jobs and the wall time.
fn parallel(p: &Picture, work: &[(&Pool, Crop, usize)]) -> Result<(Vec<Vec<Vec<Row>>>, f64)> {
    let (reply, done) = channel();
    let t = Instant::now();
    let mut index = 0;
    for &(pool, crop, n) in work {
        for _ in 0..n {
            pool.submit(Job {
                index,
                picture: *p,
                crop,
                reply: reply.clone(),
                keep: None,
            })?;
            index += 1;
        }
    }
    drop(reply);
    let pools: Vec<&Pool> = work.iter().map(|w| w.0).collect();
    let mut rows = vec![Vec::new(); index];
    let mut errors = Vec::new();
    for d in collect(&done, index, &pools)? {
        match d.rows {
            Ok(r) => rows[d.index] = r,
            Err(e) => errors.push(format!("{e:#}")),
        }
    }
    ensure!(errors.is_empty(), "{}", errors.join("; "));
    let secs = t.elapsed().as_secs_f64();
    let mut split = Vec::new();
    for &(_, _, n) in work {
        split.push(rows.drain(..n).collect());
    }
    Ok((split, secs))
}

pub fn selftest(o: &Opts) -> Result<bool> {
    let mut failed = 0;
    let hw = step(&mut failed, "libraries", || {
        let hw = crate::hw(o)?;
        let npu = match hw.runtime {
            Runtime::Rknn3(_) => "librknn3_api",
            Runtime::Rknn2(_) => "librknnrt",
        };
        let detail = format!("{} ({npu}) and librga loaded", hw.runtime.name());
        Ok((hw, detail))
    });
    let heap = step(&mut failed, "dma-heap", || {
        Ok((DmaHeap::open(&o.heap)?, o.heap.display().to_string()))
    });
    let frame = step(&mut failed, "mpp decode", || {
        decode(&o.input, o.selftest_frames)
    });
    let p = frame.as_ref().and_then(|f| {
        step(&mut failed, "mpp picture", || {
            picture(f).map(|p| (p, format!("{p:?}")))
        })
    });
    let (Some(hw), Some(heap), Some(p)) = (hw, heap, p) else {
        println!("SKIP the RGA and card steps: they need the libraries, the heap and a picture");
        return Ok(false);
    };
    let rga = hw.rga;
    let (w, h) = (f64::from(p.width), f64::from(p.height));
    step(&mut failed, "rga motion blit", || {
        let shape = (p.height as usize, p.width as usize);
        let mut blit = MotionBlit::new(&rga, &heap, shape)?;
        let t = Instant::now();
        let (mut luma, mut steps) = (Vec::new(), Vec::new());
        for _ in 0..10 {
            (luma, steps) = blit.luma(&rga, &heap, &p)?;
        }
        let per = per_ms(t, 10);
        let steps: Vec<f64> = steps.iter().map(|&v| round_to(v, 3)).collect();
        let (lo, hi) = (luma.iter().min(), luma.iter().max());
        ensure!(lo != hi, "the luma is one value: {lo:?}");
        let mean = luma.iter().map(|&v| f64::from(v)).sum::<f64>() / luma.len() as f64;
        let size = crate::motion::size_for(shape);
        Ok((
            (),
            format!("{size:?} luma: {per} ms per luma, last one's blits {steps:?} ms (two when the frame is over 16x the motion size), min {lo:?} mean {mean:.1} max {hi:?}"),
        ))
    });
    let crop = region_crop(centre(&p, 320), w, h, 320).0;
    step(&mut failed, "rga crop blit 320", || {
        Ok(((), blit_rgb(&rga, &heap, &p, crop, 320)?))
    });
    let lb = letterbox_crop(w, h, 640).0;
    step(&mut failed, "rga letterbox blit 640", || {
        Ok(((), blit_rgb(&rga, &heap, &p, lb, 640)?))
    });
    let rknn2 = matches!(hw.runtime, Runtime::Rknn2(_));
    // Copy first: the other bindings' rows are checked against its.
    let (mut reference, mut one_ms) = (None::<Vec<Row>>, None);
    for mode in [InputMode::Copy, InputMode::FromFd, InputMode::MemFd] {
        let name = if rknn2 {
            format!("npu context, input {}", mode.name())
        } else {
            format!("card context 0x01, input {}", mode.name())
        };
        let got = step(&mut failed, &name, || {
            let ((rows, per), detail) = if rknn2 {
                one_npu(&hw, &heap, &o.model, &p, mode)?
            } else {
                one_context(&hw, &heap, &o.model, &p, mode)?
            };
            let same = reference.as_ref().map(|r| *r == rows);
            Ok((
                (rows, per),
                format!("rows identical to copy's: {same:?}; {detail}"),
            ))
        });
        if let Some((rows, per)) = got {
            reference.get_or_insert(rows);
            one_ms.get_or_insert(per);
        }
    }
    // The contexts in parallel. The card: one cause at a time against the
    // arrangement closest to the prototype's (contexts made one by one, one
    // RGA call at a time, the input copied). The NPU: its duplicated
    // contexts under each input binding, with the flags' RGA lock.
    let n = o.selftest_passes;
    let k = o.masks.len();
    let matrix: Vec<(bool, bool, InputMode)> = if rknn2 {
        [InputMode::Copy, InputMode::MemFd, InputMode::FromFd]
            .into_iter()
            .map(|m| (true, o.rga_lock, m))
            .collect()
    } else {
        vec![
            (true, true, InputMode::Copy),
            (true, true, InputMode::MemFd),
            (true, false, InputMode::Copy),
            (false, true, InputMode::Copy),
        ]
    };
    for (serial, rga_lock, input) in matrix {
        let name = if rknn2 {
            format!(
                "npu {k} contexts in parallel [rga-lock {}, input {}]",
                if rga_lock { "on" } else { "off" },
                input.name()
            )
        } else {
            format!(
                "card {k} contexts in parallel [ctx-init {}, rga-lock {}, input {}]",
                if serial { "serial" } else { "parallel" },
                if rga_lock { "on" } else { "off" },
                input.name()
            )
        };
        crate::rga::set_lock(rga_lock);
        let cfg = Hw {
            serial_init: serial,
            input,
            ..hw.clone()
        };
        step(&mut failed, &name, || {
            let pool = Pool::open("region", &cfg, &o.model, &o.masks, true)?;
            let jobs = n * k;
            let crop = region_crop(centre(&p, pool.side), w, h, pool.side).0;
            let (rows, secs) = parallel(&p, &[(&pool, crop, jobs)])?;
            let rate = jobs as f64 / secs;
            let same = rows[0].iter().all(|r| *r == rows[0][0]);
            let as_one = reference.as_ref().map(|r| *r == rows[0][0]);
            let x = one_ms.map(|m| round_to(rate * m / 1e3, 2));
            let detail = format!(
                "{jobs} passes in {:.0} ms = {rate:.1} passes/s (x{x:?} of one context); identical rows: {same}; same as one context's: {as_one:?}; {}; {}",
                secs * 1e3,
                rows_text(&rows[0][0]),
                pool.report()
            );
            // The NPU's duplicates must agree (the bare-runtime sweep saw
            // hashes differ between contexts and did not find out why).
            ensure!(
                same || !rknn2,
                "the contexts disagree on one input: {detail}"
            );
            Ok(((), detail))
        });
    }
    crate::rga::set_lock(o.rga_lock);
    if let Some(model) = &o.full_model {
        let name = if rknn2 {
            format!(
                "full model on {} contexts beside {k} region contexts (the flags' settings)",
                o.full_masks.len()
            )
        } else {
            format!(
                "full model on {:#04x?} beside {k} region contexts (the flags' settings)",
                o.full_masks
            )
        };
        step(&mut failed, &name, || {
            let region = Pool::open("region", &hw, &o.model, &o.masks, true)?;
            let full = Pool::open(
                "full",
                &Hw {
                    kind: None,
                    ..hw.clone()
                },
                model,
                &o.full_masks,
                true,
            )?;
            let crop = region_crop(centre(&p, region.side), w, h, region.side).0;
            let lb = letterbox_crop(w, h, full.side).0;
            let jobs = n * o.full_masks.len();
            let (rows, secs) = parallel(&p, &[(&full, lb, jobs), (&region, crop, n * k)])?;
            let detail = format!(
                "{jobs} full and {} region passes in {:.0} ms; full {}; {}",
                rows[1].len(),
                secs * 1e3,
                rows_text(&rows[0][0]),
                full.report()
            );
            Ok(((), detail))
        });
    }
    println!("{failed} step(s) failed");
    Ok(failed == 0)
}

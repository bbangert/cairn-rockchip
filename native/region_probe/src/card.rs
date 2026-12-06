//! A pool of card contexts, one thread each with its own context on its
//! own core mask, as the prototype's `CardBackend`: jobs come from one shared
//! queue, so whichever context is free takes the next. A job is one RGA blit
//! from the decoded picture into the context's input memory, then the pass.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};

use crate::board::dma::DmaHeap;
use crate::geometry::{letterbox_inner, letterbox_scale, round_to, Bx, Row};
use crate::pipeline::Mapping;
use crate::rga::{Picture, Rect, Rga};
use crate::rknn3::{Card, InputMode, Library};

/// What one pass reads: `src` of the picture into `dst` of the input, the
/// rest of the input `pad` (a `dst` short of the whole input).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Crop {
    pub src: Rect,
    pub dst: Rect,
    pub pad: u8,
}

fn rect(x: f64, y: f64, w: f64, h: f64) -> Rect {
    Rect {
        x: x as i32,
        y: y as i32,
        width: w as i32,
        height: h as i32,
    }
}

/// Nearest even, at least 2: RGA2 takes 4:2:0 rectangles on even pixels.
fn even(v: f64) -> f64 {
    ((v / 2.0).round() * 2.0).max(2.0)
}

/// A square region of a `w` x `h` picture into a `side` input, as the
/// prototype's `crop_region`: what lies past the frame is black. The source
/// starts on an even pixel, one left or up of an odd region corner, and the
/// mapping says so.
pub fn region_crop(r: Bx, w: f64, h: f64, side: u32) -> (Crop, Mapping) {
    let s = r[2] - r[0];
    let side = f64::from(side);
    let (x0, y0) = (r[0] - r[0].rem_euclid(2.0), r[1] - r[1].rem_euclid(2.0));
    let (vw, vh) = ((x0 + s).min(w) - x0, (y0 + s).min(h) - y0);
    let scale = side / s;
    let dst = if vw == s && vh == s {
        rect(0.0, 0.0, side, side)
    } else {
        rect(
            0.0,
            0.0,
            even(vw * scale).min(side),
            even(vh * scale).min(side),
        )
    };
    let crop = Crop {
        src: rect(x0, y0, vw, vh),
        dst,
        pad: 0,
    };
    (crop, Mapping { scale, x0, y0 })
}

/// The whole picture letterboxed at the top left, padded 114.
pub fn letterbox_crop(w: f64, h: f64, side: u32) -> (Crop, Mapping) {
    let s = f64::from(side);
    let (nw, nh) = letterbox_inner(w, h, s);
    let crop = Crop {
        src: rect(0.0, 0.0, w, h),
        dst: rect(0.0, 0.0, even(nw).min(s), even(nh).min(s)),
        pad: 114,
    };
    (
        crop,
        Mapping {
            scale: letterbox_scale(w, h, s),
            x0: 0.0,
            y0: 0.0,
        },
    )
}

/// What every context needs: the libraries, the dma-heap its input buffers
/// come from, and how its input reaches the card.
#[derive(Clone)]
pub struct Hw {
    pub lib: Library,
    pub rga: Rga,
    pub heap: PathBuf,
    pub input: InputMode,
}

pub struct Job {
    pub index: usize,
    pub picture: Picture,
    pub crop: Crop,
    pub reply: Sender<Done>,
}

pub struct Done {
    pub index: usize,
    pub rows: Result<Vec<Row>>,
    pub blit_ms: f64,
    pub run_ms: f64,
}

#[derive(Debug, Default, Clone)]
struct Stats {
    mask: u32,
    mode: String,
    passes: u64,
    blit_ms: f64,
    run_ms: f64,
}

pub struct Pool {
    pub name: String,
    pub side: u32,
    tx: Option<Sender<Job>>,
    workers: Vec<JoinHandle<()>>,
    stats: Arc<Mutex<Vec<Stats>>>,
}

fn work(
    mut card: Card,
    rga: Rga,
    jobs: &Mutex<Receiver<Job>>,
    stats: &Mutex<Vec<Stats>>,
    slot: usize,
) {
    let full = rect(0.0, 0.0, f64::from(card.side), f64::from(card.side));
    // The pad around the last partial blit, still in the input.
    let mut padded: Option<Crop> = None;
    loop {
        let job = match jobs.lock() {
            Ok(rx) => rx.recv(),
            Err(_) => return,
        };
        let Ok(job) = job else { return };
        let started = Instant::now();
        let c = job.crop;
        let blit = (|| {
            let target = card
                .target
                .as_ref()
                .ok_or_else(|| anyhow!("no input bound"))?;
            if c.dst != full && padded.is_none_or(|p| p.dst != c.dst || p.pad != c.pad) {
                rga.fill(target, full, c.pad)?;
            }
            rga.blit(&job.picture, c.src, target, c.dst)
        })();
        padded = (c.dst != full).then_some(c);
        let blit_ms = started.elapsed().as_secs_f64() * 1e3;
        let ran = Instant::now();
        let rows = blit.and_then(|()| card.run());
        let run_ms = ran.elapsed().as_secs_f64() * 1e3;
        if let Ok(mut s) = stats.lock() {
            s[slot].passes += 1;
            s[slot].blit_ms += blit_ms;
            s[slot].run_ms += run_ms;
        }
        let rows = rows.map_err(|e| anyhow!("mask {:#04x}: {e:#}", card.mask));
        let _ = job.reply.send(Done {
            index: job.index,
            rows,
            blit_ms,
            run_ms,
        });
    }
}

impl Pool {
    /// One context per mask, each opened, bound and run on its own thread.
    /// Fails with every context's error if any fails.
    pub fn open(name: &str, hw: &Hw, model: &Path, masks: &[u32]) -> Result<Self> {
        let (tx, rx) = channel::<Job>();
        let rx = Arc::new(Mutex::new(rx));
        let stats = Arc::new(Mutex::new(vec![Stats::default(); masks.len()]));
        let (ready_tx, ready_rx) = channel::<Result<u32>>();
        let workers = masks
            .iter()
            .enumerate()
            .map(|(slot, &mask)| {
                let (rx, stats, ready) = (Arc::clone(&rx), Arc::clone(&stats), ready_tx.clone());
                let (model, name, hw) = (model.to_path_buf(), name.to_owned(), hw.clone());
                std::thread::spawn(move || {
                    let opened = (|| -> Result<Card> {
                        let heap = DmaHeap::open(&hw.heap)?;
                        let mut card = Card::open(hw.lib, &model, mask)?;
                        let (bound, failed) = card.bind(&hw.rga, &heap, hw.input)?;
                        for f in failed {
                            eprintln!("{name} context {mask:#04x}: input binding {f}");
                        }
                        if let Ok(mut s) = stats.lock() {
                            s[slot].mask = mask;
                            s[slot].mode = bound.name().into();
                        }
                        Ok(card)
                    })();
                    match opened {
                        Ok(card) => {
                            let _ = ready.send(Ok(card.side));
                            work(card, hw.rga, &rx, &stats, slot);
                        }
                        Err(e) => {
                            let _ = ready.send(Err(anyhow!("mask {mask:#04x}: {e:#}")));
                        }
                    }
                })
            })
            .collect();
        drop(ready_tx);
        let mut pool = Self {
            name: name.into(),
            side: 0,
            tx: Some(tx),
            workers,
            stats,
        };
        let (mut sides, mut errors) = (Vec::new(), Vec::new());
        for r in ready_rx {
            match r {
                Ok(side) => sides.push(side),
                Err(e) => errors.push(format!("{e:#}")),
            }
        }
        if !errors.is_empty() {
            bail!("{name} contexts failed to open:\n  {}", errors.join("\n  "));
        }
        sides.dedup();
        match sides[..] {
            [side] => pool.side = side,
            _ => bail!("{name} contexts disagree on the input side: {sides:?}"),
        }
        Ok(pool)
    }

    pub fn submit(&self, job: Job) -> Result<()> {
        let tx = self
            .tx
            .as_ref()
            .ok_or_else(|| anyhow!("{} is closed", self.name))?;
        tx.send(job)
            .map_err(|_| anyhow!("{}: every context has stopped", self.name))
    }

    pub fn report(&self) -> Value {
        let s = self.stats.lock().map(|s| s.clone()).unwrap_or_default();
        let per = |total: f64, n: u64| round_to(total / n.max(1) as f64, 2);
        json!({
            "side": self.side,
            "contexts": s.iter().map(|c| format!("{:#04x}", c.mask)).collect::<Vec<_>>(),
            "input_mode": s.iter().map(|c| c.mode.clone()).collect::<Vec<_>>(),
            "passes": s.iter().map(|c| c.passes).collect::<Vec<_>>(),
            "blit_ms_per_pass": s.iter().map(|c| per(c.blit_ms, c.passes)).collect::<Vec<_>>(),
            "run_ms_per_pass": s.iter().map(|c| per(c.run_ms, c.passes)).collect::<Vec<_>>(),
        })
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.tx = None;
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_inside_region_blits_whole_from_an_even_corner() {
        let (c, m) = region_crop([101.0, 51.0, 501.0, 451.0], 1920.0, 1080.0, 320);
        assert_eq!(c.src, rect(100.0, 50.0, 400.0, 400.0));
        assert_eq!(c.dst, rect(0.0, 0.0, 320.0, 320.0));
        assert_eq!(
            m,
            Mapping {
                scale: 0.8,
                x0: 100.0,
                y0: 50.0
            }
        );
    }

    #[test]
    fn a_region_past_the_frame_blits_its_visible_part_and_pads_black() {
        let (c, m) = region_crop([0.0, 0.0, 1212.0, 1212.0], 1920.0, 1080.0, 320);
        assert_eq!(c.src, rect(0.0, 0.0, 1212.0, 1080.0));
        assert_eq!((c.dst, c.pad), (rect(0.0, 0.0, 320.0, 286.0), 0));
        assert_eq!(m.scale, 320.0 / 1212.0);
    }

    #[test]
    fn a_1080p_letterbox_fills_640x360() {
        let (c, m) = letterbox_crop(1920.0, 1080.0, 640);
        assert_eq!(
            (c.src, c.dst, c.pad),
            (
                rect(0.0, 0.0, 1920.0, 1080.0),
                rect(0.0, 0.0, 640.0, 360.0),
                114
            )
        );
        assert_eq!(m.scale, 1.0 / 3.0);
    }
}

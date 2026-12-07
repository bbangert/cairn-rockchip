//! One frame through the prototype's `pipeline.py`, split where the hardware
//! runs: [`Pipeline::motion`] on the motion blit's luma, [`Pipeline::plan`]
//! for the passes, then [`Pipeline::finish`] with the card's rows for the
//! merge and the tracker. The replay and the tests hand `finish` rows of
//! their own instead.
//!
//! Modes: `frigate` is motion → Frigate's regions → region model, a start-up
//! scan on frame 0, stationary objects carried, more than `cap` regions → one
//! full-frame pass instead; `hybrid` adds a full-frame pass every frame and
//! drops regions that add no resolution over it; `fullframe` is that pass
//! alone.

use serde_json::{json, Value};

use crate::geometry::{map_rows, reduce_detections, round_to, Bx, Det, Row, Shape, Source};
use crate::motion::MotionDetector;
use crate::regions::{Kind, RegionSelector};
use crate::startup::{edge_filter, tiles, Startup};
use crate::tracker::{Track, Tracker};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Frigate,
    Hybrid,
    Fullframe,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub mode: Mode,
    pub startup: Startup,
    pub cap: usize,
    pub labels: Vec<i32>,
    pub min_score: f32,
    /// Frigate's `objects.filters.<label>.threshold`: the median score that
    /// makes a tracked object a true positive.
    pub threshold: f64,
    /// The region model's square input side.
    pub region_size: usize,
    /// The full-frame pass's: the full model's, or the region model's.
    pub full_size: usize,
    pub warm_motion: bool,
}

impl Config {
    pub fn new(mode: Mode, startup: Startup, cap: usize) -> Self {
        Self {
            mode,
            startup,
            cap,
            labels: vec![0, 2, 15, 16],
            min_score: 0.5,
            threshold: 0.7,
            region_size: 320,
            full_size: 320,
            warm_motion: true,
        }
    }
}

#[derive(Debug, Default)]
pub struct Plan {
    pub regions: Vec<(Bx, Kind)>,
    pub full: Option<Kind>,
    seeds: Vec<Track>,
    recheck_frame: bool,
    skipped: usize,
    overflow: bool,
    wanted: usize,
    motion: usize,
    calibrating: bool,
}

/// Where a pass's model pixels sit in the frame: frame = model / scale +
/// origin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mapping {
    pub scale: f64,
    pub x0: f64,
    pub y0: f64,
}

impl Mapping {
    /// A region's nominal crop: its square scaled to `size`.
    #[cfg(test)]
    pub fn region(r: Bx, size: usize) -> Self {
        Self {
            scale: size as f64 / (r[2] - r[0]),
            x0: r[0],
            y0: r[1],
        }
    }
}

pub struct Pipeline {
    pub cfg: Config,
    shape: Shape,
    pub motion: MotionDetector,
    selector: RegionSelector,
    pub tracker: Tracker,
    max_useful_side: f64,
    k: i64,
}

impl Pipeline {
    /// `frame` is `(height, width)`.
    pub fn new(frame: (usize, usize), cfg: Config) -> Self {
        let shape = (frame.0 as f64, frame.1 as f64);
        let m = cfg.region_size;
        let mut tracker = Tracker::new(shape, 2, 25, 50);
        tracker.threshold = cfg.threshold;
        Self {
            shape,
            motion: MotionDetector::new(frame, cfg.warm_motion),
            selector: RegionSelector::new(shape, m, 50, 50),
            tracker,
            max_useful_side: m as f64 * shape.0.max(shape.1) / cfg.full_size as f64,
            k: 0,
            cfg,
        }
    }

    pub fn wants_motion(&self) -> bool {
        self.cfg.mode != Mode::Fullframe
    }

    pub fn motion(&mut self, luma: &[u8]) -> (Vec<Bx>, bool) {
        let boxes = self.motion.detect(luma);
        (boxes, self.motion.calibrating)
    }

    pub fn plan(&mut self, motion: &[Bx], calibrating: bool) -> Plan {
        let mut plan = Plan {
            motion: motion.len(),
            calibrating,
            ..Plan::default()
        };
        if self.cfg.mode == Mode::Fullframe {
            plan.full = Some(Kind::Full);
        } else {
            let sel = self.selector.select(&self.tracker, motion, calibrating);
            plan.recheck_frame = sel.recheck_frame;
            plan.seeds = sel.seeds;
            plan.regions = sel.regions;
            if self.cfg.mode == Mode::Hybrid {
                plan.full = Some(Kind::Full);
                let before = plan.regions.len();
                plan.regions
                    .retain(|(r, _)| r[2] - r[0] < self.max_useful_side);
                plan.skipped = before - plan.regions.len();
            }
            plan.wanted = plan.regions.len();
            if plan.regions.len() > self.cfg.cap {
                plan.overflow = true;
                plan.regions.clear();
                plan.full = plan.full.or(Some(Kind::Overflow));
            }
        }
        if self.k == 0 && self.cfg.startup != Startup::None {
            plan.full = plan.full.or(Some(Kind::Startup));
            if self.cfg.startup == Startup::Tiles {
                let m = self.cfg.region_size as f64;
                let (h, w) = self.shape;
                plan.regions
                    .extend(tiles(w, h, m).into_iter().map(|t| (t, Kind::Tile)));
            }
        }
        plan
    }

    fn dets(&self, rows: &[Row], region: Option<Bx>) -> Vec<Det> {
        rows.iter()
            .filter(|r| self.cfg.labels.contains(&(r[5] as i32)) && r[4] >= self.cfg.min_score)
            .map(|r| {
                let bx = [r[0], r[1], r[2], r[3]].map(|v| f64::from(v).trunc());
                Det {
                    label: r[5] as i32,
                    score: f64::from(r[4]),
                    bx,
                    area: (bx[2] - bx[0]) * (bx[3] - bx[1]),
                    region,
                    source: Source::Det,
                }
            })
            .collect()
    }

    /// Merge and track. `full` is the full-frame pass's rows when the plan
    /// had one; `regions` holds each planned region's rows, in plan order.
    /// The record is the prototype's, without its `ms`.
    pub fn finish(
        &mut self,
        plan: Plan,
        full: Option<(Vec<Row>, Mapping)>,
        regions: Vec<(Vec<Row>, Mapping)>,
        t_s: f64,
    ) -> Value {
        let (h, w) = self.shape;
        let mut dets: Vec<Det> = plan
            .seeds
            .iter()
            .map(|t| Det {
                label: t.label,
                score: t.score,
                bx: t.bx.map(f64::trunc),
                area: t.area,
                region: t.region,
                source: Source::Seed,
            })
            .collect();
        if let Some((rows, m)) = &full {
            dets.extend(self.dets(&map_rows(rows, m.scale, m.x0, m.y0, w, h), None));
        }
        for ((r, kind), (rows, m)) in plan.regions.iter().zip(&regions) {
            let mut mapped = map_rows(rows, m.scale, m.x0, m.y0, w, h);
            if *kind == Kind::Tile {
                mapped = edge_filter(mapped, *r, w, h);
            }
            dets.extend(self.dets(&mapped, Some(*r)));
        }
        let merged = reduce_detections(self.shape, &dets);
        if !plan.regions.is_empty() || plan.full.is_some() {
            self.tracker.update(&merged, self.k);
        } else {
            self.tracker.update_frame_times(self.k);
        }
        let mut counts = serde_json::Map::new();
        for kind in Kind::ALL {
            let n = plan.regions.iter().filter(|(_, k)| *k == kind).count()
                + usize::from(plan.full == Some(kind));
            counts.insert(kind.name().into(), n.into());
        }
        let record = json!({
            "frame": self.k, "t": round_to(t_s, 3), "regions": counts,
            "n_region_passes": plan.regions.len(), "n_full_passes": usize::from(plan.full.is_some()),
            "region_boxes": plan.regions.iter().filter(|(_, k)| *k != Kind::Tile)
                .map(|(r, k)| json!([r[0] as i64, r[1] as i64, r[2] as i64, r[3] as i64, k.name()]))
                .collect::<Vec<_>>(),
            "wanted_regions": plan.wanted, "overflow": plan.overflow,
            "skipped_hybrid": plan.skipped, "recheck_frame": plan.recheck_frame,
            "n_motion": plan.motion, "calibrating": plan.calibrating,
            "n_seeded": plan.seeds.len(),
            "detections": merged.iter().map(|d| json!([
                d.bx[0] as i64, d.bx[1] as i64, d.bx[2] as i64, d.bx[3] as i64,
                round_to(d.score, 4), d.label, d.source.name(), crate::coco::name(d.label),
            ])).collect::<Vec<_>>(),
            "tracked": self.tracker.report(),
        });
        self.k += 1;
        record
    }
}

#[cfg(test)]
mod tests;

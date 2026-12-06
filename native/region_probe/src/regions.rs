//! Per-frame region selection by Frigate's rules (video/detect.py
//! `process_frames`, util/object.py; dev @ 3ecd17e) as the prototype's
//! `regions.py` applies them with an empty region grid; the start-up scan is
//! in [`crate::startup`].
//!
//! Stationary objects (motionless past the threshold, matched last frame, not
//! touched by a motion box) get no region and are seeded as detections; every
//! `interval` frames none counts as stationary. Object regions are clusters
//! of tracked boxes (the estimate for moving objects, the last box for still
//! ones) and last frame's untracked detections at 1.35x; motion regions, only
//! once the motion detector is calibrated, are clusters of the motion boxes
//! not wholly inside an object region at 2x.

use crate::geometry::{
    calculate_region, cluster_candidates, cluster_region, inside, min_region_size, overlaps, union,
    Bx, Shape,
};
use crate::tracker::{Track, Tracker};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Startup,
    Tile,
    Motion,
    Object,
    Recheck,
    Full,
    Overflow,
}

impl Kind {
    pub const ALL: [Kind; 7] = [
        Kind::Startup,
        Kind::Tile,
        Kind::Motion,
        Kind::Object,
        Kind::Recheck,
        Kind::Full,
        Kind::Overflow,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Startup => "startup",
            Self::Tile => "startup-tile",
            Self::Motion => "motion",
            Self::Object => "object",
            Self::Recheck => "recheck",
            Self::Full => "fullframe",
            Self::Overflow => "fullframe-overflow",
        }
    }
}

#[derive(Debug, Default)]
pub struct Selection {
    pub regions: Vec<(Bx, Kind)>,
    /// Stationary tracks carried without a region.
    pub seeds: Vec<Track>,
    pub recheck_frame: bool,
}

pub struct RegionSelector {
    shape: Shape,
    pub min_region: f64,
    thr: u32,
    interval: u32,
    counter: u32,
}

impl RegionSelector {
    pub fn new(shape: Shape, model_size: usize, stationary_threshold: u32, interval: u32) -> Self {
        Self {
            shape,
            min_region: min_region_size(model_size),
            thr: stationary_threshold,
            interval,
            counter: 0,
        }
    }

    pub fn select(&mut self, tracker: &Tracker, motion: &[Bx], calibrating: bool) -> Selection {
        let mut sel = Selection::default();
        let tracked: Vec<&Track> = tracker.tracked().collect();
        if self.counter == self.interval {
            self.counter = 0;
            sel.recheck_frame = true;
        } else {
            self.counter += 1;
            let wake: &[Bx] = if calibrating { &[] } else { motion };
            sel.seeds = tracked
                .iter()
                .filter(|t| {
                    t.motionless >= self.thr
                        && t.disappeared == 0
                        && !wake.iter().any(|&m| overlaps(t.bx, m))
                })
                .map(|&t| t.clone())
                .collect();
        }
        let (mut boxes, mut still) = (Vec::new(), Vec::new());
        for t in &tracked {
            if sel.seeds.iter().any(|s| s.id == t.id) {
                continue;
            }
            let st = t.motionless >= self.thr;
            boxes.push(if st {
                t.bx.map(f64::trunc)
            } else {
                tracker.estimate(t)
            });
            still.push(st);
        }
        for b in &tracker.untracked {
            boxes.push(b.map(f64::trunc));
            still.push(false);
        }
        let min = self.min_region;
        for c in cluster_candidates(self.shape, min, &boxes) {
            let kind = if c.iter().all(|&i| still[i]) {
                Kind::Recheck
            } else {
                Kind::Object
            };
            sel.regions
                .push((cluster_region(self.shape, min, &c, &boxes, 1.35), kind));
        }
        if !calibrating {
            let standalone: Vec<Bx> = motion
                .iter()
                .copied()
                .filter(|&b| !sel.regions.iter().any(|&(r, _)| inside(r, b)))
                .collect();
            for c in cluster_candidates(self.shape, min, &standalone) {
                let r = calculate_region(self.shape, union(&standalone, &c), min, 2.0);
                sel.regions.push((r, Kind::Motion));
            }
        }
        sel
    }
}

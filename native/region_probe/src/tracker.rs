//! Frigate's object lifecycle and stationary rules (track/norfair_tracker.py,
//! dev @ 3ecd17e) as the prototype's `tracker.py` keeps them: norfair's hit
//! counter (start 1, -1 per update, +2 per match, cap 25, gone below 0,
//! tracked once above 2), `disappeared`, `update_position` with the per-label
//! thresholds, `motionless` counting, and a frame without regions feeding
//! every present object back as its own detection. Association is the
//! prototype's greedy same-label IoU >= 0.2 against a constant-velocity
//! estimate, not norfair's Kalman filter.

use serde_json::{json, Value};

use crate::geometry::{area, iou, percentile, round_to, Bx, Det, Source};

/// (known_active_iou, stationary_check_iou, active_check_iou, history).
fn thresholds(label: i32) -> (f64, f64, f64, usize) {
    // bicycle, car, motorcycle, truck, boat
    if matches!(label, 1 | 2 | 3 | 7 | 8) {
        (0.2, 0.6, 0.75, 10)
    } else {
        (0.2, 0.6, 0.9, 10)
    }
}

#[derive(Debug, Clone)]
pub struct Track {
    pub id: u64,
    pub label: i32,
    pub bx: Bx,
    est: Bx,
    pub score: f64,
    vel: (f64, f64),
    hc: i32,
    pub init: bool,
    pub disappeared: u32,
    past: Vec<Bx>,
    pub region: Option<Bx>,
    seen: i64,
    src: Source,
    last_det_frame: i64,
    pub motionless: u32,
    position_changes: u32,
    hist: Vec<Bx>,
    pos_xs: [Vec<f64>; 4],
    pos_box: Bx,
}

pub struct Tracker {
    h: f64,
    w: f64,
    min_init: i32,
    hmax: i32,
    pub sthr: u32,
    pub tracks: Vec<Track>,
    /// Last update's detection boxes that are not a tracked object's.
    pub untracked: Vec<Bx>,
    next_id: u64,
    frame: i64,
}

impl Tracker {
    pub fn new(shape: (f64, f64), min_init: i32, max_disappeared: i32, stationary: u32) -> Self {
        Self {
            h: shape.0,
            w: shape.1,
            min_init,
            hmax: max_disappeared,
            sthr: stationary,
            tracks: Vec::new(),
            untracked: Vec::new(),
            next_id: 0,
            frame: -1,
        }
    }

    pub fn tracked(&self) -> impl Iterator<Item = &Track> {
        self.tracks.iter().filter(|t| t.init)
    }

    pub fn estimate(&self, t: &Track) -> Bx {
        let b = t.est;
        [
            b[0].max(0.0).trunc(),
            b[1].max(0.0).trunc(),
            b[2].min(self.w - 1.0).trunc(),
            b[3].min(self.h - 1.0).trunc(),
        ]
    }

    fn register(&self, t: &mut Track) {
        t.init = true;
        t.motionless = 0;
        t.position_changes = 0;
        let past = &t.past[t.past.len().saturating_sub(4)..];
        t.hist = past.to_vec();
        t.pos_xs = std::array::from_fn(|i| past.iter().map(|b| b[i]).collect());
        t.pos_box = [0.0, 0.0, self.w, self.h];
    }

    /// `update_position` with the classifier off: true when not moved.
    fn update_position(t: &mut Track, bx: Bx, stationary: bool) -> bool {
        let (known_active, st_iou, act_iou, n) = thresholds(t.label);
        t.hist.push(bx);
        let excess = t.hist.len().saturating_sub(n);
        t.hist.drain(..excess);
        let k = t.hist.len() as f64;
        let avg: Bx = std::array::from_fn(|i| t.hist.iter().map(|b| b[i]).sum::<f64>() / k);
        let avg_iou = iou(bx, avg);
        let mut by_area = t.hist.clone();
        by_area.sort_by(|a, b| area(*a).total_cmp(&area(*b)));
        let median = by_area[by_area.len() / 2];
        let reset = |t: &mut Track| {
            t.pos_xs = std::array::from_fn(|i| vec![bx[i]]);
            t.pos_box = bx;
        };
        if avg_iou < known_active {
            reset(t);
            return false;
        }
        let thr = if stationary { st_iou } else { act_iou };
        if avg_iou < thr && iou(t.pos_box, median) < thr {
            reset(t);
            return false;
        }
        if t.pos_xs[0].len() < 10 {
            for (xs, v) in t.pos_xs.iter_mut().zip(bx) {
                xs.push(v);
            }
            let xs = &t.pos_xs;
            t.pos_box = [
                percentile(&xs[0], 15.0),
                percentile(&xs[1], 15.0),
                percentile(&xs[2], 85.0),
                percentile(&xs[3], 85.0),
            ];
        }
        true
    }

    fn hit(&mut self, ti: usize, d: &Det) {
        let frame = self.frame;
        let (sthr, hmax, min_init) = (self.sthr, self.hmax, self.min_init);
        let mut t = self.tracks[ti].clone();
        let stationary = t.motionless >= sthr;
        let (nb, ob) = (d.bx, t.bx);
        t.vel = (
            (nb[0] + nb[2] - ob[0] - ob[2]) / 2.0,
            (nb[1] + nb[3] - ob[1] - ob[3]) / 2.0,
        );
        t.bx = nb;
        t.est = nb;
        t.score = d.score;
        t.region = d.region;
        t.src = d.source;
        t.seen = frame;
        if d.source == Source::Det {
            t.last_det_frame = frame;
        }
        t.past.push(nb);
        let excess = t.past.len().saturating_sub(4);
        t.past.drain(..excess);
        t.hc = (t.hc + 2).min(hmax);
        if !t.init {
            if t.hc > min_init {
                self.register(&mut t);
            }
        } else {
            t.disappeared = 0;
            if Self::update_position(&mut t, nb, stationary) {
                t.motionless += 1;
            } else {
                if t.position_changes == 0 || t.motionless >= sthr {
                    t.position_changes += 1;
                }
                t.motionless = 0;
                t.hist.clear();
            }
        }
        self.tracks[ti] = t;
    }

    /// `match_and_update` with a frame's merged detections.
    pub fn update(&mut self, dets: &[Det], frame: i64) {
        self.frame = frame;
        for t in &mut self.tracks {
            t.hc -= 1;
            let v = t.vel;
            t.est = [
                t.est[0] + v.0,
                t.est[1] + v.1,
                t.est[2] + v.0,
                t.est[3] + v.1,
            ];
        }
        self.tracks.retain(|t| t.hc >= 0);
        let mut pairs = Vec::new();
        for (ti, t) in self.tracks.iter().enumerate() {
            for (di, d) in dets.iter().enumerate() {
                if d.label == t.label {
                    let v = iou(t.est, d.bx);
                    if v >= 0.2 {
                        pairs.push((v, ti, di));
                    }
                }
            }
        }
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (mut tu, mut du) = (vec![false; self.tracks.len()], vec![false; dets.len()]);
        for (_, ti, di) in pairs {
            if tu[ti] || du[di] {
                continue;
            }
            tu[ti] = true;
            du[di] = true;
            self.hit(ti, &dets[di]);
        }
        for (t, &used) in self.tracks.iter_mut().zip(&tu) {
            if !used && t.init {
                t.disappeared += 1;
            }
        }
        for (d, _) in dets.iter().zip(&du).filter(|(_, &used)| !used) {
            self.tracks.push(Track {
                id: self.next_id,
                label: d.label,
                bx: d.bx,
                est: d.bx,
                score: d.score,
                vel: (0.0, 0.0),
                hc: 1,
                init: false,
                disappeared: 0,
                past: vec![d.bx],
                region: d.region,
                seen: frame,
                src: d.source,
                last_det_frame: frame,
                motionless: 0,
                position_changes: 0,
                hist: Vec::new(),
                pos_xs: Default::default(),
                pos_box: [0.0; 4],
            });
            self.next_id += 1;
        }
        let tracked: Vec<Bx> = self.tracked().map(|t| t.bx).collect();
        self.untracked = dets
            .iter()
            .map(|d| d.bx)
            .filter(|b| !tracked.contains(b))
            .collect();
    }

    /// No regions ran: every tracked object present last frame comes back
    /// as its own detection.
    pub fn update_frame_times(&mut self, frame: i64) {
        let dets: Vec<Det> = self
            .tracked()
            .filter(|t| t.disappeared == 0)
            .map(|t| Det {
                label: t.label,
                score: t.score,
                bx: t.bx,
                area: 0.0,
                region: t.region,
                source: Source::Carry,
            })
            .collect();
        self.update(&dets, frame);
    }

    /// Every tracked object; `present` is matched on this frame, fresh,
    /// seeded or carried.
    pub fn report(&self) -> Vec<Value> {
        self.tracked()
            .map(|t| {
                let present = t.seen == self.frame;
                json!({
                    "id": t.id, "cls": t.label, "class_id": t.label, "label": crate::coco::name(t.label),
                    "box": t.bx.map(|v| v as i64),
                    "score": round_to(t.score, 4), "stationary": t.motionless >= self.sthr,
                    "present": present,
                    "carried": present && matches!(t.src, Source::Seed | Source::Carry),
                    "age_since_det": self.frame - t.last_det_frame,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(bx: Bx) -> Det {
        Det {
            label: 0,
            score: 0.9,
            bx,
            area: (bx[2] - bx[0]) * (bx[3] - bx[1]),
            region: None,
            source: Source::Det,
        }
    }

    #[test]
    fn tracked_on_the_third_hit_and_dropped_after_25_misses() {
        let mut tr = Tracker::new((1080.0, 1920.0), 2, 25, 50);
        let b = [100.0, 100.0, 150.0, 250.0];
        tr.update(&[det(b)], 0);
        tr.update(&[det(b)], 1);
        assert_eq!(tr.tracked().count(), 0);
        tr.update(&[det(b)], 2);
        assert_eq!(tr.tracked().count(), 1);
        for f in 3..40 {
            tr.update(&[det(b)], f);
        }
        let mut misses = 0;
        while tr.tracked().count() > 0 {
            tr.update(&[], 40 + misses);
            misses += 1;
            assert!(misses < 100);
        }
        assert_eq!(misses, 26);
    }

    #[test]
    fn stationary_objects_are_carried_and_moving_resets_them() {
        let mut tr = Tracker::new((1080.0, 1920.0), 2, 25, 50);
        let b = [500.0, 300.0, 560.0, 450.0];
        for f in 0..60 {
            tr.update(&[det(b)], f);
        }
        assert!(tr.tracked().next().is_some_and(|t| t.motionless >= 50));
        tr.update_frame_times(60);
        let rep = &tr.report()[0];
        assert_eq!(rep["present"], true);
        assert_eq!(rep["carried"], true);
        assert_eq!(rep["box"], json!([500, 300, 560, 450]));
        assert_eq!(rep["age_since_det"], 1);
        let mut reset = false;
        for f in 61..75 {
            let dx = 15.0 * (f - 60) as f64;
            tr.update(&[det([500.0 + dx, 300.0, 560.0 + dx, 450.0])], f);
            reset |= tr.tracked().next().is_some_and(|t| t.motionless == 0);
        }
        assert!(reset && tr.report()[0]["stationary"] == false && tr.tracked().count() == 1);
    }
}

//! Frigate's `NorfairTracker` (track/norfair_tracker.py, dev @ 3ecd17e) for
//! a static camera, on norfair-rs: a car tracker (R 3.4, Q 0.03) and a
//! default one for every other label (R 3.4, Q 0.1), both matching with
//! `frigate_distance` below 2.5, `initialization_delay` = min_initialized,
//! `hit_counter_max` = max_disappeared and no re-ID (Frigate passes the
//! re-ID keys only for PTZ labels). On top: registration, `disappeared`,
//! `update_position` with the per-label thresholds and the median check,
//! `motionless` counting, `untracked_object_boxes`, a frame without regions
//! feeding every present object back as its own detection, and
//! track/tracked_object.py's score history and true-positive rule.
//!
//! Not Frigate: the visual stationary classifier is off, and ids are
//! sequential from registration. FRIGATE_DIFF.md has every difference.

use std::collections::HashMap;
use std::sync::Arc;

use norfair_rs::distances::{DistanceFunction, ScalarDistance};
use norfair_rs::filter::{FilterFactoryEnum, OptimizedKalmanFilterFactory};
use norfair_rs::{Detection, TrackedObject, TrackerConfig};
use serde_json::{json, Value};

use crate::geometry::{area, iou, percentile, round_to, Bx, Det, Source, CAR};

/// (known_active_iou, stationary_check_iou, active_check_iou, history).
fn thresholds(label: i32) -> (f64, f64, f64, usize) {
    // bicycle, car, motorcycle, truck, boat
    if matches!(label, 1 | 2 | 3 | 7 | 8) {
        (0.2, 0.6, 0.75, 10)
    } else {
        (0.2, 0.6, 0.9, 10)
    }
}

/// `statistics.median`: the mean of the middle two for an even count.
fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

/// norfair_tracker.py `distance`: the bottom-centre shift relative to the
/// estimate's size and the width and height ratios, as one Euclidean norm.
/// Rounded to `f32`, as norfair's distance matrix holds it, so matching and
/// the threshold see what they see in Python.
pub fn frigate_distance(det: &Detection, obj: &TrackedObject) -> f64 {
    let (d, e) = (&det.points, &obj.estimate);
    let (ew, eh) = (e[(1, 0)] - e[(0, 0)], e[(1, 1)] - e[(0, 1)]);
    let (dw, dh) = (d[(1, 0)] - d[(0, 0)], d[(1, 1)] - d[(0, 1)]);
    if ![ew, eh, dw, dh].iter().all(|v| v.is_finite())
        || ew <= 0.0
        || eh <= 0.0
        || dw <= 0.0
        || dh <= 0.0
    {
        return f64::INFINITY;
    }
    let dx = ((d[(0, 0)] + d[(1, 0)]) / 2.0 - (e[(0, 0)] + e[(1, 0)]) / 2.0) / ew;
    let dy = (d[(0, 1)].max(d[(1, 1)]) - e[(0, 1)].max(e[(1, 1)])) / eh;
    let wr = ew.max(dw) / ew.min(dw) - 1.0;
    let hr = eh.max(dh) / eh.min(dh) - 1.0;
    f64::from((dx * dx + dy * dy + wr * wr + hr * hr).sqrt() as f32)
}

/// What a norfair detection carries: Frigate's detection data.
#[derive(Debug, Clone)]
struct Hit {
    frame: i64,
    det: Det,
}

fn hit_of(d: &Detection) -> Option<&Hit> {
    d.data.as_ref()?.downcast_ref::<Hit>()
}

fn nf_tracker(q: f64, min_init: i32, max_disappeared: i32) -> norfair_rs::Tracker {
    // norfair-rs has no public custom-distance variant without its Python
    // feature; a `ScalarDistance` holds any `fn(&Detection, &TrackedObject)`
    // and every scalar variant dispatches to it alone.
    let mut cfg = TrackerConfig::new(
        DistanceFunction::Frobenius(ScalarDistance::new(frigate_distance)),
        2.5,
    );
    cfg.initialization_delay = min_init;
    cfg.hit_counter_max = max_disappeared;
    cfg.filter_factory =
        FilterFactoryEnum::Optimized(OptimizedKalmanFilterFactory::new(3.4, q, 10.0, 0.0, 1.0));
    // Kept here instead, as Python norfair keeps them (see `Tracker::mirror`).
    cfg.past_detections_length = 0;
    norfair_rs::Tracker::new(cfg).expect("valid norfair config")
}

#[derive(Debug, Clone)]
pub struct Track {
    pub id: u64,
    gid: i32,
    pub label: i32,
    pub bx: Bx,
    /// Frigate's `estimate`: the filter's, truncated and kept in the frame.
    est: Bx,
    pub score: f64,
    /// The last detection's area, as Frigate's `detect` computes it.
    pub area: f64,
    pub region: Option<Bx>,
    /// Frigate's `frame_time`: the frame of the last matched detection.
    seen: i64,
    src: Source,
    last_det_frame: i64,
    pub disappeared: u32,
    pub motionless: u32,
    position_changes: u32,
    hist: Vec<Bx>,
    pos_xs: [Vec<f64>; 4],
    pos_box: Bx,
    /// track/tracked_object.py: the last 10 scores, 0.0 for a frame the
    /// object was not matched on; a true positive once their median reaches
    /// the threshold, and for ever after.
    score_history: Vec<f64>,
    pub computed_score: f64,
    pub false_positive: bool,
    registered: i64,
}

pub struct Tracker {
    h: f64,
    w: f64,
    pub sthr: u32,
    /// `objects.filters.<label>.threshold`.
    pub threshold: f64,
    car: norfair_rs::Tracker,
    default: norfair_rs::Tracker,
    /// Registered objects, in registration order.
    pub tracks: Vec<Track>,
    /// Frigate's `untracked_object_boxes`: last update's detection boxes
    /// that are no tracked object's box.
    pub untracked: Vec<Bx>,
    /// Python norfair's `past_detections` per norfair object: (age, hit).
    past: HashMap<i32, Vec<(i32, Hit)>>,
    next_id: u64,
    frame: i64,
}

impl Tracker {
    pub fn new(shape: (f64, f64), min_init: i32, max_disappeared: i32, stationary: u32) -> Self {
        Self {
            h: shape.0,
            w: shape.1,
            sthr: stationary,
            threshold: 0.7,
            car: nf_tracker(0.03, min_init, max_disappeared),
            default: nf_tracker(0.1, min_init, max_disappeared),
            tracks: Vec::new(),
            untracked: Vec::new(),
            past: HashMap::new(),
            next_id: 0,
            frame: -1,
        }
    }

    pub fn tracked(&self) -> impl Iterator<Item = &Track> {
        self.tracks.iter()
    }

    pub fn estimate(&self, t: &Track) -> Bx {
        t.est
    }

    /// `_conditionally_add_to_past_detections` (4 kept, spread over the
    /// object's life), which norfair-rs replaces with the last 4.
    fn mirror(past: &mut HashMap<i32, Vec<(i32, Hit)>>, nf: &norfair_rs::Tracker, frame: i64) {
        for o in &nf.tracked_objects {
            let Some(hit) = o.last_detection.as_ref().and_then(hit_of) else {
                continue;
            };
            match past.get_mut(&o.global_id) {
                None => {
                    past.insert(o.global_id, vec![(0, hit.clone())]);
                }
                Some(p) if hit.frame == frame => {
                    if p.len() < 4 {
                        p.push((o.age, hit.clone()));
                    } else if o.age >= p[0].0 * 4 {
                        p.remove(0);
                        p.push((o.age, hit.clone()));
                    }
                }
                Some(_) => {}
            }
        }
    }

    fn register(&mut self, gid: i32, hit: &Hit, est: Bx) {
        let past: Vec<&Hit> = self
            .past
            .get(&gid)
            .into_iter()
            .flatten()
            .map(|p| &p.1)
            .collect();
        let boxes: Vec<Bx> = past.iter().map(|h| h.det.bx).collect();
        let d = &hit.det;
        self.tracks.push(Track {
            id: self.next_id,
            gid,
            label: d.label,
            bx: d.bx,
            est,
            score: d.score,
            area: d.area,
            region: d.region,
            seen: hit.frame,
            src: d.source,
            last_det_frame: past
                .iter()
                .filter(|h| h.det.source == Source::Det)
                .map(|h| h.frame)
                .max()
                .unwrap_or(-1),
            disappeared: 0,
            motionless: 0,
            position_changes: 0,
            pos_xs: std::array::from_fn(|i| boxes.iter().map(|b| b[i]).collect()),
            hist: boxes,
            pos_box: [0.0, 0.0, self.w, self.h],
            score_history: past.iter().map(|h| h.det.score).collect(),
            computed_score: 0.0,
            false_positive: true,
            registered: self.frame,
        });
        self.next_id += 1;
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

    /// norfair_tracker.py `update`: a registered object matched this frame.
    fn update_track(t: &mut Track, hit: &Hit, est: Bx, sthr: u32) {
        let d = &hit.det;
        t.disappeared = 0;
        let stationary = t.motionless >= sthr;
        if Self::update_position(t, d.bx, stationary) {
            t.motionless += 1;
        } else {
            if t.position_changes == 0 || t.motionless >= sthr {
                t.position_changes += 1;
            }
            t.motionless = 0;
            t.hist.clear();
        }
        t.bx = d.bx;
        t.est = est;
        t.score = d.score;
        t.area = d.area;
        t.region = d.region;
        t.seen = hit.frame;
        t.src = d.source;
        if d.source == Source::Det {
            t.last_det_frame = hit.frame;
        }
    }

    /// `match_and_update` with a frame's merged detections.
    pub fn update(&mut self, dets: &[Det], frame: i64) {
        self.frame = frame;
        let nf = |d: &Det| {
            let b = d.bx;
            let mut n = Detection::from_slice(&[b[0], b[1], b[2], b[3]], 2, 2).expect("2x2 points");
            n.label = Some(d.label.to_string());
            n.data = Some(Arc::new(Hit {
                frame,
                det: d.clone(),
            }));
            n
        };
        let (cars, rest): (Vec<&Det>, Vec<&Det>) = dets.iter().partition(|d| d.label == CAR);
        self.car.update(cars.into_iter().map(nf).collect(), 1, None);
        self.default
            .update(rest.into_iter().map(nf).collect(), 1, None);
        let (car, default) = (&self.car, &self.default);
        self.past.retain(|gid, _| {
            car.tracked_objects
                .iter()
                .chain(&default.tracked_objects)
                .any(|o| o.global_id == *gid)
        });
        Self::mirror(&mut self.past, &self.car, frame);
        Self::mirror(&mut self.past, &self.default, frame);
        let active: Vec<(i32, Hit, Bx)> = self
            .car
            .tracked_objects
            .iter()
            .chain(&self.default.tracked_objects)
            .filter(|o| !o.is_initializing && o.hit_counter >= 0)
            .filter_map(|o| {
                let hit = o.last_detection.as_ref().and_then(hit_of)?.clone();
                let e = &o.estimate;
                let est = [
                    e[(0, 0)].trunc().max(0.0),
                    e[(0, 1)].trunc().max(0.0),
                    e[(1, 0)].trunc().min(self.w - 1.0),
                    e[(1, 1)].trunc().min(self.h - 1.0),
                ];
                Some((o.global_id, hit, est))
            })
            .collect();
        for (gid, hit, est) in &active {
            match self.tracks.iter().position(|t| t.gid == *gid) {
                None => self.register(*gid, hit, *est),
                Some(i) if hit.frame != frame => {
                    let t = &mut self.tracks[i];
                    t.disappeared += 1;
                    if est[0] < est[2] && est[1] < est[3] {
                        t.est = *est;
                    }
                }
                Some(i) => Self::update_track(&mut self.tracks[i], hit, *est, self.sthr),
            }
        }
        self.tracks
            .retain(|t| active.iter().any(|(gid, _, _)| *gid == t.gid));
        let thr = self.threshold;
        for t in self.tracks.iter_mut().filter(|t| t.registered < frame) {
            t.score_history
                .push(if t.seen == frame { t.score } else { 0.0 });
            let excess = t.score_history.len().saturating_sub(10);
            t.score_history.drain(..excess);
            t.computed_score = median(&t.score_history);
            t.false_positive = t.false_positive && t.computed_score < thr;
        }
        let tracked: Vec<Bx> = self.tracks.iter().map(|t| t.bx).collect();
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
                area: t.area,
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
                    "false_positive": t.false_positive,
                    "computed_score": round_to(t.computed_score, 4),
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

    fn scored(bx: Bx, score: f64) -> Det {
        Det { score, ..det(bx) }
    }

    /// track/tracked_object.py: the history starts with the detections that
    /// initialised the track, updates from the frame after, and a 0.0 goes
    /// in for every frame without a match.
    #[test]
    fn a_track_is_a_true_positive_once_its_median_score_reaches_the_threshold() {
        let mut tr = Tracker::new((1080.0, 1920.0), 2, 25, 50);
        let (a, b) = ([100.0, 100.0, 150.0, 250.0], [800.0, 100.0, 850.0, 250.0]);
        for (f, s) in [0.9, 0.5, 0.6].into_iter().enumerate() {
            tr.update(&[scored(a, s), scored(b, 0.57)], f as i64);
        }
        let rep = tr.report();
        assert_eq!(
            (
                rep[0]["false_positive"].clone(),
                rep[0]["computed_score"].clone()
            ),
            (json!(true), json!(0.0))
        );
        // [0.9, 0.5, 0.6, 0.8]: median 0.7.
        tr.update(&[scored(a, 0.8), scored(b, 0.57)], 3);
        let rep = tr.report();
        assert_eq!(
            (
                rep[0]["false_positive"].clone(),
                rep[0]["computed_score"].clone()
            ),
            (json!(false), json!(0.7))
        );
        assert_eq!(rep[1]["false_positive"], true);
        // Missed frames pull the median down; once true, always true.
        for f in 4..8 {
            tr.update(&[scored(b, 0.57)], f);
        }
        let rep = tr.report();
        assert_eq!(
            (
                rep[0]["false_positive"].clone(),
                rep[0]["computed_score"].clone()
            ),
            (json!(false), json!(0.25))
        );
        assert_eq!(
            (
                rep[1]["false_positive"].clone(),
                rep[1]["computed_score"].clone()
            ),
            (json!(true), json!(0.57))
        );
    }

    /// Python norfair keeps 4 past detections spread over the object's
    /// life (norfair-rs keeps the last 4); registration takes Frigate's
    /// first scores from them. The expected history is what the norfair
    /// library gave for this sequence (regionpipe.norfair_tracker).
    #[test]
    fn registration_takes_pythons_past_detections() {
        let mut tr = Tracker::new((1080.0, 1920.0), 2, 25, 50);
        let b = [100.0, 100.0, 150.0, 250.0];
        let hits = [0, 1, 3, 5, 7, 9, 11, 12];
        for f in 0..13 {
            let dets: Vec<Det> = if hits.contains(&f) {
                vec![scored(b, f as f64 / 100.0)]
            } else {
                vec![]
            };
            tr.update(&dets, f);
        }
        let t = tr.tracked().next().expect("registered on frame 12");
        assert_eq!(t.score_history, [0.05, 0.07, 0.09, 0.12]);
    }

    fn nf_det(b: Bx) -> Detection {
        Detection::from_slice(&b, 2, 2).unwrap()
    }

    #[test]
    fn frigate_distance_is_shift_over_size_and_size_ratios() {
        let mut nf = nf_tracker(0.1, 2, 25);
        nf.update(vec![nf_det([100.0, 100.0, 200.0, 300.0])], 1, None);
        let o = &nf.tracked_objects[0];
        assert_eq!(
            frigate_distance(&nf_det([100.0, 100.0, 200.0, 300.0]), o),
            0.0
        );
        // Half a width right: 0.5.
        assert_eq!(
            frigate_distance(&nf_det([150.0, 100.0, 250.0, 300.0]), o),
            0.5
        );
        // Twice as tall, same bottom centre: height ratio 1.
        assert_eq!(
            frigate_distance(&nf_det([100.0, -100.0, 200.0, 300.0]), o),
            1.0
        );
        assert_eq!(
            frigate_distance(&nf_det([100.0, 100.0, 100.0, 300.0]), o),
            f64::INFINITY
        );
    }
}

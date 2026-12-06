//! Frigate's region shape, clustering and merge (dev @ 3ecd17e), ported from
//! the prototype's `regionpipe/geometry.py` with its arithmetic: Python's
//! `int()` truncates, its `round()` and numpy's `rint` round half to even,
//! and the box mapping runs in `f32` as numpy does on the model's rows.
//! Boxes are `[x0, y0, x1, y1]` in frame pixels.

pub type Bx = [f64; 4];

/// Model-pixel rows as the card returns them: score, class, x1, y1, x2, y2.
pub type Row = [f32; 6];

/// `(height, width)`.
pub type Shape = (f64, f64);

pub const CAR: i32 = 2;

pub fn round_to(x: f64, places: usize) -> f64 {
    format!("{x:.places$}").parse().unwrap_or(x)
}

/// util/image.py `calculate_region`: a square of the box's longest edge
/// times `multiplier` (floored to a multiple of 4), at least `model_size`,
/// shifted, never shrunk, into the frame.
pub fn calculate_region(shape: Shape, b: Bx, model_size: f64, multiplier: f64) -> Bx {
    let (h, w) = shape;
    let size = ((b[2] - b[0]).max(b[3] - b[1]) * multiplier / 4.0).floor() * 4.0;
    let size = size.trunc().max(model_size);
    let place = |lo: f64, hi: f64, side: f64| {
        let v = ((hi - lo) / 2.0 + lo - size / 2.0).trunc();
        if v < 0.0 {
            0.0
        } else if v > side - size {
            (side - size).max(0.0)
        } else {
            v
        }
    };
    let x = place(b[0], b[2], w);
    let y = place(b[1], b[3], h);
    [x, y, x + size, y + size]
}

/// Inclusive pixels, as Frigate counts them.
pub fn area(b: Bx) -> f64 {
    (b[2] - b[0] + 1.0) * (b[3] - b[1] + 1.0)
}

pub fn intersection(a: Bx, b: Bx) -> Option<Bx> {
    if a[2] < b[0] || a[0] > b[2] || a[1] > b[3] || a[3] < b[1] {
        return None;
    }
    Some([
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ])
}

pub fn iou(a: Bx, b: Bx) -> f64 {
    let Some(i) = intersection(a, b) else {
        return 0.0;
    };
    let ia = (i[2] - i[0] + 1.0).max(0.0) * (i[3] - i[1] + 1.0).max(0.0);
    if ia == 0.0 {
        0.0
    } else {
        ia / (area(a) + area(b) - ia)
    }
}

/// Within 5 px of a region border that is not itself within 5 px of the
/// frame edge.
pub fn clipped(b: Bx, r: Bx, shape: Shape) -> bool {
    let (h, w) = shape;
    (r[0] > 5.0 && b[0] - r[0] <= 5.0)
        || (r[1] > 5.0 && b[1] - r[1] <= 5.0)
        || (w - r[2] > 5.0 && r[2] - b[2] <= 5.0)
        || (h - r[3] > 5.0 && r[3] - b[3] <= 5.0)
}

/// The smallest region side. Frigate's is the model side rounded up to a
/// multiple of 4 below 320 and 320 for every larger model; here a region
/// model above 320 (RF-DETR at 384) gets its own side instead, so its crops
/// are never upscaled. At 320 the two agree.
pub fn min_region_size(model: usize) -> f64 {
    model.next_multiple_of(4) as f64
}

pub fn overlaps(a: Bx, b: Bx) -> bool {
    !(a[2] < b[0] || a[0] > b[2] || a[1] > b[3] || a[3] < b[1])
}

pub fn inside(outer: Bx, inner: Bx) -> bool {
    inner[0] >= outer[0] && inner[1] >= outer[1] && inner[2] <= outer[2] && inner[3] <= outer[3]
}

/// A box may be as small as 10 % of its region's area.
fn cluster_boundary(b: Bx, min_region: f64) -> Bx {
    let (bw, bh) = (b[2] - b[0], b[3] - b[1]);
    let max_region = min_region.max(((bw * bh).abs() / 0.1).sqrt().trunc());
    let (cx, cy) = (bw / 2.0 + b[0], bh / 2.0 + b[1]);
    let dx = (max_region - bw / 2.0 * 1.1).trunc();
    let dy = (max_region - bh / 2.0 * 1.1).trunc();
    [
        (cx - dx).trunc(),
        (cy - dy).trunc(),
        (cx + dx).trunc(),
        (cy + dy).trunc(),
    ]
}

pub fn union(boxes: &[Bx], idx: &[usize]) -> Bx {
    let pick = |k: usize, f: fn(f64, f64) -> f64| {
        idx.iter().map(|&i| boxes[i][k]).reduce(f).unwrap_or(0.0)
    };
    [
        pick(0, f64::min),
        pick(1, f64::min),
        pick(2, f64::max),
        pick(3, f64::max),
    ]
}

pub fn cluster_region(shape: Shape, min_region: f64, idx: &[usize], boxes: &[Bx], m: f64) -> Bx {
    calculate_region(shape, union(boxes, idx), min_region, m)
}

/// Greedy in list order: a box joins the seed's cluster when it lies inside
/// the seed's boundary and, once the merged region outgrows `min_region`,
/// every member keeps at least 5 % of its area. Deduplicated and sorted as
/// Python sorts tuples.
pub fn cluster_candidates(shape: Shape, min_region: f64, boxes: &[Bx]) -> Vec<Vec<usize>> {
    let mut used = vec![false; boxes.len()];
    let mut out: Vec<Vec<usize>> = Vec::new();
    for (i, &b) in boxes.iter().enumerate() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let mut cluster = vec![i];
        let boundary = cluster_boundary(b, min_region);
        for (j, &c) in boxes.iter().enumerate() {
            if used[j] || !inside(boundary, c) {
                continue;
            }
            let mut pot = cluster.clone();
            pot.push(j);
            let reg = cluster_region(shape, min_region, &pot, boxes, 1.35);
            if reg[2] - reg[0] > min_region
                && pot.iter().any(|&k| area(boxes[k]) / area(reg) < 0.05)
            {
                continue;
            }
            cluster.push(j);
            used[j] = true;
        }
        cluster.sort_unstable();
        out.push(cluster);
    }
    out.sort();
    out.dedup();
    out
}

/// `cv2.dnn.NMSBoxes` on `(x, y, w, h)` boxes: scores strictly above
/// `score_thr` (in `f32`), stable by descending score, a box kept while its
/// IoU (no +1, Rect2d) with every kept one is at most `nms_thr`.
pub fn nms(boxes: &[Bx], scores: &[f32], score_thr: f32, nms_thr: f32) -> Vec<usize> {
    let mut order: Vec<usize> = (0..boxes.len())
        .filter(|&i| scores[i] > score_thr)
        .collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let overlap = |a: Bx, b: Bx| {
        let iw = (a[0] + a[2]).min(b[0] + b[2]) - a[0].max(b[0]);
        let ih = (a[1] + a[3]).min(b[1] + b[3]) - a[1].max(b[1]);
        let inter = if iw > 0.0 && ih > 0.0 { iw * ih } else { 0.0 };
        let total = a[2] * a[3] + b[2] * b[3] - inter;
        if total <= 0.0 {
            0.0
        } else {
            inter / total
        }
    };
    let mut kept: Vec<usize> = Vec::new();
    for i in order {
        if kept
            .iter()
            .all(|&k| overlap(boxes[i], boxes[k]) as f32 <= nms_thr)
        {
            kept.push(i);
        }
    }
    kept
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Det,
    Seed,
    Carry,
}

impl Source {
    pub fn name(self) -> &'static str {
        match self {
            Self::Det => "det",
            Self::Seed => "seed",
            Self::Carry => "carry",
        }
    }
}

/// Frigate's detection tuple: `region` is `None` for a full-frame pass, a
/// seeded box or a carried one.
#[derive(Debug, Clone, PartialEq)]
pub struct Det {
    pub label: i32,
    pub score: f64,
    pub bx: Bx,
    pub area: f64,
    pub region: Option<Bx>,
    pub source: Source,
}

/// Groups in first-appearance order of their label, as Python's
/// `defaultdict` iterates.
fn by_label<'a>(dets: impl Iterator<Item = &'a Det>) -> Vec<Vec<&'a Det>> {
    let mut groups: Vec<Vec<&Det>> = Vec::new();
    for d in dets {
        match groups.iter_mut().find(|g| g[0].label == d.label) {
            Some(g) => g.push(d),
            None => groups.push(vec![d]),
        }
    }
    groups
}

/// util/object.py `reduce_detections`: per-label NMS at score 0.5 (IoU 0.4,
/// car 0.6) where a detection clipped by its region enters at 0.6, then
/// smallest-first consolidation: a box > 90 % (car 80 %) inside a larger one
/// of its label goes, unless it is under 5 % of that one's area.
pub fn reduce_detections(shape: Shape, dets: &[Det]) -> Vec<Det> {
    let mut sel: Vec<&Det> = Vec::new();
    for g in by_label(dets.iter()) {
        let boxes: Vec<Bx> = g
            .iter()
            .map(|o| [o.bx[0], o.bx[1], o.bx[2] - o.bx[0], o.bx[3] - o.bx[1]])
            .collect();
        let conf: Vec<f32> = g
            .iter()
            .map(|o| match o.region {
                Some(r) if clipped(o.bx, r, shape) => 0.6,
                _ => o.score as f32,
            })
            .collect();
        let thr = if g[0].label == CAR { 0.6 } else { 0.4 };
        sel.extend(nms(&boxes, &conf, 0.5, thr).into_iter().map(|i| g[i]));
    }
    let mut out = Vec::new();
    for g in by_label(sel.into_iter()) {
        if g.len() == 1 {
            out.push(g[0].clone());
            continue;
        }
        let mut s = g;
        s.sort_by(|a, b| a.area.total_cmp(&b.area));
        let thr = if s[0].label == CAR { 0.8 } else { 0.9 };
        for (i, cur) in s.iter().enumerate() {
            let ca = area(cur.bx);
            let inside = s[i + 1..].iter().any(|other| {
                ca / area(other.bx) >= 0.05
                    && intersection(cur.bx, other.bx).is_some_and(|ib| area(ib) / ca > thr)
            });
            if !inside {
                out.push((*cur).clone());
            }
        }
    }
    out
}

/// numpy's linear percentile, with its two-sided lerp.
pub fn percentile(v: &[f64], q: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let index = q / 100.0 * (s.len() - 1) as f64;
    let lo = index.floor();
    let t = index - lo;
    let (a, b) = (s[lo as usize], s[(lo as usize + 1).min(s.len() - 1)]);
    let d = b - a;
    if t >= 0.5 {
        b - d * (1.0 - t)
    } else {
        a + d * t
    }
}

pub fn letterbox_scale(w: f64, h: f64, size: f64) -> f64 {
    (size / w).min(size / h)
}

/// The letterboxed picture's size: `round(W * s)`, at least 1.
pub fn letterbox_inner(w: f64, h: f64, size: f64) -> (f64, f64) {
    let s = letterbox_scale(w, h, size);
    (
        (w * s).round_ties_even().max(1.0),
        (h * s).round_ties_even().max(1.0),
    )
}

/// Model-pixel rows to frame boxes in `f32`, as numpy computes them: divided
/// by the scale, offset, clamped to the frame; boxes starting at the far
/// edge or collapsed are dropped. Out: x1, y1, x2, y2, score, class.
pub fn map_rows(rows: &[Row], scale: f64, x0: f64, y0: f64, w: f64, h: f64) -> Vec<Row> {
    let (s, x0, y0) = (scale as f32, x0 as f32, y0 as f32);
    let (wm, hm) = ((w - 1.0) as f32, (h - 1.0) as f32);
    rows.iter()
        .filter_map(|r| {
            let b = [
                (r[2] / s + x0).clamp(0.0, wm),
                (r[3] / s + y0).clamp(0.0, hm),
                (r[4] / s + x0).clamp(0.0, wm),
                (r[5] / s + y0).clamp(0.0, hm),
            ];
            let keep = b[0] < wm && b[1] < hm && b[2] > b[0] && b[3] > b[1];
            keep.then_some([b[0], b[1], b[2], b[3], r[0], r[1]])
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPE: Shape = (1080.0, 1920.0);

    #[test]
    fn regions_are_square_at_least_the_minimum_and_inside_the_frame() {
        for b in [
            [0.0, 0.0, 10.0, 10.0],
            [1900.0, 1060.0, 1919.0, 1079.0],
            [900.0, 500.0, 950.0, 560.0],
            [-50.0, -50.0, 5.0, 5.0],
        ] {
            let r = calculate_region(SHAPE, b, 320.0, 2.0);
            assert!(r[2] - r[0] == r[3] - r[1] && r[2] - r[0] >= 320.0, "{r:?}");
            assert!(r[0] >= 0.0 && r[1] >= 0.0 && r[2] <= 1920.0 && r[3] <= 1080.0);
        }
        let r = calculate_region(SHAPE, [100.0, 100.0, 700.0, 300.0], 320.0, 1.35);
        assert_eq!(r[2] - r[0], 808.0);
        let r = calculate_region(SHAPE, [0.0, 0.0, 1900.0, 1000.0], 320.0, 1.35);
        assert!(r[0] == 0.0 && r[1] == 0.0 && r[2] - r[0] > 1080.0);
    }

    #[test]
    fn a_region_covers_its_box() {
        let mut seed = 1u64;
        let mut next = |n: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        for _ in 0..500 {
            let (x0, y0) = (next(1880) as f64, next(1040) as f64);
            let w = 5.0 + next((600.0f64).min(1920.0 - x0) as u64 - 5) as f64;
            let h = 5.0 + next((600.0f64).min(1080.0 - y0) as u64 - 5) as f64;
            let b = [x0, y0, x0 + w, y0 + h];
            for m in [1.35, 2.0] {
                let r = calculate_region(SHAPE, b, 320.0, m);
                assert!(inside(r, b), "{b:?} {r:?}");
            }
        }
    }

    #[test]
    fn clusters_merge_neighbours_and_keep_a_tiny_box_apart() {
        let near = [[500.0, 500.0, 540.0, 600.0], [560.0, 500.0, 600.0, 600.0]];
        assert_eq!(cluster_candidates(SHAPE, 320.0, &near), vec![vec![0, 1]]);
        let far = [[100.0, 100.0, 140.0, 200.0], [1500.0, 800.0, 1540.0, 900.0]];
        assert_eq!(
            cluster_candidates(SHAPE, 320.0, &far),
            vec![vec![0], vec![1]]
        );
        let big_small = [[100.0, 100.0, 900.0, 900.0], [950.0, 950.0, 955.0, 955.0]];
        assert_eq!(
            cluster_candidates(SHAPE, 320.0, &big_small),
            vec![vec![0], vec![1]]
        );
    }

    /// The cases `cv2.dnn.NMSBoxes` answered on the host (OpenCV 4.11, 5.1).
    #[test]
    fn nms_matches_opencv() {
        let b = [[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]];
        assert_eq!(nms(&b, &[0.5, 0.6], 0.5, 0.4), vec![1]);
        let b = [[0.0, 0.0, 10.0, 10.0], [1.0, 0.0, 10.0, 10.0]];
        assert_eq!(nms(&b, &[0.7, 0.6], 0.5, 0.8), vec![0]);
        assert_eq!(nms(&b, &[0.7, 0.6], 0.5, 0.9), vec![0, 1]);
        let b = [[0.0, 0.0, 10.0, 10.0], [5.0, 0.0, 10.0, 10.0]];
        assert_eq!(nms(&b, &[0.7, 0.7], 0.5, 0.2), vec![0]);
    }

    #[test]
    fn letterbox_rows_map_back() {
        for (h, w) in [
            (1080.0, 1920.0),
            (1920.0, 2560.0),
            (480.0, 640.0),
            (720.0, 720.0),
        ] {
            for size in [320.0, 640.0] {
                let s = letterbox_scale(w, h, size);
                let b = [0.25 * w, 0.3 * h, 0.6 * w, 0.9 * h];
                let row = [
                    0.9,
                    0.0,
                    (b[0] * s) as f32,
                    (b[1] * s) as f32,
                    (b[2] * s) as f32,
                    (b[3] * s) as f32,
                ];
                let back = map_rows(&[row], s, 0.0, 0.0, w, h);
                for k in 0..4 {
                    assert!((back[0][k] as f64 - b[k]).abs() < 1e-3 * w.max(h));
                }
                assert_eq!((back[0][4], back[0][5]), (0.9, 0.0));
            }
        }
    }

    #[test]
    fn a_box_past_the_frame_is_clamped() {
        let back = map_rows(
            &[[0.9, 0.0, 150.0, 150.0, 319.0, 319.0]],
            1.0,
            1720.0,
            880.0,
            1920.0,
            1080.0,
        );
        assert_eq!((back[0][2], back[0][3]), (1919.0, 1079.0));
    }
}

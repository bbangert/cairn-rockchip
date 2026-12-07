//! A model's outputs to rows: score, COCO 80-index, x1, y1, x2, y2 in model
//! pixels, in score order — what the pipeline maps and merges whatever the
//! model.

use crate::coco;
use crate::geometry::Row;

/// Rockchip's post-processing operator: rows already, unused ones zero.
pub fn yolo_pp(values: &[f32]) -> Vec<Row> {
    values
        .as_chunks::<6>()
        .0
        .iter()
        .filter(|r| r[0] > 0.0)
        .copied()
        .collect()
}

/// RF-DETR as upstream post-processes it (rfdetr `postprocess.py`, verified
/// in `model_cmp/results_rfdetr.md`): sigmoid over queries x classes, the
/// stable top 300 of the flattened scores, the class a COCO category id,
/// `cxcywh` of the input to corners; no NMS. Kept: scores at least
/// `min_score` whose category has a class. Selecting the candidates first
/// gives the same rows as sorting all of them: every score above one at or
/// over the threshold is over it too.
pub fn rfdetr(
    boxes: &[f32],
    logits: &[f32],
    classes: usize,
    side: f32,
    min_score: f64,
) -> Vec<Row> {
    const TOP: usize = 300;
    let sigmoid = |x: f32| 1.0 / (1.0 + (-f64::from(x)).exp());
    let mut cand: Vec<(f64, usize)> = logits
        .iter()
        .enumerate()
        .map(|(i, &x)| (sigmoid(x), i))
        .filter(|&(p, _)| p >= min_score)
        .collect();
    cand.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    cand.truncate(TOP);
    cand.into_iter()
        .filter_map(|(p, i)| {
            let (q, category) = (i / classes, i % classes);
            let class = coco::from_category(category)?;
            let b = boxes.get(q * 4..q * 4 + 4)?;
            let [cx, cy, w, h] = [b[0] * side, b[1] * side, b[2] * side, b[3] * side];
            Some([
                p as f32,
                class as f32,
                cx - w / 2.0,
                cy - h / 2.0,
                cx + w / 2.0,
                cy + h / 2.0,
            ])
        })
        .collect()
}

/// One output tensor as the NPU leaves it: int8 codes, dense NCHW, with the
/// per-tensor affine quantization that gives them their values.
#[derive(Debug, Clone, Copy)]
pub struct Codes<'a> {
    pub values: &'a [i8],
    pub zero_point: i32,
    pub scale: f32,
}

impl Codes<'_> {
    /// `(q - zero_point) * scale` in f32, as Cairn's `RawI8::dequantize`: the
    /// one conversion every value of the decode goes through.
    pub fn value(&self, q: i8) -> f32 {
        (i64::from(q) - i64::from(self.zero_point)) as f32 * self.scale
    }
}

/// One stride level of a split head: its DFL box tensor `[1, 4 x reg_max, H, W]`
/// and class tensor `[1, nc, H, W]`.
#[derive(Debug, Clone, Copy)]
pub struct Level<'a> {
    pub boxes: Codes<'a>,
    pub classes: Codes<'a>,
    pub cols: usize,
    pub rows: usize,
    pub stride: f64,
}

/// Cairn's default NMS for a split head (`DEFAULT_NMS`): IoU 0.45 within a
/// class, at most 300 candidates into it.
pub const NMS_IOU: f64 = 0.45;
pub const MAX_CANDIDATES: usize = 300;

/// What a box may span, in input sides, before it is dropped as garbage
/// (Cairn's `MAX_EXTENT`).
const MAX_EXTENT: f64 = 4.0;

struct Candidate {
    score: f64,
    class: usize,
    corners: [f64; 4],
}

/// The expectation of the bin under the softmax of `reg_max` logits.
fn dfl_distance(logit: impl Fn(usize) -> f64, reg_max: usize) -> f64 {
    let max = (0..reg_max).map(&logit).fold(f64::NEG_INFINITY, f64::max);
    let (mut total, mut weighted) = (0.0, 0.0);
    for bin in 0..reg_max {
        let weight = (logit(bin) - max).exp();
        total += weight;
        weighted += weight * bin as f64;
    }
    weighted / total
}

fn keep(
    out: &mut Vec<Candidate>,
    level: &Level,
    side: f64,
    cell: usize,
    (class, score): (usize, f64),
    sides: [f64; 4],
) {
    let [l, t, r, b] = sides;
    let (x, y) = (
        (cell % level.cols) as f64 + 0.5,
        (cell / level.cols) as f64 + 0.5,
    );
    let s = level.stride;
    let corners = [(x - l) * s, (y - t) * s, (x + r) * s, (y + b) * s];
    let finite = corners.iter().all(|v| v.is_finite());
    let bounded = corners[2] - corners[0] <= MAX_EXTENT * side
        && corners[3] - corners[1] <= MAX_EXTENT * side;
    if finite && bounded {
        out.push(Candidate {
            score,
            class,
            corners,
        });
    }
}

fn iou(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let area = |r: &[f64; 4]| (r[2] - r[0]).max(0.0) * (r[3] - r[1]).max(0.0);
    let union = area(a) + area(b) - w * h;
    if union <= 0.0 {
        0.0
    } else {
        w * h / union
    }
}

/// Score order (stable), the first [`MAX_CANDIDATES`], then greedy NMS
/// within a class, as Cairn's `finish` for a head with NMS.
fn finish(mut candidates: Vec<Candidate>) -> Vec<Row> {
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    candidates.truncate(MAX_CANDIDATES);
    let mut kept: Vec<Candidate> = Vec::new();
    for c in candidates {
        if !kept
            .iter()
            .any(|k| k.class == c.class && iou(&k.corners, &c.corners) >= NMS_IOU)
        {
            kept.push(c);
        }
    }
    kept.into_iter()
        .map(|c| {
            let [x1, y1, x2, y2] = c.corners.map(|v| v as f32);
            [c.score as f32, c.class as f32, x1, y1, x2, y2]
        })
        .collect()
}

/// A YOLOv8/v9 split DFL head's int8 outputs to rows in model pixels, for a
/// square input of `side`: per cell the best class (the later class on a
/// tie), kept at `floor` or above, its box `dist2bbox` around the cell
/// centre, then NMS. Ported from Cairn's `split_head_i8` (cairn-detect
/// `infer/heads.rs`): class codes are compared as codes, which ranks them
/// as their values do because every scale is positive (the caller checks),
/// and only a winner over the lowest passing code is dequantized and its box
/// read. The tensors' lengths are the caller's to have checked.
pub fn split_dfl_i8(
    levels: &[Level],
    nc: usize,
    reg_max: usize,
    side: f64,
    floor: f64,
) -> Vec<Row> {
    let mut candidates = Vec::new();
    let mut best: Vec<i8> = Vec::new();
    for level in levels {
        let cells = level.cols * level.rows;
        let cls = &level.classes;
        // The smallest code whose value reaches the floor, by the decode's
        // own comparison; none means no cell of this level can pass.
        let codes: [i8; 256] = std::array::from_fn(|i| (i as i16 + i16::from(i8::MIN)) as i8);
        let first = codes.partition_point(|&q| f64::from(cls.value(q)) < floor);
        let (Some(&lowest), true) = (codes.get(first), cells > 0 && nc > 0) else {
            continue;
        };
        let planes = cls.values[..nc * cells].chunks_exact(cells);
        best.clear();
        best.resize(cells, i8::MIN);
        for plane in planes.clone() {
            for (b, &q) in best.iter_mut().zip(plane) {
                *b = (*b).max(q);
            }
        }
        for (cell, &code) in best.iter().enumerate() {
            if code < lowest {
                continue;
            }
            let Some(class) = planes.clone().rposition(|plane| plane[cell] == code) else {
                continue;
            };
            let score = f64::from(cls.value(code));
            let bx = &level.boxes;
            let logit = |k: usize, bin: usize| {
                f64::from(bx.value(bx.values[(k * reg_max + bin) * cells + cell]))
            };
            let sides = [0, 1, 2, 3].map(|k| dfl_distance(|bin| logit(k, bin), reg_max));
            keep(&mut candidates, level, side, cell, (class, score), sides);
        }
    }
    finish(candidates)
}

#[cfg(test)]
mod split_tests {
    use super::*;

    /// A plain reading of the same head over every value dequantized: argmax
    /// over the classes in f64 (`>=`, so the later class wins a tie), the
    /// floor, DFL over all four sides of every kept cell.
    fn reference(levels: &[Level], nc: usize, reg_max: usize, side: f64, floor: f64) -> Vec<Row> {
        let mut candidates = Vec::new();
        for level in levels {
            let cells = level.cols * level.rows;
            let cls: Vec<f64> = level
                .classes
                .values
                .iter()
                .map(|&q| f64::from(level.classes.value(q)))
                .collect();
            let bx: Vec<f64> = level
                .boxes
                .values
                .iter()
                .map(|&q| f64::from(level.boxes.value(q)))
                .collect();
            for cell in 0..cells {
                let (mut class, mut score) = (0, cls[cell]);
                for c in 1..nc {
                    if cls[c * cells + cell] >= score {
                        (class, score) = (c, cls[c * cells + cell]);
                    }
                }
                if score < floor {
                    continue;
                }
                let sides = [0, 1, 2, 3]
                    .map(|k| dfl_distance(|bin| bx[(k * reg_max + bin) * cells + cell], reg_max));
                keep(&mut candidates, level, side, cell, (class, score), sides);
            }
        }
        finish(candidates)
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    struct Head {
        side: usize,
        boxes: Vec<Vec<i8>>,
        classes: Vec<Vec<i8>>,
        bq: (i32, f32),
        cq: (i32, f32),
    }

    const NC: usize = 80;
    const REG: usize = 16;

    impl Head {
        fn new(
            side: usize,
            bq: (i32, f32),
            cq: (i32, f32),
            mut fill: impl FnMut(bool) -> i8,
        ) -> Self {
            let mut h = Self {
                side,
                boxes: Vec::new(),
                classes: Vec::new(),
                bq,
                cq,
            };
            for stride in [8, 16, 32] {
                let cells = (side / stride) * (side / stride);
                h.boxes
                    .push((0..4 * REG * cells).map(|_| fill(true)).collect());
                h.classes
                    .push((0..NC * cells).map(|_| fill(false)).collect());
            }
            h
        }

        fn levels(&self) -> Vec<Level<'_>> {
            [8usize, 16, 32]
                .iter()
                .enumerate()
                .map(|(l, &stride)| Level {
                    boxes: Codes {
                        values: &self.boxes[l],
                        zero_point: self.bq.0,
                        scale: self.bq.1,
                    },
                    classes: Codes {
                        values: &self.classes[l],
                        zero_point: self.cq.0,
                        scale: self.cq.1,
                    },
                    cols: self.side / stride,
                    rows: self.side / stride,
                    stride: stride as f64,
                })
                .collect()
        }

        /// Cell `(x, y)` of level `l`: class `class` at `code`, and each
        /// side's DFL logits one-hot at its distance (codes 127 against
        /// -128 at scale 1: the softmax is the bin to f64 precision).
        fn plant(
            &mut self,
            l: usize,
            (x, y): (usize, usize),
            class: usize,
            code: i8,
            d: [usize; 4],
        ) {
            let cols = self.side / [8, 16, 32][l];
            let cells = cols * cols;
            let cell = y * cols + x;
            self.classes[l][class * cells + cell] = code;
            for (k, &dist) in d.iter().enumerate() {
                for bin in 0..REG {
                    self.boxes[l][(k * REG + bin) * cells + cell] =
                        if bin == dist { 127 } else { -128 };
                }
            }
        }
    }

    /// Cairn's hand-worked three-level case (`THREE_LEVELS` in its
    /// heads.rs), at 640: corners `(cell + 0.5 -+ distance) x stride`.
    #[test]
    fn three_planted_boxes_decode_to_their_hand_worked_corners() {
        let mut h = Head::new(640, (0, 1.0), (-128, 1.0 / 255.0), |_| -128);
        h.plant(0, (10, 20), 0, 101, [1, 2, 3, 4]);
        h.plant(1, (30, 5), 1, 76, [2, 1, 5, 3]);
        h.plant(2, (4, 12), 2, 50, [3, 4, 2, 1]);
        let rows = split_dfl_i8(&h.levels(), NC, REG, 640.0, 0.5);
        let want = [
            (0.0, [76.0, 148.0, 108.0, 196.0], 101),
            (1.0, [456.0, 72.0, 568.0, 136.0], 76),
            (2.0, [48.0, 272.0, 208.0, 432.0], 50),
        ];
        assert_eq!(rows.len(), 3, "{rows:?}");
        for (row, (class, corners, code)) in rows.iter().zip(want) {
            assert_eq!(row[1], class);
            assert_eq!(row[0], (code + 128) as f32 * (1.0 / 255.0));
            for (got, want) in row[2..].iter().zip(corners) {
                assert!((got - want).abs() < 1e-3, "{row:?}");
            }
        }
        // Below the floor (0.5 is code 0 at this quantization) nothing.
        assert!(split_dfl_i8(&h.levels(), NC, REG, 640.0, 0.95).is_empty());
    }

    #[test]
    fn the_int8_decode_gives_the_rows_of_the_dequantized_reference() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let quants = [
            ((-5, 0.11), (-128, 1.0 / 255.0)),
            ((0, 0.07), (0, 1.0 / 127.0)),
            ((17, 0.2), (-20, 0.0068)),
        ];
        let mut total = 0;
        for side in [320, 640] {
            for (bq, cq) in quants {
                let probe = Codes {
                    values: &[],
                    zero_point: cq.0,
                    scale: cq.1,
                };
                let at = (i8::MIN..=i8::MAX)
                    .find(|&q| probe.value(q) >= 0.5)
                    .unwrap();
                let hot = [at.saturating_sub(1), at, at.saturating_add(1), i8::MAX];
                let h = Head::new(side, bq, cq, |is_box| {
                    let r = rng.next();
                    if is_box {
                        r as i8
                    } else if r.is_multiple_of(64) {
                        hot[(r >> 8) as usize % 4]
                    } else {
                        [i8::MIN, at.saturating_sub(40)][(r >> 8) as usize % 2]
                    }
                });
                for floor in [0.25, 0.5, 0.7] {
                    let got = split_dfl_i8(&h.levels(), NC, REG, side as f64, floor);
                    let want = reference(&h.levels(), NC, REG, side as f64, floor);
                    assert_eq!(got, want, "side {side} quant {bq:?} {cq:?} floor {floor}");
                    total += got.len();
                }
            }
        }
        assert!(total > 200, "only {total} rows compared");
    }

    #[test]
    fn nms_drops_an_overlapping_box_of_its_own_class_only() {
        let mut h = Head::new(320, (0, 1.0), (-128, 1.0 / 255.0), |_| -128);
        // Neighbouring cells, same distances: 64 px boxes 8 px apart, IoU
        // 56/72 = 0.78.
        h.plant(0, (10, 10), 0, 120, [4, 4, 4, 4]);
        h.plant(0, (11, 10), 0, 100, [4, 4, 4, 4]);
        h.plant(0, (12, 10), 2, 90, [4, 4, 4, 4]);
        let rows = split_dfl_i8(&h.levels(), NC, REG, 320.0, 0.5);
        let classes: Vec<f32> = rows.iter().map(|r| r[1]).collect();
        assert_eq!(classes, [0.0, 2.0], "{rows:?}");
        assert!(rows[0][0] > rows[1][0]);
    }
}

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

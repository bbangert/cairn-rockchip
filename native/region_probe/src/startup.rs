//! The first frame's start-up scan (the prototype's `startup.py`; Frigate has
//! none without a learned region grid): `full` is one full-frame pass,
//! `tiles` adds native tiles of the region model's side with ~15 % overlap,
//! whose detections touching an interior tile edge are dropped because a
//! neighbour or the full frame holds the whole object.

use crate::geometry::{Bx, Row};

const OVERLAP: f64 = 0.15;
const EDGE: f32 = 2.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Startup {
    None,
    Full,
    Tiles,
}

/// `np.linspace(0, L - w, n)` rounded half to even.
fn axis_starts(len: f64, w: f64) -> Vec<f64> {
    if len <= w {
        return vec![0.0];
    }
    let n = ((len - w) / (w * (1.0 - OVERLAP))).ceil() as usize + 1;
    let step = (len - w) / (n - 1) as f64;
    (0..n)
        .map(|i| if i == n - 1 { len - w } else { i as f64 * step })
        .map(f64::round_ties_even)
        .collect()
}

/// Square tiles covering the frame; a side shorter than `size` gives tiles
/// running past it, which the crop pads.
pub fn tiles(w: f64, h: f64, size: f64) -> Vec<Bx> {
    let xs = axis_starts(w, size);
    axis_starts(h, size)
        .into_iter()
        .flat_map(|y| xs.iter().map(move |&x| [x, y, x + size, y + size]))
        .collect()
}

/// Mapped rows (x1, y1, x2, y2, score, class) without those within `EDGE` px
/// of a tile side that is not a frame side.
pub fn edge_filter(rows: Vec<Row>, tile: Bx, w: f64, h: f64) -> Vec<Row> {
    let [x0, y0] = [tile[0] as f32, tile[1] as f32];
    let (x1, y1) = (tile[2].min(w) as f32, tile[3].min(h) as f32);
    let (w, h) = (w as f32, h as f32);
    rows.into_iter()
        .filter(|d| {
            !((x0 > 0.0 && d[0] <= x0 + EDGE)
                || (y0 > 0.0 && d[1] <= y0 + EDGE)
                || (x1 < w && d[2] >= x1 - EDGE)
                || (y1 < h && d[3] >= y1 - EDGE))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_cover_the_frame() {
        let t = tiles(1920.0, 1080.0, 320.0);
        let mut cover = vec![false; 1920 * 1080];
        for b in &t {
            assert_eq!(b[2] - b[0], 320.0);
            for y in b[1] as usize..(b[3] as usize).min(1080) {
                for x in b[0] as usize..(b[2] as usize).min(1920) {
                    cover[y * 1920 + x] = true;
                }
            }
        }
        assert!(cover.iter().all(|&c| c));
    }

    #[test]
    fn interior_tile_edges_drop_their_boxes() {
        let d = vec![
            [100.0, 100.0, 200.0, 200.0, 0.9, 0.0],
            [318.0, 10.0, 330.0, 50.0, 0.9, 0.0],
            [10.0, 10.0, 50.0, 50.0, 0.9, 0.0],
        ];
        let out = edge_filter(d, [0.0, 0.0, 320.0, 320.0], 1920.0, 1080.0);
        assert_eq!(
            out.iter().map(|r| r[0]).collect::<Vec<_>>(),
            vec![100.0, 10.0]
        );
        let d2 = vec![
            [1700.0, 100.0, 1919.0, 200.0, 0.9, 0.0],
            [1600.0, 100.0, 1650.0, 200.0, 0.9, 0.0],
        ];
        let out = edge_filter(d2, [1600.0, 0.0, 1920.0, 320.0], 1920.0, 1080.0);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0][0], 1700.0);
    }
}

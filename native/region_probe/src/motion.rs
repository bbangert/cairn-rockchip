//! Frigate's ImprovedMotionDetector (frigate/motion/improved_motion.py, dev
//! @ 3ecd17e) as the prototype's `motion.py` runs it, on a luma image already
//! at the detector's size: on the board that is one RGA blit of the decoded
//! Y plane. The OpenCV and numpy steps are reproduced with their rounding:
//! numpy's percentile lerp, the separable 3-tap filter's fused
//! multiply-add, `convertScaleAbs`'s round-half-even, and `findContours`'
//! outer borders in its (reverse raster) order.

use crate::geometry::Bx;

const THRESHOLD: u8 = 30;
const CONTOUR_AREA: f64 = 10.0;
pub const FRAME_HEIGHT: usize = 100;
const FRAME_ALPHA: f32 = 0.01;
const CALIBRATING_ALPHA: f32 = 0.2;
const LIGHTNING: f64 = 0.8;
const CONTRAST_FRAMES: usize = 50;

pub struct MotionDetector {
    pub h: usize,
    pub w: usize,
    resize_factor: f64,
    avg: Vec<f32>,
    motion_frame_count: u32,
    pub calibrating: bool,
    contrast: [[u8; 2]; CONTRAST_FRAMES],
    ci: usize,
    warm: bool,
    first: bool,
    /// numpy's `(k / k.sum()).astype(float32)` of `exp(-x²/2)` at -1, 0, 1.
    kernel: (f32, f32),
}

/// `(h, w)` of the detector's image for a frame of `frame`'s `(h, w)`.
pub fn size_for(frame: (usize, usize)) -> (usize, usize) {
    (FRAME_HEIGHT, FRAME_HEIGHT * frame.1 / frame.0)
}

impl MotionDetector {
    /// `warm` seeds the background with the first frame and starts
    /// calibrated; cold is a freshly started Frigate.
    pub fn new(frame: (usize, usize), warm: bool) -> Self {
        let (h, w) = size_for(frame);
        let side = (-0.5f64).exp();
        let sum = 1.0 + 2.0 * side;
        Self {
            h,
            w,
            resize_factor: frame.0 as f64 / FRAME_HEIGHT as f64,
            avg: vec![0.0; h * w],
            motion_frame_count: 0,
            calibrating: true,
            contrast: [[0, 255]; CONTRAST_FRAMES],
            ci: 0,
            warm,
            first: true,
            kernel: ((1.0 / sum) as f32, (side / sum) as f32),
        }
    }

    fn prep(&mut self, luma: &[u8]) -> Vec<u8> {
        let mut r = luma.to_vec();
        let lo = percentile_u8(&r, 4.0);
        let hi = percentile_u8(&r, 96.0);
        if lo < hi {
            self.contrast[self.ci] = [lo, hi];
            self.ci = (self.ci + 1) % CONTRAST_FRAMES;
            let n = CONTRAST_FRAMES as f64;
            let amin = self.contrast.iter().map(|c| f64::from(c[0])).sum::<f64>() / n;
            let amax = self.contrast.iter().map(|c| f64::from(c[1])).sum::<f64>() / n;
            for v in &mut r {
                let c = f64::from(*v).clamp(amin, amax);
                *v = ((c - amin) / (amax - amin) * 255.0) as u8;
            }
        }
        let (w, h) = (self.w, self.h);
        let (kc, ks) = self.kernel;
        // BORDER_REFLECT repeats the edge pixel.
        let at = |i: isize, n: usize| i.clamp(0, n as isize - 1) as usize;
        let mut rows = vec![0f32; w * h];
        for y in 0..h {
            let line = &r[y * w..(y + 1) * w];
            for x in 0..w {
                let side =
                    f32::from(line[at(x as isize - 1, w)]) + f32::from(line[at(x as isize + 1, w)]);
                rows[y * w + x] = side.mul_add(ks, f32::from(line[x]) * kc);
            }
        }
        let mut out = vec![0u8; w * h];
        for y in 0..h {
            let (up, down) = (at(y as isize - 1, h), at(y as isize + 1, h));
            for x in 0..w {
                let side = rows[up * w + x] + rows[down * w + x];
                let v = side.mul_add(ks, rows[y * w + x] * kc);
                out[y * w + x] = v.round_ties_even().clamp(0.0, 255.0) as u8;
            }
        }
        out
    }

    /// Motion boxes in full-frame pixels. While [`Self::calibrating`] is set
    /// the caller ignores them.
    pub fn detect(&mut self, luma: &[u8]) -> Vec<Bx> {
        let r = self.prep(luma);
        if self.first && self.warm {
            self.avg = r.iter().map(|&v| f32::from(v)).collect();
            self.calibrating = false;
        }
        self.first = false;
        let (w, h) = (self.w, self.h);
        let th: Vec<bool> = r
            .iter()
            .zip(&self.avg)
            .map(|(&v, &a)| v.abs_diff(a.abs().round_ties_even().min(255.0) as u8) > THRESHOLD)
            .collect();
        // The 3x3 rectangle as a row pass then a column pass: the same max.
        let mut rows = vec![false; w * h];
        for y in 0..h {
            let line = &th[y * w..(y + 1) * w];
            for x in 0..w {
                rows[y * w + x] = line[x.saturating_sub(1)..(x + 2).min(w)].contains(&true);
            }
        }
        let mut dilated = vec![false; w * h];
        for y in 0..h {
            let (up, down) = (y.saturating_sub(1), (y + 1).min(h - 1));
            for x in 0..w {
                dilated[y * w + x] = rows[up * w + x] || rows[y * w + x] || rows[down * w + x];
            }
        }
        let f = self.resize_factor;
        let mut boxes = Vec::new();
        let mut total = 0.0;
        for c in external_contours(&dilated, w, h) {
            total += c.area;
            if c.area > CONTOUR_AREA {
                let [x0, y0, x1, y1] = c.bbox.map(|v| v as f64);
                boxes.push([
                    (x0 * f).trunc(),
                    (y0 * f).trunc(),
                    (x1 * f).trunc(),
                    (y1 * f).trunc(),
                ]);
            }
        }
        let pct = total / (w * h) as f64;
        if pct < 0.05 && boxes.len() <= 4 {
            self.calibrating = false;
        }
        if self.calibrating || pct > LIGHTNING {
            self.calibrating = true;
        }
        let accumulate = if boxes.is_empty() {
            self.motion_frame_count = 0;
            true
        } else {
            self.motion_frame_count += 1;
            self.motion_frame_count >= 10
        };
        if accumulate {
            let a = if self.calibrating {
                CALIBRATING_ALPHA
            } else {
                FRAME_ALPHA
            };
            let beta = 1.0 - a;
            for (avg, &v) in self.avg.iter_mut().zip(&r) {
                *avg = avg.mul_add(beta, f32::from(v) * a);
            }
        }
        boxes
    }
}

/// `np.percentile(r, q).astype(uint8)`: linear between the two ranks around
/// `q / 100 * (n - 1)`, with numpy's two-sided lerp, then truncated.
fn percentile_u8(r: &[u8], q: f64) -> u8 {
    let mut hist = [0usize; 256];
    for &v in r {
        hist[v as usize] += 1;
    }
    let rank = |k: usize| {
        let mut seen = 0;
        for (v, &n) in hist.iter().enumerate() {
            seen += n;
            if seen > k {
                return v as f64;
            }
        }
        255.0
    };
    let index = q / 100.0 * (r.len() - 1) as f64;
    let below = index.floor();
    let t = index - below;
    let (a, b) = (
        rank(below as usize),
        rank((below as usize + 1).min(r.len() - 1)),
    );
    let d = b - a;
    let v = if t >= 0.5 {
        b - d * (1.0 - t)
    } else {
        a + d * t
    };
    v as u8
}

#[derive(Debug, Clone, PartialEq)]
pub struct Contour {
    /// `boundingRect` as x0, y0, x1, y1 (exclusive).
    pub bbox: [usize; 4],
    /// `contourArea` of the traced border.
    pub area: f64,
}

/// Chain-code neighbours, counter-clockwise from east, as (dy, dx).
const DIRS: [(isize, isize); 8] = [
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
    (1, 0),
    (1, 1),
];

/// `findContours(RETR_EXTERNAL)`: the outer border of each 8-connected
/// component that the frame's own background (4-connected, the image's edge
/// counting as background) touches, so components inside another's hole are
/// left out. Each border is traced by Suzuki and Abe's procedure; OpenCV
/// returns them in reverse raster order of their first pixel.
pub fn external_contours(img: &[bool], w: usize, h: usize) -> Vec<Contour> {
    // Most frames hold no motion: no flood of the background for them.
    if !img.contains(&true) {
        return Vec::new();
    }
    let px = |y: isize, x: isize| {
        y >= 0 && x >= 0 && (y as usize) < h && (x as usize) < w && img[y as usize * w + x as usize]
    };
    let mut outside = vec![false; w * h];
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            if (y == 0 || x == 0 || y == h - 1 || x == w - 1) && !img[y * w + x] {
                outside[y * w + x] = true;
                stack.push((y, x));
            }
        }
    }
    while let Some((y, x)) = stack.pop() {
        for (dy, dx) in [(0, 1), (0, -1), (1, 0), (-1, 0)] {
            let (yy, xx) = (y as isize + dy, x as isize + dx);
            if yy < 0 || xx < 0 || yy as usize >= h || xx as usize >= w {
                continue;
            }
            let i = yy as usize * w + xx as usize;
            if !img[i] && !outside[i] {
                outside[i] = true;
                stack.push((yy as usize, xx as usize));
            }
        }
    }
    let mut label = vec![false; w * h];
    let mut found = Vec::new();
    for y in 0..h {
        for x in 0..w {
            if !img[y * w + x] || label[y * w + x] {
                continue;
            }
            // One component: its bounding box and whether it meets the outside.
            let (mut bbox, mut external) = ([x, y, x + 1, y + 1], false);
            label[y * w + x] = true;
            stack.push((y, x));
            while let Some((cy, cx)) = stack.pop() {
                bbox = [
                    bbox[0].min(cx),
                    bbox[1].min(cy),
                    bbox[2].max(cx + 1),
                    bbox[3].max(cy + 1),
                ];
                for (dy, dx) in DIRS {
                    let (yy, xx) = (cy as isize + dy, cx as isize + dx);
                    let on_image = yy >= 0 && xx >= 0 && (yy as usize) < h && (xx as usize) < w;
                    if !on_image {
                        external |= dy == 0 || dx == 0;
                        continue;
                    }
                    let i = yy as usize * w + xx as usize;
                    if img[i] && !label[i] {
                        label[i] = true;
                        stack.push((yy as usize, xx as usize));
                    } else if !img[i] && (dy == 0 || dx == 0) {
                        external |= outside[i];
                    }
                }
            }
            if external {
                let area = border_area(&px, y as isize, x as isize);
                found.push(Contour { bbox, area });
            }
        }
    }
    found.reverse();
    found
}

/// Suzuki and Abe's outer-border following from the component's raster-first
/// pixel (whose west neighbour is background), and the shoelace area of the
/// pixel centres it visits.
fn border_area(px: &impl Fn(isize, isize) -> bool, y: isize, x: isize) -> f64 {
    let step = |p: (isize, isize), d: usize| (p.0 + DIRS[d].0, p.1 + DIRS[d].1);
    let start = (y, x);
    // 3.1: clockwise from the west for the first foreground neighbour.
    let Some(d1) = (0..8).map(|k| (4 + 8 - k) % 8).find(|&d| {
        let q = step(start, d);
        px(q.0, q.1)
    }) else {
        return 0.0;
    };
    let first = step(start, d1);
    let (mut prev, mut cur) = (first, start);
    let mut points = vec![start];
    loop {
        // 3.3: counter-clockwise from the one after the previous pixel.
        let back = DIRS
            .iter()
            .position(|&(dy, dx)| (cur.0 + dy, cur.1 + dx) == prev)
            .unwrap_or(0);
        let next = (1..=8)
            .map(|k| step(cur, (back + k) % 8))
            .find(|q| px(q.0, q.1))
            .unwrap_or(cur);
        if next == start && cur == first {
            break;
        }
        prev = cur;
        cur = next;
        points.push(cur);
    }
    let n = points.len();
    let twice: f64 = (0..n)
        .map(|i| {
            let (a, b) = (points[i], points[(i + 1) % n]);
            (a.1 * b.0 - b.1 * a.0) as f64
        })
        .sum();
    twice.abs() / 2.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(w: usize, h: usize, rects: &[[usize; 4]], holes: &[[usize; 4]]) -> Vec<bool> {
        let mut img = vec![false; w * h];
        for (set, list) in [(true, rects), (false, holes)] {
            for &[x0, y0, x1, y1] in list {
                for y in y0..y1 {
                    for x in x0..x1 {
                        img[y * w + x] = set;
                    }
                }
            }
        }
        img
    }

    /// What `cv2.findContours` / `boundingRect` / `contourArea` printed for
    /// this image on the host (OpenCV 4.11 and 5.1 agree).
    #[test]
    fn contours_match_opencv() {
        let (w, h) = (177, 100);
        let mut img = image(
            w,
            h,
            &[
                [100, 5, 110, 10],
                [5, 20, 15, 30],
                [50, 60, 60, 70],
                [150, 60, 152, 62],
                [120, 40, 140, 56],
            ],
            &[[123, 43, 137, 53]],
        );
        for y in 46..49 {
            for x in 128..131 {
                img[y * w + x] = true;
            }
        }
        let got: Vec<_> = external_contours(&img, w, h)
            .into_iter()
            .map(|c| (c.bbox, c.area))
            .collect();
        let want = vec![
            ([150, 60, 152, 62], 1.0),
            ([50, 60, 60, 70], 81.0),
            ([120, 40, 140, 56], 285.0),
            ([5, 20, 15, 30], 81.0),
            ([100, 5, 110, 10], 36.0),
        ];
        assert_eq!(got, want);
    }

    #[test]
    fn a_single_pixel_and_a_line_have_no_area() {
        let img = image(10, 10, &[[2, 2, 3, 3], [5, 1, 6, 8]], &[]);
        let got: Vec<f64> = external_contours(&img, 10, 10)
            .iter()
            .map(|c| c.area)
            .collect();
        assert_eq!(got, vec![0.0, 0.0]);
    }

    #[test]
    fn percentile_is_numpys() {
        let r: Vec<u8> = (0..=255u8).chain(0..=99).collect();
        // numpy.percentile(r, 4) = 7.0, (r, 96) = 240.8 → uint8 7, 240.
        assert_eq!((percentile_u8(&r, 4.0), percentile_u8(&r, 96.0)), (7, 240));
    }
}

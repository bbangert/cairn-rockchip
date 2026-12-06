//! The port against the Python prototype's own outputs (`tests/fixtures/`,
//! written by `tests/gen_golden.py`): the motion detector on a synthetic
//! luma sequence, `findContours` on random images, and the replay of the
//! pipeline on mot17-09 with the motion boxes and card rows the prototype
//! saw, where every record must come out identical.

use serde_json::Value;

use crate::geometry::{letterbox_scale, Row};
use crate::motion::{external_contours, MotionDetector};
use crate::pipeline::{Config, Mapping, Mode, Pipeline};
use crate::startup::Startup;

fn fixture(name: &str) -> Value {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn h32(k: i64, x: i64, y: i64) -> i64 {
    ((k * 73856093) ^ (x * 19349663) ^ (y * 83492791)) & 0xFFFF_FFFF
}

/// `gen_golden.py`'s `synthetic(k)`.
fn synthetic(k: i64) -> Vec<u8> {
    let mut img = Vec::with_capacity(100 * 177);
    for y in 0..100 {
        for x in 0..177 {
            let mut v = 40 + (x * 7 + y * 13) % 60 + (h32(k, x, y) >> 7) % 5 - 2;
            if (20..45).contains(&y) && (10 + 3 * k..22 + 3 * k).contains(&x) {
                v = 210;
            }
            let ring = (60..80).contains(&y) && (120..150).contains(&x);
            let hole = (64..76).contains(&y) && (124..146).contains(&x);
            if k >= 15 && ring && !hole {
                v = 200;
            }
            if k >= 15 && (68..72).contains(&y) && (133..137).contains(&x) {
                v = 220;
            }
            if k >= 25 && h32(k / 4, x / 6, y / 6) % 97 == 0 {
                v = 230;
            }
            if k >= 30 {
                v = v * 3 / 4 + 20;
            }
            if k == 40 {
                v += 90;
            }
            img.push(v.clamp(0, 255) as u8);
        }
    }
    img
}

fn ints(v: &Value) -> Vec<i64> {
    v.as_array()
        .map(|a| {
            a.iter()
                .filter_map(Value::as_f64)
                .map(|f| f as i64)
                .collect()
        })
        .unwrap_or_default()
}

#[test]
fn motion_matches_the_prototype_warm_and_cold() {
    let golden = fixture("motion.json");
    for (name, warm) in [("warm", true), ("cold", false)] {
        let mut md = MotionDetector::new((1080, 1920), warm);
        for (k, want) in golden[name].as_array().into_iter().flatten().enumerate() {
            let boxes: Vec<Vec<i64>> = md
                .detect(&synthetic(k as i64))
                .iter()
                .map(|b| b.iter().map(|&v| v as i64).collect())
                .collect();
            let expected: Vec<Vec<i64>> = want["boxes"]
                .as_array()
                .into_iter()
                .flatten()
                .map(ints)
                .collect();
            assert_eq!(boxes, expected, "{name} frame {k} boxes");
            assert_eq!(
                Value::from(md.calibrating),
                want["calibrating"],
                "{name} frame {k}"
            );
        }
    }
}

#[test]
fn contours_match_opencv_on_random_images() {
    let golden = fixture("motion.json");
    for (i, want) in golden["contours"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        let (w, h) = (40, 30);
        let img: Vec<bool> = (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| {
                h32(i as i64 + 1000, x / 2, y / 2) % 7 == 0 || h32(i as i64 + 2000, x, y) % 23 == 0
            })
            .collect();
        let got: Vec<Vec<f64>> = external_contours(&img, w as usize, h as usize)
            .iter()
            .map(|c| {
                let [x0, y0, x1, y1] = c.bbox.map(|v| v as f64);
                vec![x0, y0, x1 - x0, y1 - y0, c.area]
            })
            .collect();
        let expected: Vec<Vec<f64>> = want
            .as_array()
            .into_iter()
            .flatten()
            .map(|c| {
                c.as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_f64)
                    .collect()
            })
            .collect();
        assert_eq!(got, expected, "image {i}");
    }
}

fn rows(v: &Value) -> Vec<Row> {
    v.as_array()
        .into_iter()
        .flatten()
        .map(|r| {
            let f: Vec<f32> = r
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_f64)
                .map(|v| v as f32)
                .collect();
            std::array::from_fn(|i| f[i])
        })
        .collect()
}

fn replay(name: &str) {
    let golden = fixture(name);
    let mode = match golden["mode"].as_str() {
        Some("hybrid") => Mode::Hybrid,
        Some("fullframe") => Mode::Fullframe,
        _ => Mode::Frigate,
    };
    let startup = match golden["startup"].as_str() {
        Some("none") => Startup::None,
        Some("tiles") => Startup::Tiles,
        _ => Startup::Full,
    };
    let mut cfg = Config::new(mode, startup, golden["cap"].as_u64().unwrap_or(12) as usize);
    cfg.full_size = 640;
    cfg.warm_motion = golden["warm"] == true;
    let mut pl = Pipeline::new((1080, 1920), cfg);
    let frames = golden["frames"].as_array().cloned().unwrap_or_default();
    assert!(!frames.is_empty(), "{name} has no frames");
    for (k, f) in frames.iter().enumerate() {
        let motion: Vec<[f64; 4]> = f["motion"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|b| {
                let v = ints(b);
                [v[0], v[1], v[2], v[3]].map(|x| x as f64)
            })
            .collect();
        let plan = pl.plan(&motion, f["calibrating"] == true);
        let full = (!f["full_rows"].is_null()).then(|| {
            let m = Mapping {
                scale: letterbox_scale(1920.0, 1080.0, 640.0),
                x0: 0.0,
                y0: 0.0,
            };
            (rows(&f["full_rows"]), m)
        });
        let fed = f["region_rows"].as_array().cloned().unwrap_or_default();
        assert_eq!(
            fed.len(),
            plan.regions.len(),
            "{name} frame {k}: region count"
        );
        let regions = plan
            .regions
            .iter()
            .zip(&fed)
            .map(|((r, _), v)| (rows(v), Mapping::region(*r, 320)))
            .collect();
        let want = &f["record"];
        let mut got = pl.finish(plan, full, regions, want["t"].as_f64().unwrap_or(0.0));
        // The prototype's record has no class names: they are this tool's.
        for t in got["tracked"].as_array_mut().into_iter().flatten() {
            if let Some(o) = t.as_object_mut() {
                assert_eq!(
                    o.remove("label"),
                    Some(crate::coco::name(o["cls"].as_i64().unwrap_or(-1) as i32).into())
                );
                assert_eq!(o.remove("class_id"), Some(o["cls"].clone()));
            }
        }
        for d in got["detections"].as_array_mut().into_iter().flatten() {
            if let Some(a) = d.as_array_mut() {
                assert_eq!(
                    a.pop(),
                    Some(crate::coco::name(a[5].as_i64().unwrap_or(-1) as i32).into())
                );
            }
        }
        for key in want
            .as_object()
            .map(|o| o.keys().cloned().collect::<Vec<_>>())
            .unwrap_or_default()
        {
            assert_eq!(got[&key], want[&key], "{name} frame {k}: {key}");
        }
    }
}

#[test]
fn the_frigate_replay_matches_the_prototype() {
    replay("replay-frigate.json");
}

#[test]
fn the_hybrid_replay_matches_the_prototype() {
    replay("replay-hybrid.json");
}

#[test]
fn the_tiles_cold_capped_replay_matches_the_prototype() {
    replay("replay-tiles-cold-cap6.json");
}

/// The prototype's detector on real luma (`small_luma` of decoded frames),
/// which is too large to keep here: `REGION_PROBE_REAL_LUMA` names a
/// directory of `luma.bin` (100 x 177 frames back to back) and `boxes.json`
/// (per frame: boxes, calibrating, reset at a new clip).
#[test]
#[ignore = "needs REGION_PROBE_REAL_LUMA"]
fn motion_matches_the_prototype_on_real_frames() {
    let dir = std::env::var("REGION_PROBE_REAL_LUMA").expect("REGION_PROBE_REAL_LUMA");
    let luma = std::fs::read(format!("{dir}/luma.bin")).expect("luma.bin");
    let text = std::fs::read_to_string(format!("{dir}/boxes.json")).expect("boxes.json");
    let want: Value = serde_json::from_str(&text).expect("boxes.json");
    let mut md = MotionDetector::new((1080, 1920), true);
    for (k, (f, frame)) in want
        .as_array()
        .into_iter()
        .flatten()
        .zip(luma.chunks(100 * 177))
        .enumerate()
    {
        if f["reset"] == true {
            md = MotionDetector::new((1080, 1920), true);
        }
        let got: Vec<Vec<i64>> = md
            .detect(frame)
            .iter()
            .map(|b| b.iter().map(|&v| v as i64).collect())
            .collect();
        let expected: Vec<Vec<i64>> = f["boxes"]
            .as_array()
            .into_iter()
            .flatten()
            .map(ints)
            .collect();
        assert_eq!(got, expected, "frame {k}");
        assert_eq!(Value::from(md.calibrating), f["calibrating"], "frame {k}");
    }
}

/// Time per frame of the detector on the real luma (release: `cargo test
/// --release -- --ignored motion_speed --nocapture`).
#[test]
#[ignore = "needs REGION_PROBE_REAL_LUMA"]
fn motion_speed() {
    let dir = std::env::var("REGION_PROBE_REAL_LUMA").expect("REGION_PROBE_REAL_LUMA");
    let luma = std::fs::read(format!("{dir}/luma.bin")).expect("luma.bin");
    let mut md = MotionDetector::new((1080, 1920), true);
    let t = std::time::Instant::now();
    let frames: Vec<&[u8]> = luma.chunks(100 * 177).collect();
    for f in &frames {
        md.detect(f);
    }
    println!(
        "{:.3} ms per frame",
        t.elapsed().as_secs_f64() * 1e3 / frames.len() as f64
    );
}

/// RF-DETR nano's float ONNX outputs on two COCO images
/// (`tests/gen_rfdetr.py`) through the decode: the rows of the verified
/// Python post-processing.
#[test]
fn rfdetr_decode_matches_the_verified_post_processing() {
    let golden = fixture("rfdetr.json");
    let images = golden["images"].as_object().cloned().unwrap_or_default();
    assert_eq!(images.len(), 2);
    for (id, want) in images {
        let path = format!(
            "{}/tests/fixtures/rfdetr-{id}.bin",
            env!("CARGO_MANIFEST_DIR")
        );
        let raw = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let v: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let (boxes, logits) = v.split_at(300 * 4);
        let got = crate::heads::rfdetr(boxes, logits, 91, 384.0, 0.25);
        let want = rows(&want);
        assert_eq!(got.len(), want.len(), "image {id}");
        for (g, w) in got.iter().zip(&want) {
            assert!((g[0] - w[0]).abs() < 1e-6, "image {id}: {g:?} vs {w:?}");
            assert_eq!(g[1..], w[1..], "image {id}");
        }
    }
}

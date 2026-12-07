//! The prototype's `tests.py` cases for the selector and the pipeline, on a
//! synthetic scene of white boxes on black: its luma at the motion size is
//! what `small_luma` makes of it (nearest neighbour, BT.601 Y 235 and 16),
//! and the fake detector reports each box a crop sees, as `blob_script`
//! does on the pixels.

use super::*;
use crate::geometry::letterbox_scale;
use crate::motion::size_for;

const SHAPE: (usize, usize) = (1080, 1920);

struct Scene(Vec<Bx>);

impl Scene {
    fn luma(&self) -> Vec<u8> {
        let (h, w) = size_for(SHAPE);
        let (sy, sx) = (SHAPE.0 as f64 / h as f64, SHAPE.1 as f64 / w as f64);
        let mut out = vec![16u8; h * w];
        for y in 0..h {
            for x in 0..w {
                let (fy, fx) = ((y as f64 * sy).floor(), (x as f64 * sx).floor());
                if self
                    .0
                    .iter()
                    .any(|b| fx >= b[0] && fx < b[2] && fy >= b[1] && fy < b[3])
                {
                    out[y * w + x] = 235;
                }
            }
        }
        out
    }

    /// One person row per box the crop sees, in model pixels.
    fn rows(&self, m: Mapping, size: f64) -> Vec<Row> {
        self.0
            .iter()
            .filter_map(|b| {
                let p = |v: f64, o: f64| ((v - o) * m.scale).clamp(0.0, size);
                let (x0, y0) = (p(b[0], m.x0).floor(), p(b[1], m.y0).floor());
                let (x1, y1) = (p(b[2], m.x0).ceil(), p(b[3], m.y0).ceil());
                (x1 > x0 && y1 > y0)
                    .then_some([0.9, 0.0, x0 as f32, y0 as f32, x1 as f32, y1 as f32])
            })
            .collect()
    }
}

fn step(pl: &mut Pipeline, scene: &Scene) -> Value {
    let (motion, calibrating) = if pl.wants_motion() {
        pl.motion(&scene.luma())
    } else {
        (Vec::new(), false)
    };
    let plan = pl.plan(&motion, calibrating);
    let (h, w) = (SHAPE.0 as f64, SHAPE.1 as f64);
    let full = plan.full.map(|_| {
        let size = pl.cfg.full_size as f64;
        let m = Mapping {
            scale: letterbox_scale(w, h, size),
            x0: 0.0,
            y0: 0.0,
        };
        (scene.rows(m, size), m)
    });
    let size = pl.cfg.region_size;
    let regions = plan
        .regions
        .iter()
        .map(|(r, _)| {
            let m = Mapping::region(*r, size);
            (scene.rows(m, size as f64), m)
        })
        .collect();
    pl.finish(plan, full, regions, 0.0)
}

fn pipeline(mode: Mode, startup: Startup, cap: usize) -> Pipeline {
    Pipeline::new(SHAPE, Config::new(mode, startup, cap))
}

fn present(rec: &Value) -> bool {
    rec["tracked"]
        .as_array()
        .is_some_and(|t| t.iter().any(|o| o["present"] == true))
}

#[test]
fn more_regions_than_the_cap_become_one_full_frame_pass() {
    let blobs = Scene(
        (0..6)
            .map(|i| {
                let x = 100.0 + 300.0 * i as f64;
                [x, 200.0, x + 60.0, 300.0]
            })
            .collect(),
    );
    let mut pl = pipeline(Mode::Frigate, Startup::None, 3);
    step(&mut pl, &Scene(vec![]));
    let rec = step(&mut pl, &blobs);
    assert_eq!(
        (rec["overflow"].clone(), rec["wanted_regions"].clone()),
        (json!(true), json!(6))
    );
    assert_eq!(
        (rec["n_region_passes"].clone(), rec["n_full_passes"].clone()),
        (json!(0), json!(1))
    );
    assert_eq!(rec["regions"]["fullframe-overflow"], 1);
    let mut pl = pipeline(Mode::Frigate, Startup::None, 12);
    step(&mut pl, &Scene(vec![]));
    let rec = step(&mut pl, &blobs);
    assert_eq!(
        (rec["overflow"].clone(), rec["n_region_passes"].clone()),
        (json!(false), json!(6))
    );
}

#[test]
fn startup_modes_plan_their_passes() {
    let empty = Scene(vec![]);
    let rec = step(&mut pipeline(Mode::Frigate, Startup::Full, 12), &empty);
    assert_eq!(
        (
            rec["regions"]["startup"].clone(),
            rec["n_full_passes"].clone()
        ),
        (json!(1), json!(1))
    );
    let rec = step(&mut pipeline(Mode::Frigate, Startup::None, 12), &empty);
    assert_eq!(
        (rec["n_full_passes"].clone(), rec["n_region_passes"].clone()),
        (json!(0), json!(0))
    );
    let rec = step(&mut pipeline(Mode::Frigate, Startup::Tiles, 12), &empty);
    assert_eq!(rec["n_region_passes"], tiles(1920.0, 1080.0, 320.0).len());
    let rec = step(&mut pipeline(Mode::Fullframe, Startup::Full, 12), &empty);
    assert_eq!(
        (
            rec["regions"]["fullframe"].clone(),
            rec["n_region_passes"].clone()
        ),
        (json!(1), json!(0))
    );
}

#[test]
fn a_still_person_is_found_at_startup_then_carried_without_passes() {
    let person = Scene(vec![[900.0, 400.0, 960.0, 560.0]]);
    let mut pl = pipeline(Mode::Frigate, Startup::Full, 12);
    let recs: Vec<Value> = (0..160).map(|_| step(&mut pl, &person)).collect();
    assert!(
        recs[2..].iter().all(present),
        "tracked from the 3rd frame on"
    );
    let ids: std::collections::BTreeSet<_> = recs
        .iter()
        .flat_map(|r| r["tracked"].as_array().cloned().unwrap_or_default())
        .map(|o| o["id"].clone().to_string())
        .collect();
    assert_eq!(ids.len(), 1);
    let first = recs
        .iter()
        .position(|r| {
            r["tracked"]
                .as_array()
                .is_some_and(|t| t.iter().any(|o| o["stationary"] == true))
        })
        .expect("becomes stationary");
    assert!(first <= 60, "{first}");
    let after = &recs[first + 1..];
    let checks: Vec<_> = after
        .iter()
        .filter(|r| r["recheck_frame"] == true)
        .collect();
    assert!(!checks.is_empty() && checks.iter().all(|r| r["regions"]["recheck"] == 1));
    let zero: Vec<_> = after
        .iter()
        .filter(|r| r["n_region_passes"] == 0 && r["n_full_passes"] == 0)
        .collect();
    assert_eq!(zero.len(), after.len() - checks.len());
    for r in zero {
        let t = r["tracked"].as_array().cloned().unwrap_or_default();
        assert!(t
            .iter()
            .all(|o| o["carried"] == true && o["present"] == true));
    }
    let mut pl = pipeline(Mode::Frigate, Startup::None, 12);
    let recs: Vec<Value> = (0..20).map(|_| step(&mut pl, &person)).collect();
    assert!(recs
        .iter()
        .all(|r| r["tracked"] == json!([]) && r["n_region_passes"] == 0));
}

#[test]
fn a_walking_object_is_found_by_motion_then_followed_by_object_regions() {
    let mut pl = pipeline(Mode::Frigate, Startup::None, 12);
    for k in 0..30 {
        let x = 300.0 + 20.0 * k as f64;
        let rec = step(&mut pl, &Scene(vec![[x, 500.0, x + 60.0, 660.0]]));
        if k < 4 {
            continue;
        }
        let dets = rec["detections"].as_array().cloned().unwrap_or_default();
        let d = dets.iter().find(|d| d[6] == "det").expect("a detection");
        let (dx, dy) = (d[0].as_f64().unwrap_or(-1.0), d[1].as_f64().unwrap_or(-1.0));
        assert!(
            (dx - x).abs() <= 3.0 && (dy - 500.0).abs() <= 3.0,
            "{x} {d}"
        );
        assert!(present(&rec));
        assert!(rec["regions"]["object"].as_u64().is_some_and(|n| n >= 1));
    }
}

/// `tests.py`'s selector cases, on a tracker driven into the same state.
#[test]
fn stationary_objects_are_seeded_until_motion_touches_them() {
    let shape = (1080.0, 1920.0);
    let mut tr = Tracker::new(shape, 2, 25, 50);
    let (moving, still) = ([100.0, 100.0, 150.0, 250.0], [1000.0, 600.0, 1100.0, 800.0]);
    let det = |bx: Bx| Det {
        label: 0,
        score: 0.9,
        bx,
        area: 0.0,
        region: None,
        source: Source::Det,
    };
    for f in 0..60 {
        tr.update(&[det(moving), det(still)], f);
    }
    tr.tracks[0].motionless = 0;
    tr.untracked = vec![[1500.0, 100.0, 1550.0, 200.0]];
    let mut sel = RegionSelector::new(shape, 320, 50, 50);
    let s = sel.select(&tr, &[[1200.0, 900.0, 1260.0, 960.0]], false);
    assert_eq!(s.seeds.len(), 1);
    assert_eq!(s.seeds[0].bx, still);
    let mut kinds: Vec<_> = s.regions.iter().map(|(_, k)| k.name()).collect();
    kinds.sort_unstable();
    assert_eq!(kinds, ["motion", "object", "object"]);
    let s = sel.select(&tr, &[[1050.0, 650.0, 1080.0, 700.0]], false);
    assert!(s.seeds.is_empty() && s.regions.iter().any(|(_, k)| *k == Kind::Recheck));
    let s = sel.select(&tr, &[[1050.0, 650.0, 1080.0, 700.0]], true);
    assert!(s.regions.iter().all(|(_, k)| *k != Kind::Motion) && s.seeds.len() == 1);
}

#[test]
fn every_fiftieth_frame_is_a_recheck() {
    let mut sel = RegionSelector::new((1080.0, 1920.0), 320, 50, 50);
    let tr = Tracker::new((1080.0, 1920.0), 2, 25, 50);
    let rechecks: Vec<usize> = (0..120)
        .filter(|_| sel.select(&tr, &[], false).recheck_frame)
        .collect();
    assert_eq!(rechecks, vec![50, 101]);
}

/// Cars parked and stationary in the tracker, as the evidence run had them.
fn parked(cars: &[(Bx, f64)]) -> Pipeline {
    let mut pl = pipeline(Mode::Frigate, Startup::None, 12);
    for k in 0..60 {
        let dets: Vec<Det> = cars
            .iter()
            .map(|&(bx, score)| Det {
                label: 2,
                score,
                bx,
                area: (bx[2] - bx[0]) * (bx[3] - bx[1]),
                region: None,
                source: Source::Det,
            })
            .collect();
        pl.tracker.update(&dets, k);
    }
    pl.k = 60;
    assert!(pl.tracker.tracked().all(|t| t.motionless >= 50));
    pl
}

/// A logged frame's regions and the box its object region's pass found.
type LoggedFrame = (Vec<(Bx, Kind)>, Option<(Bx, f32)>);

/// One logged frame: the object region's pass sees `det`, the motion ones
/// nothing; the stationary objects are seeded.
fn logged_frame(pl: &mut Pipeline, regions: &[(Bx, Kind)], det: Option<(Bx, f32)>) -> Value {
    let seeds: Vec<Track> = pl.tracker.tracked().cloned().collect();
    let plan = Plan {
        regions: regions.to_vec(),
        seeds,
        ..Plan::default()
    };
    let rows = regions
        .iter()
        .map(|&(r, kind)| {
            let m = Mapping::region(r, 320);
            let rows = match det {
                Some((b, score)) if kind == Kind::Object => {
                    let p = |v: f64, o: f64| ((v - o) * m.scale) as f32;
                    vec![[
                        score,
                        2.0,
                        p(b[0], r[0]),
                        p(b[1], r[1]),
                        p(b[2], r[0]),
                        p(b[3], r[1]),
                    ]]
                }
                _ => Vec::new(),
            };
            (rows, m)
        })
        .collect();
    pl.finish(plan, None, rows, 0.0)
}

fn dets_of(rec: &Value) -> Vec<String> {
    rec["detections"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|d| d[6].as_str().unwrap_or("").to_string())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// cam2-v9c.jsonl frames 347-352 (t = 69.4-70.4): the parked minivan and the
/// half-hidden white car are seeded; an object region over the van's right
/// half finds a partial box of the van. Seeded with its own area (as
/// Frigate seeds it) the van is the larger box and the partial one, 90 %
/// inside it, is consolidated away; seeded with area 0 it became track 15.
#[test]
fn a_partial_box_of_a_seeded_van_is_consolidated_into_it() {
    let van = [582.0, 78.0, 942.0, 225.0];
    let white = [631.0, 22.0, 718.0, 86.0];
    let mut pl = parked(&[(van, 0.8638), (white, 0.6377)]);
    let m = |b: [f64; 4]| (b, Kind::Motion);
    let o = |b: [f64; 4]| (b, Kind::Object);
    let frames: [LoggedFrame; 6] = [
        (
            vec![
                m([1314.0, 1.0, 1634.0, 321.0]),
                o([893.0, 0.0, 1213.0, 320.0]),
            ],
            Some(([892.0, 107.0, 965.0, 192.0], 0.6528)),
        ),
        (
            vec![
                o([768.0, 0.0, 1088.0, 320.0]),
                m([1323.0, 0.0, 1647.0, 324.0]),
            ],
            Some(([768.0, 84.0, 962.0, 210.0], 0.8828)),
        ),
        (
            vec![
                o([705.0, 0.0, 1025.0, 320.0]),
                m([1323.0, 0.0, 1647.0, 324.0]),
            ],
            Some(([704.0, 84.0, 963.0, 219.0], 0.8828)),
        ),
        (
            vec![
                o([659.0, 0.0, 1007.0, 348.0]),
                m([1330.0, 7.0, 1650.0, 327.0]),
            ],
            None,
        ),
        (
            vec![
                o([627.0, 0.0, 975.0, 348.0]),
                m([1318.0, 0.0, 1662.0, 344.0]),
            ],
            None,
        ),
        (
            vec![
                o([596.0, 0.0, 944.0, 348.0]),
                m([1298.0, 0.0, 1618.0, 320.0]),
            ],
            None,
        ),
    ];
    for (k, (regions, det)) in frames.into_iter().enumerate() {
        let rec = logged_frame(&mut pl, &regions, det);
        let dets = dets_of(&rec);
        if k == 0 {
            // 69.4: only 69 % of this box lies in the van; it stays.
            assert_eq!(dets, ["det", "seed"], "{rec}");
        } else {
            assert_eq!(dets, ["seed"], "frame {k}: {rec}");
        }
        let ids: Vec<u64> = pl.tracker.tracked().map(|t| t.id).collect();
        assert_eq!(ids.len(), 2, "frame {k}: {rec}");
    }
}

/// cam2-v9c.jsonl frames 383-386 (t = 76.6-77.2): the same with the van
/// alone, where the run made track 20.
#[test]
fn the_van_takes_its_partial_boxes_at_77_s() {
    let van = [585.0, 75.0, 962.0, 225.0];
    let mut pl = parked(&[(van, 0.8486)]);
    let m = |b: [f64; 4]| (b, Kind::Motion);
    let o = |b: [f64; 4]| (b, Kind::Object);
    let frames: [LoggedFrame; 4] = [
        (
            vec![
                m([1449.0, 142.0, 1769.0, 462.0]),
                o([893.0, 0.0, 1213.0, 320.0]),
            ],
            Some(([892.0, 111.0, 967.0, 193.0], 0.6792)),
        ),
        (
            vec![
                o([769.0, 0.0, 1089.0, 320.0]),
                m([1443.0, 142.0, 1763.0, 462.0]),
            ],
            Some(([768.0, 86.0, 964.0, 210.0], 0.8604)),
        ),
        (
            vec![
                o([706.0, 0.0, 1026.0, 320.0]),
                m([1449.0, 142.0, 1769.0, 462.0]),
            ],
            Some(([706.0, 86.0, 964.0, 217.0], 0.8369)),
        ),
        (
            vec![
                o([661.0, 0.0, 1009.0, 348.0]),
                m([1449.0, 142.0, 1769.0, 462.0]),
            ],
            None,
        ),
    ];
    for (k, (regions, det)) in frames.into_iter().enumerate() {
        let rec = logged_frame(&mut pl, &regions, det);
        assert_eq!(dets_of(&rec), ["seed"], "frame {k}: {rec}");
        assert_eq!(pl.tracker.tracked().count(), 1, "frame {k}: {rec}");
    }
}

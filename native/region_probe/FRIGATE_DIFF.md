# region-probe against Frigate (dev @ 3ecd17e)

Every behavioural difference between this crate's merge and tracker and Frigate's `video/detect.py`,
`util/object.py`, `track/norfair_tracker.py` and `track/tracked_object.py`, one per line. "Python" is the
prototype in `tools/rknn-export/work/regionpipe/regionpipe/`. The tracker items are Rust-only: the prototype's
default `tracker.py` keeps its simplified tracker, and `regionpipe/norfair_tracker.py` (`Pipeline(tracker="norfair")`,
`run.py --tracker norfair`) is the reference the golden replays are generated from.

## The tracker is built on norfair-rs 0.5.2

Decision: Frigate's `NorfairTracker` wrapper is ported as our own code (`src/tracker.rs`) on top of `norfair-rs`
pinned to `=0.5.2`, which supplies norfair's `Tracker`: greedy global-minimum matching under a distance threshold,
initialised objects matched before initialising ones, `OptimizedKalmanFilter` with Frigate's R and Q, the hit counter,
`initialization_delay`, `hit_counter_max`, `estimate`, `last_detection` and per-object `age`, `hit_counter` and data.

What was checked:

- crates.io has `norfair-rs` 0.5.2 (newest, 2026-09-27); its `.cargo_vcs_info.json` names commit `8be398c`, the
  GitHub HEAD tagged v0.5.2, and its `src/` is identical to that commit's.
- `LICENSE`: the BSD 3-Clause License text, "Copyright (c) 2022, Tryolabs (original norfair python library)" and
  "Copyright (c) 2025, Nathan Michlo (norfair-rs port)". `THIRD_PARTY_LICENSES.md` lists internal modules under their
  own licences: filterpy and motmetrics (MIT), numpy and scipy (BSD 3-Clause), imaging colours (MIT-CMU, Matplotlib,
  BSD 3-Clause).
- Tests against Python norfair: `tests/fixture_tests.rs` replays six JSON fixtures written by Python norfair
  (`examples/benchmark/generate_fixtures.py`; IoU and Euclidean distances, initialization delays 0, 2 and 3, one
  with re-ID), and `python/tests/` compares its Python binding with norfair. Read, not run.
- It builds for `aarch64-unknown-linux-gnu` with `cargo +1.100.0` (default features: nalgebra 0.35, smallvec,
  thiserror, configparser; no build script). The board binary now also links `libm.so.6`.
- Ours against Frigate: the three golden replays (`tests/fixtures/replay-*.json`, 158 frames of mot17-09 with up to
  32 tracks) are generated with Frigate's wrapper logic on the Python norfair 2.3.0 library and every per-frame
  record (regions, detections, tracked objects with ids, boxes, stationary, false_positive, computed_score) matches.
  Changing the distance threshold or R breaks all three.

Where norfair-rs falls short of what Frigate uses, and what we do about it:

- No custom distance function without its `python` feature: `frigate_distance` goes in as a `ScalarDistance`
  (a plain `fn(&Detection, &TrackedObject) -> f64`) inside the `Frobenius` variant, whose dispatch only calls it.
- `past_detections` keeps the last N; Python keeps N spread over the object's life
  (`_conditionally_add_to_past_detections`), and Frigate's registration reads them (score history, position and
  stationary history). We keep them ourselves (`Tracker::mirror`) and set the crate's length to 0. A host test
  (`registration_takes_pythons_past_detections`) has the sequence where the two differ, with Python's answer.
- Its distance matrix is `f64`; Python norfair's is `float32`: `frigate_distance` rounds to `f32`.
- Unused by Frigate's static setup, so not compensated: a new object with `initialization_delay` 0 starts
  initialising instead of initialised; `point_hit_counter` grows by `period` (Python `2 * period`) and is clamped
  at 0; re-ID merge.

## Merge

- Stationary objects seeded with area 0 instead of their own (`obj["area"]`), so they sorted first in
  `reduce_detections` and could never absorb a partial box of themselves — FIXED (Rust and Python; carried
  detections too).
- Per-object filters `min_area`, `max_area`, `min_ratio`, `max_ratio` and masks — NOT FIXED (only `min_score`;
  Frigate's defaults let every box through, and there are no masks here).
- Attribute labels (face, license_plate, …) kept out of tracking and assigned to objects — NOT FIXED (the tracked
  labels have no attributes).

## Tracker

- Association by greedy same-label IoU >= 0.2 instead of `frigate_distance` < 2.5 — FIXED.
- Constant-velocity estimate from the last displacement instead of norfair's `OptimizedKalmanFilter` (R 3.4, Q 0.1;
  cars Q 0.03) — FIXED.
- One tracker for all labels instead of a car tracker and a default one — FIXED.
- Initialising and initialised objects matched in one pass instead of initialised first — FIXED.
- Distance compared in `f64` instead of `float32` — FIXED.
- Regions built from the last box advanced by its velocity instead of Frigate's `estimate` (the filter's position
  after the update, truncated, clamped into the frame; for a missed object kept unless inverted) — FIXED.
- Ids taken by every candidate at creation instead of only at registration — FIXED (sequential integers from
  registration; Frigate's are "<frame_time>-<random>").
- Registration from the last 4 boxes instead of norfair's spread-out past detections — FIXED.
- Score history and the true-positive rule (median of the last 10 scores, 0.0 per unmatched frame, from the frame
  after registration, `>= threshold` once and for good) missing — FIXED (Rust and Python); the threshold is one
  `--threshold` for every label instead of per-label `objects.filters` — NOT FIXED (Frigate's default is 0.7 for
  all).
- Hit counter (start 1, −1 per update, +2 per match, cap `max_disappeared` 25, dropped below 0) and initialisation
  (counter above `min_initialized` 2) — equal before and after (now norfair-rs's).
- `disappeared`, `update_position` (average IoU, the median check, the 15/85 percentile position box, per-label
  thresholds), `motionless` and `position_changes`, `untracked_object_boxes`, `update_frame_times` — equal.
- The visual stationary classifier (`detect.stationary.classifier`, on by default; used for bicycle, boat, car,
  motorcycle, truck): with it Frigate keeps a stationary object stationary when its box jumps but its crop looks
  unchanged — NOT FIXED (out of scope; we behave as `classifier: false`).
- `stationary.max_frames` — NOT FIXED (no option; Frigate's default, None, is what we do).
- Re-ID and the PTZ motion estimator — not applicable (Frigate uses them only with autotracking).
- Frame time is the frame index — equal (Frigate only compares it for equality).
- Downstream of the tracker (zones, events, active/stationary reporting, top score, thumbnails) — NOT FIXED (not
  part of the probe).

## Not verified

- `np.linalg.norm` against our square root: equal on the replays, not proven equal to the last bit in general (the
  `f32` rounding hides almost all of it).
- norfair-rs's own Python-fixture tests were read, not run.
- The cam2-v9c run cannot be replayed (its regions depend on the tracker); its partial-van frames are host tests
  (`pipeline::tests`).

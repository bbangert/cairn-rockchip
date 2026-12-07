//! Several cameras on one pool of fake contexts, paced as the run paces
//! them (`Pacer` on each camera's grid), without MPP: decoding is instant,
//! so each camera reaches its next picture as soon as its last result is in.

use std::sync::mpsc::channel;
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::grid;
use crate::card::{collect, region_crop, Context, Job, Opener, Pass, Pool};
use crate::rga::Picture;
use crate::run::{Pacer, Sample};

/// A context whose every pass takes `ms`.
struct Timed(u64);

impl Context for Timed {
    fn side(&self) -> u32 {
        320
    }

    fn mode(&self) -> &'static str {
        "fake"
    }

    fn head(&self) -> &'static str {
        "fake"
    }

    fn pass(&mut self, _: &Job, _: &dyn Fn(&str)) -> Pass {
        std::thread::sleep(Duration::from_millis(self.0));
        Pass {
            rows: Ok(Vec::new()),
            blit_ms: 0.0,
            run_ms: self.0 as f64,
            decode_ms: None,
        }
    }
}

fn pool(contexts: usize, ms: u64) -> Pool {
    let open: Opener =
        Arc::new(move |_, _, _: &dyn Fn(&str)| Ok(Box::new(Timed(ms)) as Box<dyn Context>));
    Pool::spawn(
        "fake",
        &vec![0; contexts],
        Duration::from_secs(5),
        false,
        open,
    )
    .expect("opens")
}

fn picture() -> Picture {
    Picture {
        fd: -1,
        width: 1920,
        height: 1080,
        hor_stride: 1984,
        ver_stride: 1088,
        full_range: false,
    }
}

const SRC_FPS: f64 = 100.0;
const FPS: f64 = 20.0;

/// What one simulated camera did.
struct Sim {
    pacer: Pacer,
    first_due: Option<Instant>,
    /// Samples the pacer offered: processed or skipped.
    samples: u64,
    elapsed: Duration,
}

/// Camera `i` of `n`: `passes` passes a sample on its lane of `pool`, for
/// `secs`, its samples on the run's grid from `epoch`.
fn camera(
    pool: &Pool,
    i: usize,
    n: usize,
    spread: bool,
    epoch: Instant,
    passes: usize,
    secs: f64,
) -> Sim {
    let interval = Duration::from_secs_f64(1.0 / FPS);
    let mut pacer = Pacer::new(FPS, 0.0, true, Some(grid(epoch, interval, i, n, spread)));
    let (mut first_due, mut samples) = (None, 0);
    let start = Instant::now();
    let until = epoch + Duration::from_secs_f64(secs);
    for k in 0u64.. {
        if Instant::now() >= until {
            break;
        }
        let due = match pacer.offer(k as f64 / SRC_FPS, Instant::now()) {
            Sample::Between => continue,
            Sample::Skip => {
                samples += 1;
                continue;
            }
            Sample::Process(due) => due.expect("real time"),
        };
        samples += 1;
        first_due.get_or_insert(due);
        std::thread::sleep(due.saturating_duration_since(Instant::now()));
        let (reply, done) = channel();
        for index in 0..passes {
            let crop = region_crop([0.0, 0.0, 320.0, 320.0], 1920.0, 1080.0, 320).0;
            let job = Job {
                index,
                picture: picture(),
                crop,
                reply: reply.clone(),
                keep: None,
            };
            pool.submit_on(i, job).expect("submits");
        }
        drop(reply);
        collect(&done, passes, &[pool]).expect("answers");
        pacer.done(due);
    }
    Sim {
        pacer,
        first_due,
        samples,
        elapsed: start.elapsed(),
    }
}

/// `passes[i]` passes a sample for camera i, all on one pool, together.
fn run(pool: &Pool, passes: &[usize], spread: bool, secs: f64) -> (Instant, Vec<Sim>) {
    let epoch = Instant::now();
    let n = passes.len();
    let sims = std::thread::scope(|sc| {
        let hs: Vec<_> = passes
            .iter()
            .enumerate()
            .map(|(i, &p)| sc.spawn(move || camera(pool, i, n, spread, epoch, p, secs)))
            .collect();
        hs.into_iter().map(|h| h.join().expect("camera")).collect()
    });
    (epoch, sims)
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

#[test]
fn a_cameras_grid_is_offset_by_its_share_of_the_interval() {
    let epoch = Instant::now();
    let ms = Duration::from_millis;
    let g = grid(epoch, ms(200), 3, 4, true);
    assert_eq!(g.offset, ms(150));
    assert_eq!(g.slot(epoch), epoch + ms(150));
    assert_eq!(g.slot(epoch + ms(150)), epoch + ms(150));
    assert_eq!(g.slot(epoch + ms(151)), epoch + ms(350));
    assert_eq!(g.slot(epoch + ms(1000)), epoch + ms(1150));
    assert_eq!(grid(epoch, ms(200), 3, 4, false).offset, Duration::ZERO);
    // The first sample reached is due at the grid's next instant, the rest
    // on the timeline from it.
    let mut p = Pacer::new(5.0, 30.0, true, Some(g));
    assert_eq!(
        p.offer(30.0, epoch + ms(400)),
        Sample::Process(Some(epoch + ms(550)))
    );
    assert_eq!(p.offer(30.1, epoch + ms(560)), Sample::Between);
    assert_eq!(
        p.offer(30.2, epoch + ms(560)),
        Sample::Process(Some(epoch + ms(750)))
    );
    // Reached once the next is due: skipped and counted.
    assert_eq!(p.offer(30.4, epoch + ms(1160)), Sample::Skip);
    assert_eq!(p.skipped, 1);
}

/// Four light cameras on one context: spread, their samples fall a quarter
/// interval apart and none waits for another; on the same instants they
/// queue behind each other.
#[test]
fn spread_cameras_come_due_apart_and_wait_less_than_same_phase_ones() {
    let pool = pool(1, 4);
    let interval = 1.0 / FPS;
    let (epoch, spread) = run(&pool, &[1, 1, 1, 1], true, 1.0);
    for (i, s) in spread.iter().enumerate() {
        let first = s
            .first_due
            .expect("a sample")
            .duration_since(epoch)
            .as_secs_f64();
        let phase = (first / interval).fract();
        let want = i as f64 / 4.0;
        assert!(
            (phase - want).abs() < 1e-3,
            "cam {i}: phase {phase}, want {want}"
        );
        assert_eq!(s.pacer.skipped, 0, "cam {i}");
    }
    let (_, same) = run(&pool, &[1, 1, 1, 1], false, 1.0);
    let lat = |sims: &[Sim]| {
        mean(
            &sims
                .iter()
                .flat_map(|s| s.pacer.latency.clone())
                .collect::<Vec<_>>(),
        )
    };
    let (a, b) = (lat(&spread), lat(&same));
    assert!(a + 2.0 < b, "spread mean latency {a:.1} ms, same {b:.1} ms");
}

/// A camera whose burst overloads the pool skips samples, every one of its
/// samples counted as processed or skipped; the light camera beside it
/// waits at most for the pass in flight, not the burst, and skips none.
#[test]
fn a_burst_skips_its_own_samples_without_starving_the_other_camera() {
    let pool = pool(1, 5);
    // Camera 0: 12 passes of 5 ms a 50 ms sample; camera 1: one.
    let (_, sims) = run(&pool, &[12, 1], true, 1.5);
    let (heavy, light) = (&sims[0], &sims[1]);
    assert!(heavy.pacer.skipped > 0, "the overloaded camera skips");
    for (i, s) in sims.iter().enumerate() {
        assert_eq!(
            s.samples,
            s.pacer.latency.len() as u64 + s.pacer.skipped,
            "cam {i}: processed + skipped"
        );
        // Every sample of the timeline it covered was offered: none lost.
        let covered = s.elapsed.as_secs_f64() * FPS;
        assert!(
            (s.samples as f64 - covered).abs() <= 3.0,
            "cam {i}: {} samples in {covered:.1} intervals",
            s.samples
        );
    }
    assert_eq!(light.pacer.skipped, 0);
    let worst = light.pacer.latency.iter().copied().fold(0.0, f64::max);
    // FIFO would make it wait for the burst: up to 12 x 5 ms.
    assert!(worst < 30.0, "light camera's worst latency {worst:.1} ms");
}

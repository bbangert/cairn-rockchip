//! A pool of NPU contexts, one thread each with its own context, as the
//! prototype's `CardBackend`: jobs come from one shared queue, so whichever
//! context is free takes the next. A job is one RGA blit from the decoded
//! picture into the context's input memory, then the pass. The contexts are
//! the RK1820 card's (`rknn3`, each on its own core mask) or the RK3576's
//! own NPU (`rknn2`, librknnrt, no core mask), whose passes also decode the
//! int8 head on the context's thread.
//!
//! Several cameras may share one pool: each submits on its own lane, and a
//! free context takes the oldest job of the next lane in turn that has one
//! (round-robin between lanes, FIFO within a lane), so one camera's burst
//! of passes delays another's by at most one pass per context, not the
//! whole burst. With one lane this is the plain FIFO it always was.

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context as _, Result};
use serde_json::{json, Value};

use crate::board::dma::DmaHeap;
use crate::geometry::{letterbox_inner, letterbox_scale, round_to, Bx, Row};
use crate::pipeline::Mapping;
use crate::rga::{Picture, Rect, Rga, Scratch};
use crate::rknn2::Npu;
use crate::rknn3::{Card, InputMode, ModelKind};

/// What one pass reads: `src` of the picture into `dst` of the input, the
/// rest of the input `pad` (a `dst` short of the whole input).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Crop {
    pub src: Rect,
    pub dst: Rect,
    pub pad: u8,
}

fn rect(x: f64, y: f64, w: f64, h: f64) -> Rect {
    Rect {
        x: x as i32,
        y: y as i32,
        width: w as i32,
        height: h as i32,
    }
}

/// Nearest even, at least 2: RGA2 takes 4:2:0 rectangles on even pixels.
fn even(v: f64) -> f64 {
    ((v / 2.0).round() * 2.0).max(2.0)
}

/// A square region of a `w` x `h` picture into a `side` input, as the
/// prototype's `crop_region`: what lies past the frame is black. The source
/// starts on an even pixel, one left or up of an odd region corner, and the
/// mapping says so.
pub fn region_crop(r: Bx, w: f64, h: f64, side: u32) -> (Crop, Mapping) {
    let s = r[2] - r[0];
    let side = f64::from(side);
    let (x0, y0) = (r[0] - r[0].rem_euclid(2.0), r[1] - r[1].rem_euclid(2.0));
    let (vw, vh) = ((x0 + s).min(w) - x0, (y0 + s).min(h) - y0);
    let scale = side / s;
    let dst = if vw == s && vh == s {
        rect(0.0, 0.0, side, side)
    } else {
        rect(
            0.0,
            0.0,
            even(vw * scale).min(side),
            even(vh * scale).min(side),
        )
    };
    let crop = Crop {
        src: rect(x0, y0, vw, vh),
        dst,
        pad: 0,
    };
    (crop, Mapping { scale, x0, y0 })
}

/// The whole picture letterboxed at the top left, padded 114.
pub fn letterbox_crop(w: f64, h: f64, side: u32) -> (Crop, Mapping) {
    let s = f64::from(side);
    let (nw, nh) = letterbox_inner(w, h, s);
    let crop = Crop {
        src: rect(0.0, 0.0, w, h),
        dst: rect(0.0, 0.0, even(nw).min(s), even(nh).min(s)),
        pad: 114,
    };
    (
        crop,
        Mapping {
            scale: letterbox_scale(w, h, s),
            x0: 0.0,
            y0: 0.0,
        },
    )
}

/// The NPU runtime a pool's contexts run on.
#[derive(Clone)]
pub enum Runtime {
    /// The RK1820 card's librknn3_api.
    Rknn3(crate::rknn3::Library),
    /// The RK3576's own NPU's librknnrt.
    Rknn2(crate::rknn2::Library),
}

impl Runtime {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Rknn3(_) => "rknn3",
            Self::Rknn2(_) => "rknn2",
        }
    }
}

/// What every context needs: the libraries, the dma-heap its input buffers
/// come from, how its input reaches the NPU, whether contexts are created
/// one at a time, and how long a pool may sit without progress.
#[derive(Clone)]
pub struct Hw {
    pub runtime: Runtime,
    pub rga: Rga,
    pub heap: PathBuf,
    pub input: InputMode,
    pub serial_init: bool,
    pub watchdog: Duration,
    /// `None` picks the model's head from its outputs.
    pub kind: Option<ModelKind>,
    /// RF-DETR's score cut (the pipeline's `--min-score`).
    pub min_score: f64,
}

/// What keeps a job's source picture alive: the decoded frame, shared by
/// its passes, so it is released only after the last of them has gone,
/// run or cancelled, whatever the submitter does meanwhile.
pub type Keep = Arc<dyn std::any::Any + Send + Sync>;

pub struct Job {
    pub index: usize,
    pub picture: Picture,
    pub crop: Crop,
    pub reply: Sender<Done>,
    /// `None` where the submitter outlives every answer by construction.
    pub keep: Option<Keep>,
}

pub struct Done {
    pub index: usize,
    pub rows: Result<Vec<Row>>,
    pub blit_ms: f64,
    pub run_ms: f64,
    /// The head's decode on the context thread, where it is timed apart
    /// from the run (`rknn2`); 0 where the run includes it (`rknn3`).
    pub decode_ms: f64,
    /// The context thread's CPU time over the pass.
    pub cpu_ms: f64,
    /// From the submit to a context taking the job.
    pub wait_ms: f64,
}

/// One pass's rows and wall times.
pub struct Pass {
    pub rows: Result<Vec<Row>>,
    pub blit_ms: f64,
    pub run_ms: f64,
    /// `None` where the run includes the decode.
    pub decode_ms: Option<f64>,
}

/// One context behind a pool thread: the card, the NPU, or a test's fake.
pub trait Context: Send {
    fn side(&self) -> u32;
    fn mode(&self) -> &'static str;
    fn head(&self) -> &'static str;
    /// One job; `step` hears each part before it starts.
    fn pass(&mut self, job: &Job, step: &dyn Fn(&str)) -> Pass;
}

/// The calling thread's CPU time in ms.
pub fn thread_cpu_ms() -> f64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: a live timespec, which the call fills.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    ts.tv_sec as f64 * 1e3 + ts.tv_nsec as f64 / 1e6
}

/// Opens slot `i`'s context on `mask`, reporting each call to `step`.
pub type Opener = Arc<dyn Fn(usize, u32, &dyn Fn(&str)) -> Result<Box<dyn Context>> + Send + Sync>;

#[derive(Debug, Default, Clone)]
struct Stats {
    mask: u32,
    mode: &'static str,
    head: &'static str,
    passes: u64,
    blit_ms: f64,
    run_ms: f64,
    /// Summed over the passes that timed it apart.
    decode_ms: f64,
    decodes: u64,
    cpu_ms: f64,
    wait_ms: f64,
    /// When the pass running now started.
    running_since: Option<Instant>,
    /// What the context is doing now, or last did.
    at: String,
}

/// Every context's counters and current step, and when any step last
/// changed: what the watchdog reads.
struct Shared {
    name: String,
    stats: Vec<Stats>,
    /// While contexts open: when any opening step last changed.
    moved: Instant,
    /// Passes submitted and not yet answered or cancelled.
    outstanding: u64,
    /// When the pool last had progress while it had work: a pass answered,
    /// or work arriving at an idle pool.
    progress: Instant,
    /// Opening steps are printed as they start; passes after the first are not.
    echo: bool,
}

impl Shared {
    fn step(&mut self, slot: usize, at: &str, loud: bool) {
        self.stats[slot].at = at.into();
        self.moved = Instant::now();
        if self.echo && loud {
            println!(
                "  {} ctx {slot} ({:#04x}): {at}",
                self.name, self.stats[slot].mask
            );
        }
    }

    fn where_(&self) -> String {
        let at: Vec<String> = self
            .stats
            .iter()
            .enumerate()
            .map(|(i, s)| {
                format!(
                    "ctx {i} ({:#04x}) at {:?}, {} passes",
                    s.mask, s.at, s.passes
                )
            })
            .collect();
        at.join("; ")
    }
}

fn lock(shared: &Mutex<Shared>) -> std::sync::MutexGuard<'_, Shared> {
    shared.lock().unwrap_or_else(|e| e.into_inner())
}

/// The pool's pending jobs, one FIFO lane per submitter, taken
/// round-robin between the lanes that have any.
#[derive(Default)]
pub(crate) struct Lanes {
    lanes: BTreeMap<usize, VecDeque<(Job, Instant)>>,
    /// The lane served first next time, or the first above it with jobs.
    next: usize,
    closed: bool,
}

impl Lanes {
    pub(crate) fn push(&mut self, lane: usize, job: Job) {
        self.lanes
            .entry(lane)
            .or_default()
            .push_back((job, Instant::now()));
    }

    pub(crate) fn pop(&mut self) -> Option<(Job, Instant)> {
        let lane = self
            .lanes
            .range(self.next..)
            .chain(self.lanes.range(..self.next))
            .find(|(_, q)| !q.is_empty())
            .map(|(&l, _)| l)?;
        self.next = lane + 1;
        self.lanes.get_mut(&lane).and_then(VecDeque::pop_front)
    }
}

type Queue = (Mutex<Lanes>, Condvar);

pub struct Pool {
    pub name: String,
    pub side: u32,
    queue: Arc<Queue>,
    workers: Vec<JoinHandle<()>>,
    shared: Arc<Mutex<Shared>>,
    watchdog: Duration,
    /// Set when the watchdog fired: its threads are left, not joined.
    hung: AtomicBool,
}

/// The card behind [`Context`]: one RGA blit into its input, then the run.
struct CardContext {
    card: Card,
    rga: Rga,
    heap: DmaHeap,
    /// For a crop past RGA's 16x (a region over 16 model sides).
    scratch: Option<Scratch>,
    mode: &'static str,
    /// The pad around the last partial blit, still in the input.
    padded: Option<Crop>,
}

impl Context for CardContext {
    fn side(&self) -> u32 {
        self.card.side
    }

    fn mode(&self) -> &'static str {
        self.mode
    }

    fn head(&self) -> &'static str {
        self.card.head_name()
    }

    fn pass(&mut self, job: &Job, step: &dyn Fn(&str)) -> Pass {
        step("blit…");
        let started = Instant::now();
        let blit = blit_into(
            &self.rga,
            &self.heap,
            &mut self.scratch,
            &mut self.padded,
            self.card.target.as_ref(),
            self.card.side,
            job,
        );
        let blit_ms = started.elapsed().as_secs_f64() * 1e3;
        step("run…");
        let ran = Instant::now();
        let rows = blit.and_then(|()| self.card.run());
        let rows = rows.map_err(|e| anyhow!("mask {:#04x}: {e:#}", self.card.mask));
        Pass {
            rows,
            blit_ms,
            run_ms: ran.elapsed().as_secs_f64() * 1e3,
            decode_ms: None,
        }
    }
}

/// One RGA blit of the job's crop into an input of `side`, its pad filled
/// first unless the last blit left the same pad (`padded`).
fn blit_into(
    rga: &Rga,
    heap: &DmaHeap,
    scratch: &mut Option<Scratch>,
    padded: &mut Option<Crop>,
    target: Option<&crate::rga::Target>,
    side: u32,
    job: &Job,
) -> Result<()> {
    let full = rect(0.0, 0.0, f64::from(side), f64::from(side));
    let c = job.crop;
    let last = *padded;
    let blit = (|| {
        let target = target.ok_or_else(|| anyhow!("no input bound"))?;
        if c.dst != full && last.is_none_or(|p| p.dst != c.dst || p.pad != c.pad) {
            rga.fill(target, full, c.pad)?;
        }
        rga.scale(heap, scratch, &job.picture, c.src, target, c.dst)
            .map(|_| ())
    })()
    .context("crop blit");
    *padded = (c.dst != full).then_some(c);
    blit
}

/// The RK3576's NPU behind [`Context`]: one RGA blit into its bound input,
/// the run, then the int8 head decoded here, on the context's thread.
struct NpuContext {
    npu: Npu,
    slot: usize,
    rga: Rga,
    heap: DmaHeap,
    scratch: Option<Scratch>,
    mode: &'static str,
    padded: Option<Crop>,
}

impl Context for NpuContext {
    fn side(&self) -> u32 {
        self.npu.side
    }

    fn mode(&self) -> &'static str {
        self.mode
    }

    fn head(&self) -> &'static str {
        self.npu.head_name()
    }

    fn pass(&mut self, job: &Job, step: &dyn Fn(&str)) -> Pass {
        step("blit…");
        let started = Instant::now();
        let blit = blit_into(
            &self.rga,
            &self.heap,
            &mut self.scratch,
            &mut self.padded,
            self.npu.target.as_ref(),
            self.npu.side,
            job,
        );
        let blit_ms = started.elapsed().as_secs_f64() * 1e3;
        step("run…");
        let ran = blit.and_then(|()| self.npu.run());
        match ran {
            Ok(r) => Pass {
                rows: Ok(r.rows),
                blit_ms,
                run_ms: r.run_ms,
                decode_ms: Some(r.decode_ms),
            },
            Err(e) => Pass {
                rows: Err(anyhow!("context {}: {e:#}", self.slot)),
                blit_ms,
                run_ms: 0.0,
                decode_ms: None,
            },
        }
    }
}

/// `--ctx-init serial`: contexts are created, loaded and bound one at a time.
static INIT: Mutex<()> = Mutex::new(());

/// The next job, waiting for one; `None` once the pool is closed and
/// drained.
fn take(queue: &Queue) -> Option<(Job, Instant)> {
    let mut lanes = queue.0.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if let Some(job) = lanes.pop() {
            return Some(job);
        }
        if lanes.closed {
            return None;
        }
        lanes = queue.1.wait(lanes).unwrap_or_else(|e| e.into_inner());
    }
}

fn work(mut ctx: Box<dyn Context>, queue: &Queue, shared: &Mutex<Shared>, slot: usize) {
    while let Some((job, queued)) = take(queue) {
        let wait_ms = queued.elapsed().as_secs_f64() * 1e3;
        lock(shared).stats[slot].running_since = Some(Instant::now());
        let first = lock(shared).stats[slot].passes == 0;
        let step = |at: &str| lock(shared).step(slot, &format!("job {}: {at}", job.index), first);
        let cpu = thread_cpu_ms();
        let pass = ctx.pass(&job, &step);
        let cpu_ms = thread_cpu_ms() - cpu;
        {
            let mut s = lock(shared);
            s.outstanding = s.outstanding.saturating_sub(1);
            s.progress = Instant::now();
            let st = &mut s.stats[slot];
            st.running_since = None;
            st.passes += 1;
            st.blit_ms += pass.blit_ms;
            st.run_ms += pass.run_ms;
            st.cpu_ms += cpu_ms;
            st.wait_ms += wait_ms;
            if let Some(d) = pass.decode_ms {
                st.decode_ms += d;
                st.decodes += 1;
            }
            s.step(slot, "idle", first);
        }
        // The picture's hold goes before the answer: once a submitter has
        // every answer, none of its passes holds its frame.
        let Job {
            index, reply, keep, ..
        } = job;
        drop(keep);
        let _ = reply.send(Done {
            index,
            rows: pass.rows,
            blit_ms: pass.blit_ms,
            run_ms: pass.run_ms,
            decode_ms: pass.decode_ms.unwrap_or(0.0),
            cpu_ms,
            wait_ms,
        });
    }
}

impl Pool {
    /// One context per mask, each bound and run on its own thread: a card
    /// context opened there on its mask, or (`rknn2`, the masks only
    /// counting the contexts) one of the NPU contexts opened here, the
    /// first loaded and the rest its duplicates.
    pub fn open(name: &str, hw: &Hw, model: &Path, masks: &[u32], echo: bool) -> Result<Self> {
        let (hw, model) = (hw.clone(), model.to_path_buf());
        let watchdog = hw.watchdog;
        let lib = match &hw.runtime {
            Runtime::Rknn3(lib) => *lib,
            Runtime::Rknn2(lib) => {
                let say = |slot: usize, at: &str| {
                    if echo {
                        println!("  {name} ctx {slot}: {at}");
                    }
                };
                let npus = Npu::open_all(lib, &model, masks.len(), hw.min_score, &say)?;
                let npus: Vec<Option<Npu>> = npus.into_iter().map(Some).collect();
                let npus = Arc::new(Mutex::new(npus));
                let opener: Opener = Arc::new(move |slot, _, step: &dyn Fn(&str)| {
                    let npu = npus
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get_mut(slot)
                        .and_then(Option::take);
                    let mut npu = npu.ok_or_else(|| anyhow!("no NPU context {slot}"))?;
                    let heap = DmaHeap::open(&hw.heap)?;
                    let (bound, failed) = npu.bind(&hw.rga, &heap, hw.input, step)?;
                    for f in failed {
                        step(&format!("input binding {f}"));
                    }
                    Ok(Box::new(NpuContext {
                        npu,
                        slot,
                        rga: hw.rga,
                        heap,
                        scratch: None,
                        mode: bound.name(),
                        padded: None,
                    }) as Box<dyn Context>)
                });
                return Self::spawn(name, masks, watchdog, echo, opener);
            }
        };
        let opener: Opener = Arc::new(move |_, mask, step: &dyn Fn(&str)| {
            let _serial = hw
                .serial_init
                .then(|| INIT.lock().unwrap_or_else(|e| e.into_inner()));
            let heap = DmaHeap::open(&hw.heap)?;
            let mut card = Card::open(lib, &model, mask, hw.kind, hw.min_score, step)?;
            let (bound, failed) = card.bind(&hw.rga, &heap, hw.input, step)?;
            for f in failed {
                step(&format!("input binding {f}"));
            }
            Ok(Box::new(CardContext {
                card,
                rga: hw.rga,
                heap,
                scratch: None,
                mode: bound.name(),
                padded: None,
            }) as Box<dyn Context>)
        });
        Self::spawn(name, masks, watchdog, echo, opener)
    }

    /// Threads that open their contexts through `open`; returns once every
    /// one has answered, or fails with every failure, or with where each
    /// stands when nothing has moved for `watchdog`.
    pub fn spawn(
        name: &str,
        masks: &[u32],
        watchdog: Duration,
        echo: bool,
        open: Opener,
    ) -> Result<Self> {
        let queue: Arc<Queue> = Arc::default();
        let stats = masks
            .iter()
            .map(|&mask| Stats {
                mask,
                ..Stats::default()
            })
            .collect();
        let shared = Arc::new(Mutex::new(Shared {
            name: name.into(),
            stats,
            moved: Instant::now(),
            outstanding: 0,
            progress: Instant::now(),
            echo,
        }));
        let (ready_tx, ready_rx) = channel::<Result<u32>>();
        let workers = masks
            .iter()
            .enumerate()
            .map(|(slot, &mask)| {
                let (queue, shared, ready, open) = (
                    Arc::clone(&queue),
                    Arc::clone(&shared),
                    ready_tx.clone(),
                    Arc::clone(&open),
                );
                std::thread::spawn(move || {
                    let step = |at: &str| lock(&shared).step(slot, at, true);
                    match open(slot, mask, &step) {
                        Ok(ctx) => {
                            {
                                let mut s = lock(&shared);
                                s.stats[slot].mode = ctx.mode();
                                s.stats[slot].head = ctx.head();
                                s.step(slot, &format!("open, input {}", ctx.mode()), true);
                            }
                            // The opener counts answers; this sender is not
                            // kept for the thread's life.
                            let _ = ready.send(Ok(ctx.side()));
                            drop(ready);
                            work(ctx, &queue, &shared, slot);
                        }
                        Err(e) => {
                            lock(&shared).step(slot, "failed to open", true);
                            let _ = ready.send(Err(anyhow!("mask {mask:#04x}: {e:#}")));
                        }
                    }
                })
            })
            .collect();
        drop(ready_tx);
        let mut pool = Self {
            name: name.into(),
            side: 0,
            queue,
            workers,
            shared,
            watchdog,
            hung: AtomicBool::new(false),
        };
        let (mut sides, mut errors) = (Vec::new(), Vec::new());
        while sides.len() + errors.len() < masks.len() {
            match ready_rx.recv_timeout(Duration::from_millis(250)) {
                Ok(Ok(side)) => sides.push(side),
                Ok(Err(e)) => errors.push(format!("{e:#}")),
                Err(RecvTimeoutError::Timeout) => pool.check_open()?,
                Err(RecvTimeoutError::Disconnected) => {
                    errors.push("a context thread ended without answering".into());
                    break;
                }
            }
        }
        if !errors.is_empty() {
            bail!("{name} contexts failed to open:\n  {}", errors.join("\n  "));
        }
        sides.dedup();
        match sides[..] {
            [side] => pool.side = side,
            _ => bail!("{name} contexts disagree on the input side: {sides:?}"),
        }
        Ok(pool)
    }

    /// The opening watchdog: an error naming each context's step once no
    /// opening step has moved for its time, after which the pool's threads
    /// are abandoned.
    fn check_open(&self) -> Result<()> {
        let s = lock(&self.shared);
        if s.moved.elapsed() < self.watchdog {
            return Ok(());
        }
        self.hung.store(true, Relaxed);
        bail!(
            "watchdog: {} contexts made no progress opening for {:?}: {}",
            self.name,
            self.watchdog,
            s.where_()
        )
    }

    /// The running watchdog. A pool is stuck when one pass has run for the
    /// watchdog's time, or when it has had passes outstanding (queued or
    /// running) and answered none for that long. An idle pool is never
    /// stuck, nor is a busy one that keeps answering: a pass queued long
    /// behind other cameras' is late, not hung.
    pub fn check(&self) -> Result<()> {
        let s = lock(&self.shared);
        let long = s.stats.iter().enumerate().find(|(_, c)| {
            c.running_since
                .is_some_and(|t| t.elapsed() >= self.watchdog)
        });
        let why = match long {
            Some((slot, _)) => format!("ctx {slot} has run one pass for {:?}", self.watchdog),
            None if s.outstanding > 0 && s.progress.elapsed() >= self.watchdog => format!(
                "{} passes outstanding and none answered for {:?}",
                s.outstanding, self.watchdog
            ),
            None => return Ok(()),
        };
        self.hung.store(true, Relaxed);
        bail!("watchdog: {} is stuck: {why}: {}", self.name, s.where_())
    }

    pub fn len(&self) -> usize {
        self.workers.len()
    }

    /// The head each context decodes with (they share the model).
    pub fn head(&self) -> &'static str {
        lock(&self.shared).stats.first().map_or("", |s| s.head)
    }

    pub fn submit(&self, job: Job) -> Result<()> {
        self.submit_on(0, job)
    }

    /// A job on `lane` (a camera's), served round-robin with the others.
    pub fn submit_on(&self, lane: usize, job: Job) -> Result<()> {
        if self.workers.iter().all(JoinHandle::is_finished) {
            bail!("{}: every context has stopped", self.name);
        }
        let mut lanes = self.queue.0.lock().unwrap_or_else(|e| e.into_inner());
        if lanes.closed {
            bail!("{} is closed", self.name);
        }
        {
            let mut s = lock(&self.shared);
            if s.outstanding == 0 {
                s.progress = Instant::now();
            }
            s.outstanding += 1;
        }
        lanes.push(lane, job);
        drop(lanes);
        self.queue.1.notify_one();
        Ok(())
    }

    /// Drops `lane`'s queued jobs, unrun (their pictures' holds with them);
    /// returns how many. A submitter that gives up on its answers calls it.
    pub fn cancel(&self, lane: usize) -> usize {
        let dropped = {
            let mut lanes = self.queue.0.lock().unwrap_or_else(|e| e.into_inner());
            lanes.lanes.remove(&lane).unwrap_or_default()
        };
        let n = dropped.len();
        let mut s = lock(&self.shared);
        s.outstanding = s.outstanding.saturating_sub(n as u64);
        drop(s);
        drop(dropped);
        n
    }

    /// Summed over every context's passes: the run's ms, and the whole
    /// pass's (blit, run and a separate decode).
    pub fn busy_ms(&self) -> (f64, f64) {
        let s = lock(&self.shared);
        let run = s.stats.iter().map(|c| c.run_ms).sum::<f64>();
        let whole = s
            .stats
            .iter()
            .map(|c| c.blit_ms + c.run_ms + c.decode_ms)
            .sum();
        (run, whole)
    }

    pub fn passes(&self) -> u64 {
        lock(&self.shared).stats.iter().map(|c| c.passes).sum()
    }

    pub fn report(&self) -> Value {
        let s = lock(&self.shared).stats.clone();
        let per = |total: f64, n: u64| round_to(total / n.max(1) as f64, 2);
        let sum = |f: &dyn Fn(&Stats) -> f64| s.iter().map(f).sum::<f64>();
        let passes = s.iter().map(|c| c.passes).sum::<u64>();
        let decodes = s.iter().map(|c| c.decodes).sum::<u64>();
        json!({
            "side": self.side,
            "contexts": s.iter().map(|c| format!("{:#04x}", c.mask)).collect::<Vec<_>>(),
            "input_mode": s.iter().map(|c| c.mode).collect::<Vec<_>>(),
            "passes": s.iter().map(|c| c.passes).collect::<Vec<_>>(),
            "blit_ms_per_pass": s.iter().map(|c| per(c.blit_ms, c.passes)).collect::<Vec<_>>(),
            "run_ms_per_pass": s.iter().map(|c| per(c.run_ms, c.passes)).collect::<Vec<_>>(),
            "decode_ms_per_pass": s.iter().map(|c| (c.decodes > 0).then(|| per(c.decode_ms, c.decodes))).collect::<Vec<_>>(),
            "cpu_ms_per_pass": s.iter().map(|c| per(c.cpu_ms, c.passes)).collect::<Vec<_>>(),
            // Every context's passes together: wall ms of the blit, the run
            // (rknn2: input sync, rknn_run, output syncs; rknn3: the card's
            // syncs, run and head) and the head's decode where it is apart
            // (rknn2, else null), and the context thread's CPU ms.
            "per_pass": {
                "passes": passes,
                "blit_ms": per(sum(&|c| c.blit_ms), passes),
                "run_ms": per(sum(&|c| c.run_ms), passes),
                "decode_ms": (decodes > 0).then(|| per(sum(&|c| c.decode_ms), decodes)),
                "cpu_ms": per(sum(&|c| c.cpu_ms), passes),
                "wait_ms": per(sum(&|c| c.wait_ms), passes),
            },
        })
    }
}

/// `n` answers from `done`, every one, before any error is raised (until
/// then the contexts may still read the caller's frame) — or the watchdog of
/// a pool in `pools` that stopped moving.
pub fn collect(done: &Receiver<Done>, n: usize, pools: &[&Pool]) -> Result<Vec<Done>> {
    let mut got = Vec::with_capacity(n);
    while got.len() < n {
        match done.recv_timeout(Duration::from_millis(250)) {
            Ok(d) => got.push(d),
            Err(RecvTimeoutError::Timeout) => {
                for p in pools {
                    p.check()?;
                }
            }
            Err(RecvTimeoutError::Disconnected) => bail!("{} of {n} passes answered", got.len()),
        }
    }
    Ok(got)
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.queue
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .closed = true;
        self.queue.1.notify_all();
        let hung = self.hung.load(Relaxed);
        for w in self.workers.drain(..) {
            // A hung thread would block the join for ever; it is left behind.
            if !hung {
                let _ = w.join();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A context that answers each job with its index after a few ms, or
    /// whose opening blocks for ever (`hang`).
    struct Fake;

    impl Context for Fake {
        fn side(&self) -> u32 {
            320
        }

        fn mode(&self) -> &'static str {
            "fake"
        }

        fn head(&self) -> &'static str {
            "fake"
        }

        fn pass(&mut self, job: &Job, step: &dyn Fn(&str)) -> Pass {
            step("run…");
            std::thread::sleep(Duration::from_millis(3));
            Pass {
                rows: Ok(vec![[1.0, 0.0, job.index as f32, 0.0, 1.0, 1.0]]),
                blit_ms: 0.0,
                run_ms: 3.0,
                decode_ms: Some(1.0),
            }
        }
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

    fn crop() -> Crop {
        region_crop([0.0, 0.0, 320.0, 320.0], 1920.0, 1080.0, 320).0
    }

    /// The board hang: every context opened, then `Pool::open` waited on
    /// senders the workers kept. Eight fake contexts, 128 jobs, answered.
    #[test]
    fn eight_contexts_open_and_answer_every_job() {
        let masks: Vec<u32> = (0..8).map(|i| 1 << i).collect();
        let open: Opener = Arc::new(|_, _, step: &dyn Fn(&str)| {
            step("init…");
            Ok(Box::new(Fake) as Box<dyn Context>)
        });
        let pool = Pool::spawn("fake", &masks, Duration::from_secs(5), false, open).expect("opens");
        let (reply, done) = channel();
        for index in 0..128 {
            pool.submit(Job {
                index,
                picture: picture(),
                crop: crop(),
                reply: reply.clone(),
                keep: None,
            })
            .expect("submits");
        }
        drop(reply);
        let got = collect(&done, 128, &[&pool]).expect("every job answers");
        let mut seen: Vec<usize> = got.iter().map(|d| d.index).collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..128).collect::<Vec<_>>());
        let report = pool.report();
        assert_eq!(report["passes"].as_array().map(|p| p.len()), Some(8));
        let per = &report["per_pass"];
        assert_eq!(
            (per["passes"].as_u64(), per["run_ms"].as_f64()),
            (Some(128), Some(3.0))
        );
        assert_eq!(per["decode_ms"].as_f64(), Some(1.0));
    }

    /// Lanes are served in turn, each in its own order, whatever was
    /// queued first; one lane alone is FIFO.
    #[test]
    fn lanes_are_served_round_robin_and_each_in_order() {
        let (reply, _done) = channel();
        let job = |index| Job {
            index,
            picture: picture(),
            crop: crop(),
            reply: reply.clone(),
            keep: None,
        };
        let mut lanes = Lanes::default();
        for i in 0..5 {
            lanes.push(0, job(i));
        }
        lanes.push(1, job(10));
        lanes.push(1, job(11));
        lanes.push(3, job(30));
        let order: Vec<usize> = std::iter::from_fn(|| lanes.pop().map(|j| j.0.index)).collect();
        assert_eq!(order, [0, 10, 30, 1, 11, 2, 3, 4]);
        // Lane 0 was served last, so lane 1 goes first though queued first.
        lanes.push(1, job(12));
        lanes.push(0, job(5));
        assert_eq!(lanes.pop().map(|j| j.0.index), Some(12));
        assert_eq!(lanes.pop().map(|j| j.0.index), Some(5));
        let mut one = Lanes::default();
        for i in 0..4 {
            one.push(0, job(i));
        }
        let order: Vec<usize> = std::iter::from_fn(|| one.pop().map(|j| j.0.index)).collect();
        assert_eq!(order, [0, 1, 2, 3]);
    }

    #[test]
    fn a_context_that_never_opens_trips_the_watchdog_naming_its_step() {
        let open: Opener = Arc::new(|slot, _, step: &dyn Fn(&str)| {
            if slot == 1 {
                step("rknn3_model_init…");
                std::thread::park();
            }
            Ok(Box::new(Fake) as Box<dyn Context>)
        });
        let started = Instant::now();
        let err = Pool::spawn("fake", &[1, 2], Duration::from_millis(500), false, open)
            .err()
            .expect("the watchdog fires")
            .to_string();
        assert!(started.elapsed() < Duration::from_secs(3), "{err}");
        assert!(
            err.contains("ctx 1 (0x02) at \"rknn3_model_init…\""),
            "{err}"
        );
    }

    /// A context whose every pass takes `ms`, or (`None`) waits for a word
    /// on `gate` (and never returns if none comes).
    struct Slow {
        ms: Option<u64>,
        gate: Option<Receiver<()>>,
    }

    impl Context for Slow {
        fn side(&self) -> u32 {
            320
        }

        fn mode(&self) -> &'static str {
            "fake"
        }

        fn head(&self) -> &'static str {
            "fake"
        }

        fn pass(&mut self, _: &Job, step: &dyn Fn(&str)) -> Pass {
            step("run…");
            match (self.ms, &self.gate) {
                (Some(ms), _) => std::thread::sleep(Duration::from_millis(ms)),
                (None, Some(gate)) => {
                    let _ = gate.recv();
                }
                (None, None) => std::thread::park(),
            }
            Pass {
                rows: Ok(Vec::new()),
                blit_ms: 0.0,
                run_ms: 1.0,
                decode_ms: None,
            }
        }
    }

    fn slow_pool(name: &str, contexts: usize, ms: Option<u64>, watchdog: Duration) -> Pool {
        let open: Opener = Arc::new(move |_, _, _: &dyn Fn(&str)| {
            Ok(Box::new(Slow { ms, gate: None }) as Box<dyn Context>)
        });
        Pool::spawn(name, &vec![0; contexts], watchdog, false, open).expect("opens")
    }

    fn job(index: usize, reply: &Sender<Done>, keep: Option<Keep>) -> Job {
        Job {
            index,
            picture: picture(),
            crop: crop(),
            reply: reply.clone(),
            keep,
        }
    }

    /// Several cameras on a saturated full pool, each waiting longer than
    /// the watchdog behind the others' passes, while the region pool sits
    /// idle: neither pool is stuck.
    #[test]
    fn an_idle_region_pool_beside_a_saturated_full_pool_is_not_stuck() {
        let watchdog = Duration::from_millis(300);
        let region = slow_pool("region", 2, Some(1), watchdog);
        // 100 ms passes, four cameras of three: a camera's answers come
        // ~400 ms apart, past `collect`'s 250 ms check and the watchdog.
        let full = slow_pool("full", 1, Some(100), watchdog);
        let until = Instant::now() + Duration::from_millis(2000);
        std::thread::scope(|sc| {
            for lane in 0..4 {
                let (region, full) = (&region, &full);
                sc.spawn(move || {
                    let mut longest = Duration::ZERO;
                    while Instant::now() < until {
                        let (reply, done) = channel();
                        for index in 0..3 {
                            full.submit_on(lane, job(index, &reply, None))
                                .expect("submits");
                        }
                        drop(reply);
                        let asked = Instant::now();
                        collect(&done, 3, &[region, full]).expect("no watchdog");
                        longest = longest.max(asked.elapsed());
                    }
                    // It did wait past the watchdog's time, and the checks ran.
                    assert!(longest > watchdog, "lane {lane}: longest wait {longest:?}");
                });
            }
        });
        assert_eq!(region.passes(), 0);
    }

    /// Full-frame mode: the region pool is opened and never given a pass.
    #[test]
    fn a_region_pool_never_used_is_not_stuck() {
        let watchdog = Duration::from_millis(300);
        let region = slow_pool("region", 2, Some(1), watchdog);
        let full = slow_pool("full", 1, Some(100), watchdog);
        std::thread::sleep(Duration::from_millis(400));
        for _ in 0..2 {
            let (reply, done) = channel();
            for index in 0..4 {
                full.submit_on(0, job(index, &reply, None))
                    .expect("submits");
            }
            drop(reply);
            collect(&done, 4, &[&region, &full]).expect("no watchdog");
        }
        assert!(region.check().is_ok() && full.check().is_ok());
    }

    #[test]
    fn a_context_that_never_returns_still_trips_the_watchdog() {
        let watchdog = Duration::from_millis(300);
        let region = slow_pool("region", 1, Some(1), watchdog);
        let full = slow_pool("full", 1, None, watchdog);
        let (reply, done) = channel();
        full.submit_on(0, job(0, &reply, None)).expect("submits");
        full.submit_on(1, job(1, &reply, None)).expect("submits");
        drop(reply);
        let started = Instant::now();
        let got = collect(&done, 2, &[&region, &full]);
        // Its thread never returns: never joined, whatever happened.
        std::mem::forget(full);
        let err = got.err().expect("the watchdog fires").to_string();
        assert!(started.elapsed() < Duration::from_secs(2), "{err}");
        assert!(
            err.contains("full is stuck: ctx 0 has run one pass"),
            "{err}"
        );
    }

    /// Set when dropped: stands for a decoded frame.
    struct Frame(Arc<AtomicBool>);

    impl Drop for Frame {
        fn drop(&mut self) {
            self.0.store(true, Relaxed);
        }
    }

    /// A submitter that gives up (its sample failed) drops its own hold and
    /// cancels its queued passes: their frame goes with them, unblitted;
    /// a frame whose pass is running lives until that pass ends, and is
    /// gone before its answer arrives.
    #[test]
    fn a_pass_never_outlives_its_frame() {
        let (gate_tx, gate_rx) = channel();
        let gate = Mutex::new(Some(gate_rx));
        let open: Opener = Arc::new(move |_, _, _: &dyn Fn(&str)| {
            let gate = gate.lock().unwrap_or_else(|e| e.into_inner()).take();
            Ok(Box::new(Slow { ms: None, gate }) as Box<dyn Context>)
        });
        let pool = Pool::spawn("gated", &[0], Duration::from_secs(5), false, open).expect("opens");
        let (running, queued) = (
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
        );
        let (reply, done) = channel();
        let hold = |f: &Arc<AtomicBool>| -> Keep { Arc::new(Frame(Arc::clone(f))) };
        // Camera 0's pass runs (blocked on the gate); camera 1's queues.
        pool.submit_on(0, job(0, &reply, Some(hold(&running))))
            .expect("submits");
        while lock(&pool.shared).stats[0].running_since.is_none() {
            std::thread::yield_now();
        }
        pool.submit_on(1, job(1, &reply, Some(hold(&queued))))
            .expect("submits");
        // Both cameras give up: only their passes hold the frames now.
        assert_eq!(pool.cancel(1), 1);
        assert!(queued.load(Relaxed), "a cancelled pass releases its frame");
        assert_eq!(pool.cancel(0), 0, "a running pass is not cancelled");
        assert!(
            !running.load(Relaxed),
            "the running pass still holds its frame"
        );
        gate_tx.send(()).expect("gate");
        let d = done
            .recv_timeout(Duration::from_secs(5))
            .expect("the running pass answers");
        assert_eq!(d.index, 0);
        assert!(running.load(Relaxed), "released before the answer");
        drop(reply);
        assert!(
            done.recv_timeout(Duration::from_millis(200)).is_err(),
            "the cancelled pass never ran"
        );
        assert_eq!(lock(&pool.shared).outstanding, 0);
    }

    #[test]
    fn an_inside_region_blits_whole_from_an_even_corner() {
        let (c, m) = region_crop([101.0, 51.0, 501.0, 451.0], 1920.0, 1080.0, 320);
        assert_eq!(c.src, rect(100.0, 50.0, 400.0, 400.0));
        assert_eq!(c.dst, rect(0.0, 0.0, 320.0, 320.0));
        assert_eq!(
            m,
            Mapping {
                scale: 0.8,
                x0: 100.0,
                y0: 50.0
            }
        );
    }

    #[test]
    fn a_region_past_the_frame_blits_its_visible_part_and_pads_black() {
        let (c, m) = region_crop([0.0, 0.0, 1212.0, 1212.0], 1920.0, 1080.0, 320);
        assert_eq!(c.src, rect(0.0, 0.0, 1212.0, 1080.0));
        assert_eq!((c.dst, c.pad), (rect(0.0, 0.0, 320.0, 286.0), 0));
        assert_eq!(m.scale, 320.0 / 1212.0);
    }

    #[test]
    fn a_1080p_letterbox_fills_640x360() {
        let (c, m) = letterbox_crop(1920.0, 1080.0, 640);
        assert_eq!(
            (c.src, c.dst, c.pad),
            (
                rect(0.0, 0.0, 1920.0, 1080.0),
                rect(0.0, 0.0, 640.0, 360.0),
                114
            )
        );
        assert_eq!(m.scale, 1.0 / 3.0);
    }
}

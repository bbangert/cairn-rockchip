//! `region-probe`: the prototype's Frigate-style region pipeline on the
//! RK3576 with the RK1820 card, every pixel stage on hardware — MPP decode,
//! RGA motion and crop blits, the card's contexts — and the logic ported
//! from `regionpipe/` (see `BOARD.md` beside the binary).

// `cairn_rockchip`'s MPP binding and dma-heap buffers, compiled from its
// sources so the two cannot drift; they report through `cairn_detect::note!`,
// which this crate's root provides under that name.
#[path = "../../cairn_rockchip/src"]
#[allow(dead_code)]
mod board {
    pub mod dma;
    pub mod mpp;
}
extern crate self as cairn_detect;

/// `cairn_detect::note!`, for the borrowed modules: a line on stderr.
#[macro_export]
macro_rules! note {
    ($($arg:tt)*) => {
        eprintln!($($arg)*)
    };
}

mod annexb;
mod card;
mod coco;
mod geometry;
#[cfg(test)]
mod golden_tests;
mod heads;
mod motion;
mod pipeline;
mod regions;
mod rga;
mod rknn3;
mod run;
mod selftest;
mod startup;
mod tracker;

use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;

use pipeline::{Config, Mode};
use rknn3::InputMode;
use startup::Startup;

const USAGE: &str = "usage: region-probe ANNEXB.h264|-|FIFO --model REGION.rknn [--full-model FULL.rknn]
  [--model-kind auto|yolo-pp|rfdetr] [--duration SECS] [--stall-secs 10] [--tee COPY.h264] [--status-secs 30]
  [--mode frigate|hybrid|fullframe] [--startup full|tiles|none] [--cap 12] [--fps 5] [--src-fps 30]
  [--pace max|realtime] [--max-frames N] [--labels person,car,cat,dog] [--min-score 0.5]
  [--threshold 0.7]
  [--contexts 8 | --masks 0x01,0x02,...] [--full-masks 0x40,0x80] [--input-mem auto|mem-fd|from-fd|copy]
  [--ctx-init serial|parallel] [--rga-lock on|off] [--watchdog 20]
  [--rknn3-lib PATH] [--heap /dev/dma_heap/system] [--cold-motion] [--out FRAMES.jsonl] [--quiet]
or: region-probe ANNEXB.h264 --selftest --model REGION.rknn [--full-model FULL.rknn] [--frames 60] [--passes 16] ...
Each .rknn needs its .weight beside it. `-` or a FIFO is a live stream: paced by arrival, not --src-fps.";

pub struct Opts {
    pub input: PathBuf,
    pub model: PathBuf,
    pub full_model: Option<PathBuf>,
    pub config: Config,
    pub mode_name: String,
    pub startup_name: String,
    pub fps: f64,
    pub src_fps: f64,
    pub realtime: bool,
    pub max_frames: usize,
    pub masks: Vec<u32>,
    pub full_masks: Vec<u32>,
    pub input_mem: InputMode,
    pub rknn3_lib: Option<OsString>,
    pub heap: PathBuf,
    pub serial_init: bool,
    pub rga_lock: bool,
    pub model_kind: Option<rknn3::ModelKind>,
    /// `--min-score` as given, for RF-DETR's cut.
    pub min_score: f64,
    pub live: bool,
    pub duration: Option<f64>,
    pub stall: std::time::Duration,
    pub tee: Option<PathBuf>,
    pub status: std::time::Duration,
    pub watchdog: std::time::Duration,
    pub out: Option<PathBuf>,
    pub quiet: bool,
    pub selftest: bool,
    pub selftest_frames: usize,
    pub selftest_passes: usize,
}

fn masks(v: &str) -> Result<Vec<u32>, String> {
    v.split(',')
        .map(|m| {
            u32::from_str_radix(m.trim().trim_start_matches("0x"), 16)
                .map_err(|_| format!("bad core mask {m:?}"))
        })
        .collect()
}

fn labels(v: &str) -> Result<Vec<i32>, String> {
    v.split(',')
        .filter(|l| !l.is_empty())
        .map(|l| match l {
            "person" => Ok(0),
            "car" => Ok(2),
            "cat" => Ok(15),
            "dog" => Ok(16),
            id => id
                .parse()
                .map_err(|_| format!("unknown label {id:?} (person, car, cat, dog or a COCO id)")),
        })
        .collect()
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts {
        input: PathBuf::new(),
        model: PathBuf::new(),
        full_model: None,
        config: Config::new(Mode::Frigate, Startup::Full, 12),
        mode_name: "frigate".into(),
        startup_name: "full".into(),
        fps: 5.0,
        src_fps: 30.0,
        realtime: false,
        max_frames: 0,
        masks: (0..8).map(|i| 1 << i).collect(),
        full_masks: vec![0x40, 0x80],
        input_mem: InputMode::Auto,
        rknn3_lib: None,
        heap: board::dma::SYSTEM_HEAP.into(),
        serial_init: true,
        rga_lock: false,
        watchdog: std::time::Duration::from_secs(20),
        out: None,
        quiet: false,
        selftest: false,
        selftest_frames: 60,
        selftest_passes: 16,
        model_kind: None,
        min_score: 0.5,
        live: false,
        duration: None,
        stall: std::time::Duration::from_secs(10),
        tee: None,
        status: std::time::Duration::from_secs(30),
    };
    let mut explicit_masks = false;
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        let num = |v: &String| {
            v.parse::<f64>()
                .map_err(|_| format!("{flag}: {v:?} is not a number"))
        };
        match flag.as_str() {
            "--model" => o.model = value()?.into(),
            "--full-model" => o.full_model = Some(value()?.into()),
            "--mode" => {
                let v = value()?;
                o.config.mode = match v.as_str() {
                    "frigate" => Mode::Frigate,
                    "hybrid" => Mode::Hybrid,
                    "fullframe" => Mode::Fullframe,
                    _ => return Err(format!("--mode {v:?}")),
                };
                o.mode_name = v.clone();
            }
            "--startup" => {
                let v = value()?;
                o.config.startup = match v.as_str() {
                    "none" => Startup::None,
                    "full" => Startup::Full,
                    "tiles" => Startup::Tiles,
                    _ => return Err(format!("--startup {v:?}")),
                };
                o.startup_name = v.clone();
            }
            "--cap" => o.config.cap = num(value()?)? as usize,
            "--fps" => o.fps = num(value()?)?,
            "--src-fps" => o.src_fps = num(value()?)?,
            "--pace" => {
                o.realtime = match value()?.as_str() {
                    "realtime" => true,
                    "max" => false,
                    v => return Err(format!("--pace {v:?}")),
                }
            }
            "--threshold" => o.config.threshold = num(value()?)?,
            "--max-frames" => o.max_frames = num(value()?)? as usize,
            "--labels" => o.config.labels = labels(value()?)?,
            "--min-score" => {
                o.min_score = num(value()?)?;
                o.config.min_score = o.min_score as f32;
            }
            "--model-kind" => {
                let v = value()?;
                o.model_kind =
                    rknn3::ModelKind::parse(v).ok_or_else(|| format!("--model-kind {v:?}"))?;
            }
            "--duration" => o.duration = Some(num(value()?)?),
            "--stall-secs" => o.stall = std::time::Duration::from_secs_f64(num(value()?)?),
            "--status-secs" => o.status = std::time::Duration::from_secs_f64(num(value()?)?),
            "--tee" => o.tee = Some(value()?.into()),
            "--contexts" if !explicit_masks => {
                o.masks = (0..num(value()?)? as u32).map(|i| 1 << (i % 8)).collect()
            }
            "--contexts" => {
                value()?;
            }
            "--masks" => {
                o.masks = masks(value()?)?;
                explicit_masks = true;
            }
            "--full-masks" => o.full_masks = masks(value()?)?,
            "--input-mem" => {
                let v = value()?;
                o.input_mem = InputMode::parse(v).ok_or_else(|| format!("--input-mem {v:?}"))?;
            }
            "--rknn3-lib" => o.rknn3_lib = Some(value()?.into()),
            "--heap" => o.heap = value()?.into(),
            "--ctx-init" => {
                o.serial_init = match value()?.as_str() {
                    "serial" => true,
                    "parallel" => false,
                    v => return Err(format!("--ctx-init {v:?}")),
                }
            }
            "--rga-lock" => {
                o.rga_lock = match value()?.as_str() {
                    "on" => true,
                    "off" => false,
                    v => return Err(format!("--rga-lock {v:?}")),
                }
            }
            "--watchdog" => o.watchdog = std::time::Duration::from_secs_f64(num(value()?)?),
            "--out" => o.out = Some(value()?.into()),
            "--cold-motion" => o.config.warm_motion = false,
            "--quiet" => o.quiet = true,
            "--selftest" => o.selftest = true,
            "--frames" => o.selftest_frames = num(value()?)? as usize,
            "--passes" => o.selftest_passes = num(value()?)? as usize,
            f if f.starts_with("--") => return Err(format!("unknown flag {f}")),
            path if o.input.as_os_str().is_empty() => o.input = path.into(),
            extra => return Err(format!("unexpected argument {extra:?}")),
        }
    }
    {
        use std::os::unix::fs::FileTypeExt as _;
        o.live = o.input.as_os_str() == "-"
            || std::fs::metadata(&o.input).is_ok_and(|m| m.file_type().is_fifo());
    }
    if o.input.as_os_str().is_empty() || o.model.as_os_str().is_empty() {
        return Err("an Annex-B file and --model are required".into());
    }
    if !(o.fps > 0.0 && o.src_fps > 0.0) || o.masks.is_empty() || o.full_masks.is_empty() {
        return Err("--fps, --src-fps and the mask lists must be positive".into());
    }
    Ok(o)
}

/// The card runtime and RGA, loaded once; librga's version line is read
/// here, before any blit thread starts (its text is process-global).
fn hw(o: &Opts) -> anyhow::Result<card::Hw> {
    let lib = rknn3::load(o.rknn3_lib.as_deref())?;
    let rga = rga::Rga::open()?;
    rga::set_lock(o.rga_lock);
    eprintln!("librga: {}", rga.version());
    Ok(card::Hw {
        lib,
        rga,
        heap: o.heap.clone(),
        input: o.input_mem,
        serial_init: o.serial_init,
        watchdog: o.watchdog,
        kind: o.model_kind,
        min_score: o.min_score,
    })
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opts = match parse(&args) {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("{msg}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let result = if opts.selftest {
        selftest::selftest(&opts).map(|ok| {
            if ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        })
    } else {
        run::run(&opts).map(|()| ExitCode::SUCCESS)
    };
    result.unwrap_or_else(|err| {
        eprintln!("error: {err:#}");
        ExitCode::FAILURE
    })
}

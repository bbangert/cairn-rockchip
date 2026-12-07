//! `region-probe`: the prototype's Frigate-style region pipeline on the
//! RK3576, every pixel stage on hardware — MPP decode, RGA motion and crop
//! blits, the NPU contexts (the RK1820 card's, `--backend rknn3`, or the
//! RK3576's own, `--backend rknn2`) — and the logic ported from
//! `regionpipe/` (see `BOARD.md` beside the binary).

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
mod multi;
mod pipeline;
mod regions;
mod rga;
mod rknn2;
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
  [--backend rknn3|rknn2]
  [--model-kind auto|yolo-pp|rfdetr] [--duration SECS] [--stall-secs 10] [--tee COPY.h264] [--status-secs 30]
  [--mode frigate|hybrid|fullframe] [--startup full|tiles|none] [--cap 12] [--fps 5] [--src-fps 30]
  [--pace max|realtime] [--skip-secs S] [--max-frames N] [--labels person,car,cat,dog] [--min-score 0.5]
  [--threshold 0.7]
  rknn3: [--contexts 8 | --masks 0x01,0x02,...] [--full-masks 0x40,0x80] [--rknn3-lib PATH]
  rknn2: [--contexts 4] [--full-contexts 2] [--rknn-lib PATH]
  [--input-mem auto|mem-fd|from-fd|copy] [--ctx-init serial|parallel] [--rga-lock on|off] [--watchdog 20]
  [--heap /dev/dma_heap/system] [--cold-motion] [--out FRAMES.jsonl] [--quiet]
or, several cameras in one process sharing the pools (files only):
  region-probe --cam CLIP[:SKIP_SECS[:SRC_FPS]] [--cam ...] --model REGION.rknn ... --out DIR
  [--phase spread|same] [--startup-stagger SECS]
or: region-probe ANNEXB.h264 --selftest --model REGION.rknn [--full-model FULL.rknn] [--frames 60] [--passes 16] ...
rknn3: each .rknn needs its .weight beside it. rknn2: librknnrt .rknn files with the nine-output int8 YOLO head.
`-` or a FIFO is a live stream: paced by arrival, not --src-fps.";

/// `--backend`: which NPU runs the passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// The RK1820 card through librknn3_api.
    Rknn3,
    /// The RK3576's own NPU through librknnrt.
    Rknn2,
}

#[derive(Clone)]
pub struct Opts {
    pub backend: Backend,
    pub input: PathBuf,
    /// `--cam`: several cameras in this process; empty for the one input.
    pub cams: Vec<CamSpec>,
    /// `--phase spread`: camera i's samples offset i/N of the interval.
    pub phase_spread: bool,
    /// `--startup-stagger`: camera i starts i times this later, seconds.
    pub stagger: f64,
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
    pub rknn_lib: Option<OsString>,
    /// `--skip-secs`: where in a file the run starts.
    pub skip_secs: f64,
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

impl Opts {
    pub fn backend_name(&self) -> &'static str {
        match self.backend {
            Backend::Rknn3 => "rknn3",
            Backend::Rknn2 => "rknn2",
        }
    }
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

/// A `--cam`: its clip, where in it the camera starts, and the clip's own
/// rate when it is not `--src-fps`.
#[derive(Debug, Clone, PartialEq)]
pub struct CamSpec {
    pub clip: PathBuf,
    pub skip: f64,
    pub src_fps: Option<f64>,
}

/// `--cam CLIP[:SKIP_SECS[:SRC_FPS]]`: trailing `:number`s are the skip
/// and the rate; anything else is part of the path.
fn cam(v: &str) -> Result<CamSpec, String> {
    let bad =
        || format!("--cam {v:?}: a clip file, then :SKIP_SECS (0 or more) and :SRC_FPS if any");
    let num = |s: &str| s.parse::<f64>().ok().filter(|n| n.is_finite());
    let mut spec = CamSpec {
        clip: v.into(),
        skip: 0.0,
        src_fps: None,
    };
    if let Some((rest, last)) = v.rsplit_once(':').filter(|(p, _)| !p.is_empty()) {
        if let Some(n) = num(last) {
            match rest.rsplit_once(':').filter(|(p, _)| !p.is_empty()) {
                Some((path, skip)) if num(skip).is_some() => {
                    spec = CamSpec {
                        clip: path.into(),
                        skip: num(skip).unwrap_or(0.0),
                        src_fps: Some(n),
                    };
                }
                _ => {
                    spec.clip = rest.into();
                    spec.skip = n;
                }
            }
        }
    }
    if spec.skip < 0.0 || spec.src_fps.is_some_and(|f| f <= 0.0) || spec.clip.as_os_str() == "-" {
        return Err(bad());
    }
    Ok(spec)
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts {
        backend: Backend::Rknn3,
        input: PathBuf::new(),
        cams: Vec::new(),
        phase_spread: true,
        stagger: 0.0,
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
        rknn_lib: None,
        skip_secs: 0.0,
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
    let (mut contexts, mut full_contexts) = (None::<usize>, None::<usize>);
    let (mut explicit_masks, mut explicit_full_masks, mut explicit_kind) = (false, false, false);
    let (mut explicit_skip, mut multi_only) = (false, false);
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
                explicit_kind = o.model_kind.is_some();
            }
            "--backend" => {
                o.backend = match value()?.as_str() {
                    "rknn3" => Backend::Rknn3,
                    "rknn2" => Backend::Rknn2,
                    v => return Err(format!("--backend {v:?} (rknn3 or rknn2)")),
                }
            }
            "--skip-secs" => {
                o.skip_secs = num(value()?)?;
                explicit_skip = true;
            }
            "--cam" => o.cams.push(cam(value()?)?),
            "--phase" => {
                o.phase_spread = match value()?.as_str() {
                    "spread" => true,
                    "same" => false,
                    v => return Err(format!("--phase {v:?} (spread or same)")),
                };
                multi_only = true;
            }
            "--startup-stagger" => {
                o.stagger = num(value()?)?;
                if !(o.stagger >= 0.0 && o.stagger.is_finite()) {
                    return Err("--startup-stagger is 0 or more seconds".into());
                }
                multi_only = true;
            }
            "--full-contexts" => full_contexts = Some(num(value()?)? as usize),
            "--rknn-lib" => o.rknn_lib = Some(value()?.into()),
            "--duration" => o.duration = Some(num(value()?)?),
            "--stall-secs" => o.stall = std::time::Duration::from_secs_f64(num(value()?)?),
            "--status-secs" => o.status = std::time::Duration::from_secs_f64(num(value()?)?),
            "--tee" => o.tee = Some(value()?.into()),
            "--contexts" => contexts = Some(num(value()?)? as usize),
            "--masks" => {
                o.masks = masks(value()?)?;
                explicit_masks = true;
            }
            "--full-masks" => {
                o.full_masks = masks(value()?)?;
                explicit_full_masks = true;
            }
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
    if !o.cams.is_empty() {
        if !o.input.as_os_str().is_empty() || explicit_skip || o.tee.is_some() || o.selftest {
            return Err(
                "--cam replaces the input: no ANNEXB argument, --skip-secs (give CLIP:SKIP), --tee or --selftest"
                    .into(),
            );
        }
        if o.out.is_none() {
            return Err("--cam needs --out DIR".into());
        }
        {
            use std::os::unix::fs::FileTypeExt as _;
            if let Some(p) = o
                .cams
                .iter()
                .map(|c| &c.clip)
                .find(|p| std::fs::metadata(p).is_ok_and(|m| m.file_type().is_fifo()))
            {
                return Err(format!("--cam {}: a file, not a live stream", p.display()));
            }
        }
        // The first camera's clip stands for the run where one is needed.
        o.input = o.cams[0].clip.clone();
    } else if multi_only {
        return Err("--phase and --startup-stagger are for --cam runs".into());
    }
    {
        use std::os::unix::fs::FileTypeExt as _;
        o.live = o.cams.is_empty()
            && (o.input.as_os_str() == "-"
                || std::fs::metadata(&o.input).is_ok_and(|m| m.file_type().is_fifo()));
    }
    match o.backend {
        // As before: `--masks` wins over `--contexts` in either order.
        Backend::Rknn3 => {
            if full_contexts.is_some() || o.rknn_lib.is_some() {
                return Err("--full-contexts and --rknn-lib are --backend rknn2's".into());
            }
            if let (Some(k), false) = (contexts, explicit_masks) {
                o.masks = (0..k as u32).map(|i| 1 << (i % 8)).collect();
            }
        }
        // The runtime picks a core per run; a mask only counts a context.
        Backend::Rknn2 => {
            if explicit_masks || explicit_full_masks || o.rknn3_lib.is_some() || explicit_kind {
                return Err(
                    "--masks, --full-masks, --rknn3-lib and --model-kind are --backend rknn3's"
                        .into(),
                );
            }
            o.masks = vec![0; contexts.unwrap_or(4)];
            o.full_masks = vec![0; full_contexts.unwrap_or(2)];
        }
    }
    if !(o.skip_secs >= 0.0 && o.skip_secs.is_finite()) || (o.live && o.skip_secs > 0.0) {
        return Err("--skip-secs is a number of seconds into a file (not a live stream)".into());
    }
    if o.input.as_os_str().is_empty() || o.model.as_os_str().is_empty() {
        return Err("an Annex-B file and --model are required".into());
    }
    if !(o.fps > 0.0 && o.src_fps > 0.0) || o.masks.is_empty() || o.full_masks.is_empty() {
        return Err("--fps, --src-fps and the mask lists must be positive".into());
    }
    Ok(o)
}

/// The NPU runtime and RGA, loaded once; librga's version line is read
/// here, before any blit thread starts (its text is process-global).
fn hw(o: &Opts) -> anyhow::Result<card::Hw> {
    let runtime = match o.backend {
        Backend::Rknn3 => card::Runtime::Rknn3(rknn3::load(o.rknn3_lib.as_deref())?),
        Backend::Rknn2 => card::Runtime::Rknn2(rknn2::load(o.rknn_lib.as_deref())?),
    };
    let rga = rga::Rga::open()?;
    rga::set_lock(o.rga_lock);
    eprintln!("librga: {}", rga.version());
    Ok(card::Hw {
        runtime,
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
    } else if !opts.cams.is_empty() {
        multi::run(&opts).map(|()| ExitCode::SUCCESS)
    } else {
        run::run(&opts).map(|()| ExitCode::SUCCESS)
    };
    result.unwrap_or_else(|err| {
        eprintln!("error: {err:#}");
        ExitCode::FAILURE
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(args: &str) -> Result<Opts, String> {
        let args: Vec<String> = args.split_whitespace().map(String::from).collect();
        parse(&args)
    }

    #[test]
    fn rknn3_stays_the_default_with_its_masks() {
        let o = opts("in.h264 --model m.rknn").unwrap();
        assert_eq!(o.backend, Backend::Rknn3);
        assert_eq!(o.masks, (0..8).map(|i| 1 << i).collect::<Vec<u32>>());
        assert_eq!(o.full_masks, [0x40, 0x80]);
        let o = opts("in.h264 --model m.rknn --contexts 3").unwrap();
        assert_eq!(o.masks, [1, 2, 4]);
        // `--masks` wins in either order, as before.
        for a in ["--contexts 3 --masks 0x10", "--masks 0x10 --contexts 3"] {
            assert_eq!(
                opts(&format!("in.h264 --model m.rknn {a}")).unwrap().masks,
                [0x10]
            );
        }
        assert!(opts("in.h264 --model m.rknn --full-contexts 2").is_err());
        assert!(opts("in.h264 --model m.rknn --rknn-lib x.so").is_err());
    }

    #[test]
    fn rknn2_counts_contexts_and_refuses_the_cards_flags() {
        let o = opts("in.h264 --model r.rknn --backend rknn2 --full-model f.rknn").unwrap();
        assert_eq!(
            (o.backend, o.masks.len(), o.full_masks.len()),
            (Backend::Rknn2, 4, 2)
        );
        let o = opts(
            "in.h264 --backend rknn2 --model r.rknn --contexts 6 --full-contexts 3 \
             --rknn-lib /a/librknnrt.so --skip-secs 12.5 --pace realtime",
        )
        .unwrap();
        assert_eq!((o.masks, o.full_masks), (vec![0; 6], vec![0; 3]));
        assert_eq!(o.rknn_lib, Some("/a/librknnrt.so".into()));
        assert_eq!((o.skip_secs, o.realtime), (12.5, true));
        for bad in [
            "--masks 0x1",
            "--full-masks 0x1",
            "--rknn3-lib x",
            "--model-kind rfdetr",
        ] {
            let err = opts(&format!("in.h264 --model r.rknn --backend rknn2 {bad}")).err();
            assert!(err.is_some_and(|e| e.contains("rknn3's")), "{bad}");
        }
        assert!(opts("in.h264 --model r.rknn --backend rknn4").is_err());
        assert!(opts("in.h264 --model r.rknn --skip-secs -1").is_err());
        assert!(opts("- --model r.rknn --skip-secs 5").is_err());
    }

    #[test]
    fn cams_take_a_skip_each_and_replace_the_input() {
        let o = opts(
            "--backend rknn2 --model r.rknn --cam a.h264 --cam /b/c:d.h264:30 --cam e.h264:4.5:25 \
             --out runs/x --phase same --startup-stagger 2",
        )
        .unwrap();
        let c = |clip: &str, skip, src_fps| CamSpec {
            clip: clip.into(),
            skip,
            src_fps,
        };
        assert_eq!(
            o.cams,
            [
                c("a.h264", 0.0, None),
                c("/b/c:d.h264", 30.0, None),
                c("e.h264", 4.5, Some(25.0))
            ]
        );
        assert_eq!((o.phase_spread, o.stagger, o.live), (false, 2.0, false));
        assert!(
            opts("--model r.rknn --cam a.h264 --out d")
                .unwrap()
                .phase_spread
        );
        for bad in [
            "--model r.rknn --cam a.h264",
            "in.h264 --model r.rknn --cam a.h264 --out d",
            "--model r.rknn --cam a.h264 --out d --skip-secs 3",
            "--model r.rknn --cam a.h264:-3 --out d",
            "--model r.rknn --cam - --out d",
            "--model r.rknn --cam a.h264:3:0 --out d",
            "in.h264 --model r.rknn --phase same",
            "--model r.rknn --cam a.h264 --out d --phase odd",
        ] {
            assert!(opts(bad).is_err(), "{bad}");
        }
    }
}

# Cairn NVR (Rockchip)

Presence-detection NVR for RK3566 vagus boards (Home Assistant Green): RTSP
cameras in, events and a live UI out.

**Not released.** A group on the shipped `rk3566-tier1` profile decodes
through MPP, scales through the RGA and detects on the NPU. On a profile
of your own, decode is software unless it says `decoder: rkmpp` and
detection runs on the CPU unless it says `backend: rknn`; a YOLOX-tiny pass
at 416 takes about 650 ms there against 47 on the NPU. `backend: rknn` needs
Rockchip's `librknnrt.so`, whose licence does not permit
shipping it in the image: at first start Cairn downloads it from Rockchip's
own repository (`airockchip/rknn-toolkit2` at a pinned commit), keeps it only
if its sha256 matches the pin, and stores it as `/data/artifacts/<sha256>`;
later starts check it again and never re-download a verified file. Offline,
the UI comes up and the config error says the library is missing and why the
last download failed. While it is missing, a config with a camera on an
`rknn` profile is refused whole: **no** camera runs or records, the others
included, until a retry succeeds. A config with no camera on `rknn` at most
warns. In a hand-run container, `CAIRN_RKNN_LIBRARY` set to a file of your
own replaces the download. The image also
carries Rockchip's MPP and librga libraries and the add-on grants their device
nodes: `decoder: rkmpp` decodes through MPP and scales through the RGA, and
`decoder: auto` never picks it.

## What `rk3566-tier1` carries

Up to fifteen cameras with detection, the most accurate model the fleet's
size allows. The top of each range is the most cameras at which every
camera kept its full sample rate on the engine's three RKNN contexts, on a
Home Assistant Green at the CPU governor `performance`:

| Cameras | Model | COCO AP (INT8) |
|---|---|---|
| 1–2 | YOLOv9-m at 640 | 50.82 |
| 3–6 | YOLOv9-s at 640 | 46.18 |
| 7 | YOLOX-s at 640 | not scored here |
| 8–11 | YOLOv9-t at 640 | 37.90 |
| 12–15 | YOLOv9-t at 640×384 | 35.51, at that size |

A sixteenth camera is refused at config load. A board left at `schedutil`
may hold fewer
([`docs/evidence/rk3566-yolov9-20261205.md`](https://github.com/bbangert/cairn-rockchip/blob/main/docs/evidence/rk3566-yolov9-20261205.md)).

`rk3566-tier1-yolox` is the YOLOX ladder that had the name before: up to
thirteen cameras, YOLOX-s at 640 for up to six and YOLOX-tiny at 416 from
seven
([`docs/evidence/rk3566-capacity-20261126.md`](https://github.com/bbangert/cairn-rockchip/blob/main/docs/evidence/rk3566-capacity-20261126.md)).

## Prerequisites

- An RK3566 vagus board. Only the Home Assistant Green has run this.
- Network on the first start. The store fetches the runtime library and
  every model both shipped profiles name, whichever one a group uses:
  about 197 MB in all (the YOLOv9 models and their CPU twins 173 MB,
  YOLOX-s 10 MB, YOLOX-tiny 6 MB, the library 8 MB). Nothing is uploaded
  by hand.

## Install

1. Add `https://github.com/bbangert/cairn-rockchip` as a repository in the
   vagus store.
2. Install "Cairn NVR (Rockchip)" and place your `config.yml` in the add-on's
   config directory (mounted read-only at `/config`). vagus creates that
   directory on the first start, which therefore runs with no cameras:
   restart once the file is there. Name the shipped `rk3566-tier1` from a
   plugin group (with `allow_experimental: true`) to detect on the NPU: its
   models download at first start into `/data/artifacts`, and until its
   `.rknn` models are in place, the config is refused with an error naming
   what is missing. A YOLOv9 rung's CPU twin arrives after the engine has
   started on that first boot, so the status reads "no CPU baseline to
   judge it against" until the add-on is restarted once more
   ([`docs/evidence/rk3566-yolov9-20261205.md`](https://github.com/bbangert/cairn-rockchip/blob/main/docs/evidence/rk3566-yolov9-20261205.md)).
   See core's [profile-authoring guide](https://github.com/bbangert/cairn-nvr/blob/main/docs/profile-authoring.md). All state lives in `/data`.
3. The UI is on the host directly at port 4000 (`host_network`).

## Known open points

- Both profiles are `experimental: true`, which is why a group must say
  `allow_experimental: true` to use one: `rknn` has not finished a soak.
- Installed through vagus, the add-on has run `rknn` on the Green: started
  again after the 2026-12-05 boundary cells, it read an `rknn` infer p50 of
  87.5 and 88.5 ms
  ([`docs/evidence/rk3566-yolov9-20261205.md`](https://github.com/bbangert/cairn-rockchip/blob/main/docs/evidence/rk3566-yolov9-20261205.md)).

## Licenses

The image bundles: ONNX Runtime (MIT); Rockchip MPP (Apache-2.0, nearly
half its files alternatively MIT; built without its ION allocator, whose
header is GPLv2) and librga (Apache-2.0), each built with its own copies of MIT DRM
headers — texts at `/opt/rockchip/licenses`; and YOLOX models (Apache-2.0).
Rockchip's RKNN runtime is not redistributable and is not in the image. The
YOLOv9 models are not in the image; they are fetched from
[bbangert/cairn-models](https://github.com/bbangert/cairn-models), whose
README carries their provenance note.

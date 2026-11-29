#!/usr/bin/env python3
"""A build's COCO result on the board's NPU beside the simulator's, on the same images through the same decode.

`frames` writes the first --limit val2017 images, letterboxed as sim_coco.py feeds them, as NCHW uint8
OUT_DIR/IMAGEID.npy (rk.py's frame format) with a manifest.json; run it with venv/bin/python -I -B (cv2).
board/coco_acc.py runs them on the board. `score` decodes its chunks under both rule sets with coco_run's
code, scores them and the simulator's detections of the same images with score_coco, measures how far the
two agree, and writes board.json to --out-dir (default BOARD_OUT_DIR); STEM is the simulator's
reference-rules stem, STEM-core its core one. Placements come from the annotation sizes; `frames` checks
that they are prepare's. A board run of another .rknn than the simulator's build is refused unless --allow-other-build;
frames padded or prepared otherwise than the simulator ran them, and a rule set's result of another simulator build or
without every board image, are always refused.
Run `score` with work/mit/venv/bin/python -I -B (pycocotools).
usage: board_coco.py frames OUT_DIR [--limit 500] [--size 640 | --size W,H]
       board_coco.py score BOARD_OUT_DIR --sim STEM [--out-dir DIR] [--workers 6] [--allow-other-build]
"""
import argparse, collections, contextlib, glob, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # python -I leaves the script directory off sys.path

import coco_run, onnx_proof, score_coco, sim_coco
from decode_split import RULES, parse_size, placement

NAMES = tuple(f"{k}{i}" for i in range(3) for k in ("box", "cls"))  # board/coco_acc.py's, in decode's order
CONF, MATCH_IOU = 0.25, 0.9


def frames(out_dir, limit, size):
    if os.path.isdir(out_dir) and os.listdir(out_dir):
        sys.exit(f"{out_dir} is not empty")
    os.makedirs(out_dir, exist_ok=True)
    images = coco_run._images(sim_coco.ANN, limit)
    for im in images:
        canvas, p = coco_run.prepare(os.path.join(sim_coco.COCO, "val2017", im["file_name"]), size,
                                     sim_coco.MODE, sim_coco.RESAMPLE)
        # `score` recomputes this from the annotation record and never sees the JPEG
        if p != placement(im["width"], im["height"], size, sim_coco.MODE):
            sys.exit(f"image {im['id']}: decoded size {p.src_w}x{p.src_h}, annotated {im['width']}x{im['height']}")
        np.save(os.path.join(out_dir, f"{im['id']:012d}.npy"), np.ascontiguousarray(canvas.transpose(2, 0, 1)[None]))
    sim_coco.write_json(os.path.join(out_dir, "manifest.json"), {
        "images": [im["id"] for im in images], "size": list(size), "mode": sim_coco.MODE,
        "resample": sim_coco.RESAMPLE, "pad": coco_run.PAD, "layout": "NCHW uint8 (1, 3, H, W)"})
    return images


def board_chunks(d):
    paths = sorted(p for p in glob.glob(os.path.join(d, "[0-9]*.npz")) if not p.endswith(".tmp.npz"))
    if not paths:
        sys.exit(f"{d}: no chunk .npz files")
    return paths


def chunk_tensors(path):
    """-> [(image id, {name: tensor})] in id order."""
    with np.load(path) as z:
        by = collections.defaultdict(dict)
        for k in z.files:
            stem, name = k.rsplit("_", 1)
            by[int(stem)][name] = z[k]
    for i, t in by.items():
        if set(t) != set(NAMES):
            sys.exit(f"{path}: image {i} has outputs {sorted(t)}, want {list(NAMES)}")
    return sorted(by.items())


def board_ids(paths):
    ids = []
    for p in paths:
        with np.load(p) as z:
            ids += sorted({int(k.rsplit("_", 1)[0]) for k in z.files})
    return ids


def subset(d, ids):
    keep = np.isin(d.image_id, ids)
    return score_coco.Detections(d.image_id[keep], d.class_id[keep], d.score[keep], d.box[keep],
                                 np.asarray(sorted(ids), np.int64))


def _iou(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(axis=2)
    area = lambda r: np.clip(r[:, 2] - r[:, 0], 0, None) * np.clip(r[:, 3] - r[:, 1], 0, None)
    union = area(a)[:, None] + area(b)[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0)


def _matched(a, b, conf, iou):
    """-> per detection of `a` at >= conf: whether `b` has one of its image and class at >= iou, and the score
    difference to the best-overlapping such one (nan when none)."""
    ka, kb = a.score >= conf, b.score >= conf
    ai, ac, ascore, abox = a.image_id[ka], a.class_id[ka], a.score[ka].astype(np.float64), a.box[ka].astype(np.float64)
    groups = collections.defaultdict(list)
    for j, key in enumerate(zip(b.image_id[kb].tolist(), b.class_id[kb].tolist())):
        groups[key].append(j)
    bbox, bscore = b.box[kb].astype(np.float64), b.score[kb].astype(np.float64)
    hit, diff = np.zeros(len(ascore), bool), np.full(len(ascore), np.nan)
    for i, key in enumerate(zip(ai.tolist(), ac.tolist())):
        js = groups.get(key)
        if js:
            ov = _iou(abox[i:i + 1], bbox[js])[0]
            best = int(ov.argmax())
            if ov[best] >= iou:
                hit[i], diff[i] = True, abs(ascore[i] - bscore[js[best]])
    return hit, diff


def agreement(board, sim, conf=CONF, iou=MATCH_IOU):
    """Both sides are cut at score >= conf first: n_* count what is left, and a detection whose twin scores under
    the cut has no match. A match is a detection of the same image and class on the other side at IoU >= iou; score
    differences are taken over the simulator's matched detections, each against its best-overlapping board one."""
    s_hit, s_diff = _matched(sim, board, conf, iou)
    b_hit, _ = _matched(board, sim, conf, iou)
    d = s_diff[s_hit]
    frac = lambda h: round(float(h.mean()), 4) if len(h) else None
    return {"conf": conf, "iou": iou, "n_sim": int(len(s_hit)), "n_board": int(len(b_hit)),
            "sim_matched": frac(s_hit), "board_matched": frac(b_hit),
            "score_diff_median": round(float(np.median(d)), 5) if len(d) else None,
            "score_diff_max": round(float(d.max()), 5) if len(d) else None}


def check_runs(run, meta, sim_images, ids, allow_other_build):
    want = (meta.get("build") or {}).get("rknn_sha256")
    same = want is not None and run.get("model_sha256") == want  # two missing hashes are not one build
    if not same and not allow_other_build:
        sys.exit(f"the board ran {run.get('model')} ({str(run.get('model_sha256'))[:12]}), the simulator scored "
                 f"build {str(want)[:12]}; pass --allow-other-build to compare them anyway")
    if run.get("frames") is not None and run["frames"] != len(ids):
        sys.exit(f"run.json counts {run['frames']} frames, the chunks hold {len(ids)}")
    if len(set(ids)) != len(ids):
        sys.exit("an image appears in more than one chunk")
    extra = sorted(set(ids) - set(sim_images.tolist()))
    if extra:
        sys.exit(f"{len(extra)} board images were not run by the simulator, e.g. {extra[:3]}")
    fm = run.get("frames_manifest")
    if not fm:
        sys.exit("run.json has no frames manifest: copy manifest.json from `frames` into the frames directory "
                 "before board/coco_acc.py, so the preparation can be checked")
    if (tuple(fm["size"]) != coco_run._wh(meta["size"]) or fm["mode"] != meta["mode"]
               or fm["resample"] != meta["resample"]):
        sys.exit(f"frames were prepared at {fm['size']} {fm['mode']} {fm['resample']}, the simulator ran "
                 f"{meta['size']} {meta['mode']} {meta['resample']}")
    # the simulator's meta does not record its padding: prepare's constant is what it fed
    if "pad" not in fm:
        sys.exit("the frames manifest records no pad value, so the letterbox padding cannot be checked; "
                 "rerun `frames`")
    if fm["pad"] != coco_run.PAD:
        sys.exit(f"frames were padded with {fm['pad']}, the simulator pads with {coco_run.PAD}")
    return same


def check_rule_sets(st, sims, metas, ids):
    """Every rule set's simulator result is one build with the reference's and covers the board images. Each rule
    set has its own .meta.json, with the build fields; the npz holds only detections and the image list."""
    ident = lambda m: {"rknn_sha256": (m.get("build") or {}).get("rknn_sha256"), "rknn_sha256s": m.get("rknn_sha256s")}
    want = ident(metas["reference"])
    for r in RULES:
        if r == "reference":
            continue
        have = ident(metas[r])
        if have != want:
            sys.exit(f"{st[r]}.meta.json is another simulator build than {st['reference']}.meta.json "
                     f"({have} against {want}); rerun sim_coco.py for every rule set")
        missing = sorted(set(ids) - set(sims[r].images.tolist()))
        if missing:
            sys.exit(f"{st[r]}.npz lacks {len(missing)} board images, e.g. {missing[:3]}; "
                     "they would count as no detections")


def decode_board(paths, ann, size, logits, workers):
    """-> {rules: Detections} over every frame in the chunks, through coco_run._post as the simulator's run."""
    done = {r: {"ids": [], "box": [], "score": [], "cls": []} for r in RULES}
    seen = []

    def collect(res):
        image_id, dets, _dt = res
        for r, (box, score, cls) in dets.items():
            done[r]["ids"].append(np.full(len(score), image_id, np.int64))
            done[r]["box"].append(box)
            done[r]["score"].append(score)
            done[r]["cls"].append(cls)

    pending = collections.deque()
    with coco_run._worker_pool(workers) if workers > 1 else contextlib.nullcontext() as pool:
        for path in paths:
            for image_id, t in chunk_tensors(path):
                im = ann[image_id]
                p = placement(im["width"], im["height"], size, sim_coco.MODE)
                job = (image_id, p, size, onnx_proof.scoring_outputs(t, logits), RULES)
                seen.append(image_id)
                if pool is None:
                    collect(coco_run._post(job))
                else:
                    pending.append(pool.submit(coco_run._post, job))
                    while len(pending) > 2 * workers:
                        collect(pending.popleft().result())
        while pending:
            collect(pending.popleft().result())
    cat = lambda d, k, shape, dt: np.concatenate(d[k]) if d[k] else np.empty(shape, dt)
    return {r: score_coco.Detections(cat(d, "ids", (0,), np.int64), cat(d, "cls", (0,), np.int64),
                                     cat(d, "score", (0,), np.float32), cat(d, "box", (0, 4), np.float32),
                                     np.asarray(sorted(seen), np.int64)) for r, d in done.items()}


def _ap(r):
    return {k: r[k] for k in ("AP", "AP50", "AP75", "n_images", "n_detections")}


def score(board_dir, stem, out_dir, workers, allow_other_build):
    st = {r: stem + ("" if r == "reference" else f"-{r}") for r in RULES}
    sims = {r: score_coco.load_detections(s + ".npz") for r, s in st.items()}
    metas = {r: json.load(open(s + ".meta.json")) for r, s in st.items()}
    meta = metas["reference"]
    run = json.load(open(os.path.join(board_dir, "run.json")))
    paths = board_chunks(board_dir)
    ids = board_ids(paths)
    same = check_runs(run, meta, sims["reference"].images, ids, allow_other_build)
    check_rule_sets(st, sims, metas, ids)
    with open(sim_coco.ANN) as f:
        ann = {im["id"]: im for im in json.load(f)["images"]}
    size = coco_run._wh(meta["size"])
    boards = decode_board(paths, ann, size, meta["logits"], workers)
    os.makedirs(out_dir, exist_ok=True)
    rec = {"subset": {"n_images": len(ids), "first_id": min(ids), "last_id": max(ids)},
           "sim": {"stem": os.path.basename(stem), "build": (meta.get("build") or {}).get("name"),
                   "rknn_sha256": (meta.get("build") or {}).get("rknn_sha256"),
                   # a resumed simulator run can span rebuilds; more than one entry makes same_build weaker
                   "rknn_sha256s": meta.get("rknn_sha256s")},
           "same_build": same, "board_run": run, "rules": {}}
    for r in RULES:
        tail = "" if r == "reference" else f"-{r}"
        bp, sp = os.path.join(out_dir, f"board{tail}.npz"), os.path.join(out_dir, f"sim{tail}.npz")
        score_coco.save_detections(bp, *boards[r])
        score_coco.save_detections(sp, *subset(sims[r], ids))
        # scored as reloaded: the simulator's were, and the save rounds boxes to float32; agreement cuts both at CONF
        b, s = score_coco.load_detections(bp), score_coco.load_detections(sp)
        rec["rules"][r] = {"board": _ap(score_coco.evaluate(sim_coco.ANN, b)),
                           "sim": _ap(score_coco.evaluate(sim_coco.ANN, s)), "agreement": agreement(b, s)}
    sim_coco.write_json(os.path.join(out_dir, "board.json"), rec)
    f = score_coco._fmt
    print(f"{rec['sim']['build']} on {len(ids)} images (ids {min(ids)}..{max(ids)}), same build: {same}")
    print(f"{'rules':<10} {'AP b/s':>13} {'AP50 b/s':>13} {'AP75 b/s':>13} {'sim->b':>7} {'b->sim':>7} "
          f"{'|ds| med':>9} {'max':>7}")
    for r, x in rec["rules"].items():
        g = x["agreement"]
        pair = lambda k: f"{f(x['board'][k])}/{f(x['sim'][k])}"
        num = lambda v, w, fmt: f"{'n/a':>{w}}" if v is None else f"{v:>{w}{fmt}}"
        print(f"{r:<10} {pair('AP'):>13} {pair('AP50'):>13} {pair('AP75'):>13} {num(g['sim_matched'], 7, '.4f')} "
              f"{num(g['board_matched'], 7, '.4f')} {num(g['score_diff_median'], 9, '.4f')} "
              f"{num(g['score_diff_max'], 7, '.4f')}")
    return rec


def _size(text):
    return parse_size(text.replace(",", "x"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("usage:")[0].strip())
    sub = ap.add_subparsers(dest="cmd", required=True)
    fr = sub.add_parser("frames")
    fr.add_argument("out_dir")
    fr.add_argument("--limit", type=onnx_proof.positive_int, default=500)
    fr.add_argument("--size", type=_size, default=(640, 640))
    sc = sub.add_parser("score")
    sc.add_argument("board_dir")
    sc.add_argument("--sim", required=True)
    sc.add_argument("--out-dir")
    sc.add_argument("--workers", type=int, default=6)
    sc.add_argument("--allow-other-build", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "frames":
        return frames(os.path.abspath(a.out_dir), a.limit, a.size)
    return score(a.board_dir, a.sim, a.out_dir or a.board_dir, a.workers, a.allow_other_build)


if __name__ == "__main__":
    main()

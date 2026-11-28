#!/usr/bin/env python3
"""Board side of board_coco.py: the frames it wrote, through the NPU, outputs fetched as float as the shipping
host fetches them. Only box0..2 and cls0..2 are kept, bound by output name (the model also has sum*). Chunks of
--chunk frames land in OUT_DIR as NNNN.npz, keys IMAGEID_NAME; a rerun skips the chunks already there. run.json,
written last, records the model, the runtime and the outputs. Prints one JSON line. stdlib + numpy + rk.py.
usage: coco_acc.py MODEL.rknn FRAMES_DIR OUT_DIR [--chunk 25]
"""
import argparse, hashlib, json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = tuple(f"{k}{i}" for i in range(3) for k in ("box", "cls"))


def frames(d):
    return sorted(f for f in os.listdir(d) if f.endswith(".npy"))


def chunks(files, n):
    return [files[i:i + n] for i in range(0, len(files), n)]


def keys(files):
    return {f"{os.path.splitext(f)[0]}_{n}" for f in files for n in NAMES}


def select(outs):
    """outs: rk Attr.d() records -> {name: output index} for NAMES; never by position, which a rebuild may change."""
    names = [o["name"] for o in outs]
    missing = [n for n in NAMES if n not in names]
    dup = sorted({n for n in NAMES if names.count(n) > 1})
    if missing or dup:
        raise SystemExit(f"model outputs {names}: missing {missing}, duplicated {dup}")
    return {n: names.index(n) for n in NAMES}


def write_npz(path, arrays):
    tmp = path[:-4] + ".tmp.npz"  # a name already ending .npz, so np.savez writes it as given
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def run_chunk(m, frames_dir, files, idx, load):
    out, ms = {}, []
    for f in files:
        x = load(os.path.join(frames_dir, f), m)
        if x.shape != (1, m.h, m.w, 3):
            raise SystemExit(f"{f}: {x.shape} as NHWC, the model takes (1, {m.h}, {m.w}, 3)")
        m.set_input(x)
        t = time.perf_counter()
        m.run()
        ms.append((time.perf_counter() - t) * 1e3)
        res = m.fetch_float()
        stem = os.path.splitext(f)[0]
        out.update({f"{stem}_{n}": np.asarray(res[i], np.float32) for n, i in idx.items()})
    return out, ms


def run(m, frames_dir, out_dir, chunk, load):
    """-> (frame count, chunks run now, run ms of the frames run now)."""
    idx = select([a.d() for a in m.outs])
    files = frames(frames_dir)
    if not files:
        raise SystemExit(f"{frames_dir}: no .npy frames")
    os.makedirs(out_dir, exist_ok=True)
    ran, ms = 0, []
    for k, part in enumerate(chunks(files, chunk)):
        path = os.path.join(out_dir, f"{k:04d}.npz")
        if os.path.exists(path):
            with np.load(path) as z:
                have = set(z.files)
            if have != keys(part):
                raise SystemExit(f"{path} holds other frames than chunk {k} of {frames_dir} at --chunk {chunk}; "
                                 "remove OUT_DIR to start over")
            continue
        out, t = run_chunk(m, frames_dir, part, idx, load)
        write_npz(path, out)
        ran, ms = ran + 1, ms + t
    return len(files), ran, ms


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("usage:")[0].strip())
    ap.add_argument("model")
    ap.add_argument("frames")
    ap.add_argument("out")
    ap.add_argument("--chunk", type=int, default=25)
    a = ap.parse_args(argv)
    if a.chunk < 1:
        ap.error("--chunk must be at least 1")
    sys.path.insert(0, HERE)
    import rk  # loads librknnrt at import

    m = rk.Model(a.model)
    try:
        info = m.info()
        n, ran, ms = run(m, a.frames, a.out, a.chunk, rk.nhwc)
        outs = [{**o.d(), "qnt_type": o.qnt_type, "fl": o.fl} for o in m.outs if o.name.decode() in NAMES]
    finally:
        m.close()
    manifest = os.path.join(a.frames, "manifest.json")
    rec = {"model": os.path.basename(a.model), "model_sha256": sha256(a.model), "api": info["api"], "drv": info["drv"],
           "inputs": info["inputs"], "outputs": outs, "frames": n, "chunk": a.chunk,
           "frames_manifest": json.load(open(manifest)) if os.path.exists(manifest) else None,
           # informational: rknn_run alone, over the frames this invocation ran
           "run_ms_p50": round(float(np.percentile(ms, 50)), 2) if ms else None, "run_ms_n": len(ms)}
    path = os.path.join(a.out, "run.json")
    with open(path + ".tmp", "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(path + ".tmp", path)
    print(json.dumps({"model": rec["model"], "frames": n, "chunks_run": ran, "run_ms_p50": rec["run_ms_p50"],
                      "out": a.out}), flush=True)
    return rec


if __name__ == "__main__":
    main()

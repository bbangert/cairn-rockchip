#!/usr/bin/env python3
"""Board side of board_coco.py: the frames it wrote, through the NPU, outputs fetched as float as the shipping
host fetches them. Only box0..2 and cls0..2 are kept, bound by output name (the model also has sum*). Chunks of
--chunk frames land in OUT_DIR as NNNN.npz, keys IMAGEID_NAME; a rerun skips the chunks already there, and
refuses an OUT_DIR started under another model, --chunk or frames (config.json, written before the first chunk).
run.json, written last, records the model, the runtime and the outputs. Prints one JSON line.
stdlib + numpy + rk.py.
usage: coco_acc.py MODEL.rknn FRAMES_DIR OUT_DIR [--chunk 25]
"""
import argparse, glob, hashlib, json, os, sys, time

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


def frames_digest(d):
    """Over each frame's name and content hash, in block reads: a replaced file under the same name is another frame."""
    h = hashlib.sha256()
    for f in frames(d):
        fh = hashlib.sha256()
        with open(os.path.join(d, f), "rb") as fp:
            for block in iter(lambda: fp.read(1 << 20), b""):
                fh.update(block)
        h.update(f"{f}\0{fh.hexdigest()}\n".encode())
    return h.hexdigest()


def fingerprint(blob, frames_dir, chunk):
    """What the chunks depend on; a resume under anything else would mix two models (or framings) in one run."""
    names = frames_digest(frames_dir)
    manifest = os.path.join(frames_dir, "manifest.json")
    return {"model_sha256": hashlib.sha256(blob).hexdigest(), "chunk": chunk, "frames_sha256": names,
            "frames_manifest": json.load(open(manifest)) if os.path.exists(manifest) else None}


def check_marker(out_dir, fp):
    marker = os.path.join(out_dir, "config.json")
    if os.path.exists(marker):
        with open(marker) as f:
            old = json.load(f)
        if old != fp:
            diff = {k: (old.get(k), fp.get(k)) for k in sorted(set(old) | set(fp)) if old.get(k) != fp.get(k)}
            raise SystemExit(f"{out_dir} was started under other settings (recorded, now): {diff}; "
                             "remove OUT_DIR to start over")
    elif glob.glob(os.path.join(out_dir, "[0-9]*.npz")):
        raise SystemExit(f"{out_dir} holds chunks but no config.json to say which model made them; "
                         "remove OUT_DIR to start over")
    else:
        write_json(marker, fp)


def write_json(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def run(m, frames_dir, out_dir, chunk, load, fp):
    """-> (frame count, chunks run now, run ms of the frames run now)."""
    idx = select([a.d() for a in m.outs])
    files = frames(frames_dir)
    if not files:
        raise SystemExit(f"{frames_dir}: no .npy frames")
    os.makedirs(out_dir, exist_ok=True)
    check_marker(out_dir, fp)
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
        fp = fingerprint(m.blob, a.frames, a.chunk)  # the bytes loaded, not the path as it is after the run
        n, ran, ms = run(m, a.frames, a.out, a.chunk, rk.nhwc, fp)
        outs = [{**o.d(), "qnt_type": o.qnt_type, "fl": o.fl} for o in m.outs if o.name.decode() in NAMES]
    finally:
        m.close()
    rec = {"model": os.path.basename(a.model), "model_sha256": fp["model_sha256"], "api": info["api"], "drv": info["drv"],
           "inputs": info["inputs"], "outputs": outs, "frames": n, "chunk": a.chunk,
           "frames_manifest": fp["frames_manifest"],
           # informational: rknn_run alone, over the frames this invocation ran
           "run_ms_p50": round(float(np.percentile(ms, 50)), 2) if ms else None, "run_ms_n": len(ms)}
    write_json(os.path.join(a.out, "run.json"), rec)
    print(json.dumps({"model": rec["model"], "frames": n, "chunks_run": ran, "run_ms_p50": rec["run_ms_p50"],
                      "out": a.out}), flush=True)
    return rec


if __name__ == "__main__":
    main()

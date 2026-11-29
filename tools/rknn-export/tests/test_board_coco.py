import hashlib
import json
import os
import sys

import numpy as np
import pytest

import board_coco
import coco_run
from decode_split import BINS, placement
from score_coco import Detections, load_detections

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "board"))
import coco_acc  # noqa: E402

SIZE = 64


def tensors(hit, score=0.9):
    """box0, cls0, ...: with `hit`, one class-7 box at input pixels [12, 12, 44, 44]."""
    out = []
    for stride in (8, 16, 32):
        g = SIZE // stride
        box = np.zeros((1, 4 * BINS, g, g), np.float32)
        cls = np.zeros((1, 80, g, g), np.float32)
        if hit and stride == 8:
            for side in range(4):
                box[0, side * BINS + 2, 3, 3] = 40
            cls[0, 7, 3, 3] = score
        out += [box, cls]
    return out


def dets(rows, images):
    """rows: (image_id, class_id, score, x1, y1, x2, y2)."""
    a = np.array(rows, np.float64).reshape(-1, 7)
    return Detections(a[:, 0].astype(np.int64), a[:, 1].astype(np.int64), a[:, 2].astype(np.float32),
                      a[:, 3:].astype(np.float32), np.array(images, np.int64))


def test_frames_are_prepares_canvas_as_nchw_with_a_batch_axis(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    coco = tmp_path / "coco"
    (coco / "val2017").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for name in ("a.png", "b.png"):
        cv2.imwrite(str(coco / "val2017" / name), rng.integers(0, 256, (64, 128, 3), np.uint8))
    ann = tmp_path / "ann.json"
    ann.write_text(json.dumps({"images": [{"id": 7, "file_name": "b.png", "width": 128, "height": 64},
                                          {"id": 2, "file_name": "a.png", "width": 128, "height": 64}]}))
    monkeypatch.setattr(board_coco.sim_coco, "COCO", str(coco))
    monkeypatch.setattr(board_coco.sim_coco, "ANN", str(ann))
    out = tmp_path / "frames"
    board_coco.main(["frames", str(out), "--limit", "2", "--size", "96,64"])
    assert sorted(os.listdir(out)) == ["000000000002.npy", "000000000007.npy", "manifest.json"]
    x = np.load(out / "000000000002.npy")
    assert x.shape == (1, 3, 64, 96) and x.dtype == np.uint8
    canvas, _ = coco_run.prepare(str(coco / "val2017" / "a.png"), (96, 64), "origin", "bilinear-cv2")
    assert np.array_equal(x[0].transpose(1, 2, 0), canvas)
    m = json.load(open(out / "manifest.json"))
    assert m["images"] == [2, 7] and m["size"] == [96, 64] and m["pad"] == 114
    assert (m["mode"], m["resample"]) == ("origin", "bilinear-cv2")
    with pytest.raises(SystemExit, match="not empty"):
        board_coco.main(["frames", str(out), "--limit", "1", "--size", "96,64"])


def test_frames_refuses_an_image_whose_annotated_size_is_not_its_own(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    (tmp_path / "val2017").mkdir()
    cv2.imwrite(str(tmp_path / "val2017" / "a.png"), np.zeros((64, 128, 3), np.uint8))
    ann = tmp_path / "ann.json"
    ann.write_text(json.dumps({"images": [{"id": 1, "file_name": "a.png", "width": 64, "height": 128}]}))
    monkeypatch.setattr(board_coco.sim_coco, "COCO", str(tmp_path))
    monkeypatch.setattr(board_coco.sim_coco, "ANN", str(ann))
    with pytest.raises(SystemExit, match="annotated 64x128"):
        board_coco.frames(str(tmp_path / "f"), None, (64, 64))


class Attr:
    qnt_type, fl = 0, 0

    def __init__(self, name):
        self.name = name.encode()

    def d(self):
        return {"name": self.name.decode()}


class FakeModel:
    """Outputs in a scrambled order with sum* among them; each tensor carries its output index."""
    order = ["sum0", "cls2", "box0", "sum1", "cls0", "box2", "box1", "cls1", "sum2"]

    def __init__(self, order=None, blob=b"model-a"):
        self.blob = blob
        self.outs = [Attr(n) for n in (order or self.order)]
        self.h, self.w, self.runs = SIZE, SIZE, 0

    def set_input(self, x):
        self.x = x

    def info(self):
        return {"api": "api", "drv": "drv", "inputs": []}

    def close(self):
        pass

    def run(self):
        self.runs += 1

    def fetch_float(self):
        return [np.full((1, 2), i + int(self.x[0, 0, 0, 0]), np.float32) for i in range(len(self.outs))]


def load(path, m):
    return np.load(path).transpose(0, 2, 3, 1)


def write_frames(d, ids):
    d.mkdir()
    for i in ids:
        np.save(d / f"{i:012d}.npy", np.full((1, 3, SIZE, SIZE), i, np.uint8))


def fp_of(m, tmp_path, chunk):
    return coco_acc.fingerprint(m.blob, str(tmp_path / "f"), chunk)


def test_outputs_are_bound_by_name_and_sum_is_dropped():
    idx = coco_acc.select([a.d() for a in FakeModel().outs])
    assert list(idx) == list(coco_acc.NAMES) and idx["box0"] == 2 and idx["cls2"] == 1
    with pytest.raises(SystemExit, match=r"missing \['cls1'\]"):
        coco_acc.select([{"name": n} for n in ("box0", "cls0", "box1", "box2", "cls2")])
    with pytest.raises(SystemExit, match=r"duplicated \['box0'\]"):
        coco_acc.select([{"name": n} for n in coco_acc.NAMES + ("box0",)])


def test_chunks_hold_the_six_outputs_by_image_and_a_rerun_resumes(tmp_path):
    write_frames(tmp_path / "f", (3, 1, 2))
    (tmp_path / "f" / "manifest.json").write_text("{}")
    out = tmp_path / "o"
    m = FakeModel()
    assert coco_acc.run(m, str(tmp_path / "f"), str(out), 2, load, fp_of(m, tmp_path, 2))[:2] == (3, 2)
    assert sorted(os.listdir(out)) == ["0000.npz", "0001.npz", "config.json"]
    with np.load(out / "0000.npz") as z:
        assert sorted(z.files) == sorted(f"00000000000{i}_{n}" for i in (1, 2) for n in coco_acc.NAMES)
        assert z["000000000002_cls2"].dtype == np.float32
        assert z["000000000002_cls2"][0, 0] == 1 + 2 and z["000000000001_box1"][0, 0] == 6 + 1
    os.remove(out / "0001.npz")
    m = FakeModel()
    n, ran, ms = coco_acc.run(m, str(tmp_path / "f"), str(out), 2, load, fp_of(m, tmp_path, 2))
    assert (n, ran, m.runs, len(ms)) == (3, 1, 1, 1)
    with np.load(out / "0001.npz") as z:
        assert sorted(z.files) == sorted(f"000000000003_{n}" for n in coco_acc.NAMES)
    assert not [f for f in os.listdir(out) if "tmp" in f]
    with pytest.raises(SystemExit, match="other settings"):
        coco_acc.run(FakeModel(), str(tmp_path / "f"), str(out), 3, load, fp_of(m, tmp_path, 3))
    coco_acc.write_npz(str(out / "0001.npz"), {"000000000009_box0": np.zeros(1)})
    with pytest.raises(SystemExit, match="other frames"):
        coco_acc.run(FakeModel(), str(tmp_path / "f"), str(out), 2, load, fp_of(m, tmp_path, 2))
    os.remove(out / "config.json")
    with pytest.raises(SystemExit, match="no config.json"):
        coco_acc.run(FakeModel(), str(tmp_path / "f"), str(out), 2, load, fp_of(m, tmp_path, 2))


def test_a_resume_under_another_model_chunk_or_frames_is_refused(tmp_path):
    write_frames(tmp_path / "f", (1, 2, 3))
    out, f = str(tmp_path / "o"), str(tmp_path / "f")
    a, b = FakeModel(blob=b"model-a"), FakeModel(blob=b"model-b")
    coco_acc.run(a, f, out, 2, load, fp_of(a, tmp_path, 2))
    os.remove(os.path.join(out, "0001.npz"))
    with pytest.raises(SystemExit, match="model_sha256") as e:
        coco_acc.run(b, f, out, 2, load, fp_of(b, tmp_path, 2))
    assert hashlib.sha256(b"model-a").hexdigest() in str(e.value) and hashlib.sha256(b"model-b").hexdigest() in str(e.value)
    assert b.runs == 0 and not os.path.exists(os.path.join(out, "0001.npz"))
    np.save(os.path.join(f, "000000000004.npy"), np.full((1, 3, SIZE, SIZE), 4, np.uint8))
    with pytest.raises(SystemExit, match="frames_sha256"):
        coco_acc.run(a, f, out, 2, load, fp_of(a, tmp_path, 2))
    os.remove(os.path.join(f, "000000000004.npy"))
    a2 = FakeModel(blob=b"model-a")
    assert coco_acc.run(a2, f, out, 2, load, fp_of(a2, tmp_path, 2))[:2] == (3, 1) and a2.runs == 1


def test_a_frame_replaced_under_the_same_name_refuses_the_resume(tmp_path):
    write_frames(tmp_path / "f", (1, 2, 3))
    out, f = str(tmp_path / "o"), str(tmp_path / "f")
    a = FakeModel()
    before = fp_of(a, tmp_path, 2)
    coco_acc.run(a, f, out, 2, load, before)
    os.remove(os.path.join(out, "0001.npz"))
    np.save(os.path.join(f, "000000000002.npy"), np.full((1, 3, SIZE, SIZE), 99, np.uint8))
    after = fp_of(a, tmp_path, 2)
    assert after["frames_sha256"] != before["frames_sha256"]
    with pytest.raises(SystemExit, match="frames_sha256"):
        coco_acc.check_marker(out, after)


def test_main_pins_run_json_and_hashes_the_bytes_loaded(tmp_path, monkeypatch):
    fake = type(sys)("rk")
    fake.Model, fake.nhwc = lambda path: FakeModel(blob=open(path, "rb").read()), load
    monkeypatch.setitem(sys.modules, "rk", fake)
    write_frames(tmp_path / "f", (1, 2))
    manifest = {"size": [SIZE, SIZE], "mode": "origin", "resample": "bilinear-cv2"}
    (tmp_path / "f" / "manifest.json").write_text(json.dumps(manifest))
    model = tmp_path / "m.rknn"
    model.write_bytes(b"model-a")
    out = tmp_path / "o"
    rec = coco_acc.main([str(model), str(tmp_path / "f"), str(out), "--chunk", "1"])
    assert json.load(open(out / "run.json")) == rec
    assert rec["model"] == "m.rknn" and rec["model_sha256"] == hashlib.sha256(b"model-a").hexdigest()
    assert rec["frames_manifest"] == manifest and rec["frames"] == 2 and rec["chunk"] == 1
    assert sorted(o["name"] for o in rec["outputs"]) == sorted(coco_acc.NAMES)
    model.write_bytes(b"model-b")
    with pytest.raises(SystemExit, match="other settings"):
        coco_acc.main([str(model), str(tmp_path / "f"), str(out), "--chunk", "1"])
    assert json.load(open(out / "run.json")) == rec


def test_a_frame_of_another_size_than_the_model_takes_is_refused(tmp_path):
    write_frames(tmp_path / "f", (1,))
    m = FakeModel()
    m.h = 32
    with pytest.raises(SystemExit, match="takes"):
        coco_acc.run(m, str(tmp_path / "f"), str(tmp_path / "o"), 2, load, fp_of(m, tmp_path, 2))


def test_sim_detections_are_cut_to_the_board_images():
    d = dets([(1, 0, 0.5, 0, 0, 1, 1), (2, 0, 0.5, 0, 0, 1, 1), (3, 1, 0.5, 0, 0, 1, 1)], [1, 2, 3, 4])
    s = board_coco.subset(d, [3, 1])
    assert s.image_id.tolist() == [1, 3] and s.class_id.tolist() == [0, 1] and s.images.tolist() == [1, 3]


def test_agreement_matches_by_image_class_and_iou():
    sim = dets([(1, 0, 0.80, 0, 0, 10, 10),     # two sim rows overlap the one board row; each is scored against it
                (1, 0, 0.60, 0, 0, 10, 9.5),    # IoU 0.95: matched, off by 0.18
                (1, 1, 0.26, 20, 20, 30, 30),   # board's twin scores 0.24: under the cut, so no match
                (2, 5, 0.50, 0, 0, 10, 10),     # nothing on the board side
                (2, 0, 0.10, 50, 50, 60, 60)],  # under the cut: not counted
               [1, 2])
    board = dets([(1, 0, 0.78, 0, 0, 10, 10),
                  (1, 1, 0.24, 20, 20, 30, 30),
                  (2, 3, 0.70, 0, 0, 10, 10),   # two board rows that match nothing
                  (2, 3, 0.60, 40, 40, 50, 50)],
                 [1, 2])
    g = board_coco.agreement(board, sim)
    assert (g["n_sim"], g["n_board"]) == (4, 3)
    assert g["sim_matched"] == 0.5 and g["board_matched"] == pytest.approx(1 / 3, abs=1e-4)
    assert g["score_diff_median"] == pytest.approx(0.10, abs=1e-4)
    assert g["score_diff_max"] == pytest.approx(0.18, abs=1e-4)


IDS, SRC = (3, 5, 9, 11), (128, 64)


@pytest.fixture
def scoring(tmp_path, monkeypatch):
    """A simulator result over IDS from coco_run.run, and a board run over all but the last id of the same tensors."""
    w, h = SRC
    ann = tmp_path / "ann.json"
    ann.write_text(json.dumps({
        "images": [{"id": i, "file_name": f"{i}.jpg", "width": w, "height": h} for i in IDS],
        # input [12, 12, 44, 44] at scale 0.5 in origin mode: xywh [24, 24, 64, 40] in the source; image 5 is empty
        "annotations": [{"id": n + 1, "image_id": i, "category_id": 8, "bbox": [24, 24, 64, 40], "area": 2560,
                         "iscrowd": 0} for n, i in enumerate(IDS) if i != 5],
        "categories": [{"id": 8, "name": "truck"}]}))
    monkeypatch.setattr(board_coco.sim_coco, "ANN", str(ann))
    stem = str(tmp_path / "sim" / "b-sim-origin-bilinear-cv2")
    os.makedirs(os.path.dirname(stem))
    prep = lambda path, size, mode, resample: (np.full((SIZE, SIZE, 3), int(os.path.basename(path)[:-4]), np.uint8),
                                               placement(w, h, size, mode))
    coco_run.run(lambda c: tensors(hit=c[0, 0, 0] != 5), "/imgs", str(ann), SIZE, "origin", "bilinear-cv2",
                 {"reference": stem + ".npz", "core": stem + "-core.npz"}, workers=1, prepare=prep)
    meta = {"size": SIZE, "mode": "origin", "resample": "bilinear-cv2", "logits": False,
            "build": {"name": "b", "rknn_sha256": "abc"}}
    for tail in ("", "-core"):
        json.dump(meta, open(stem + tail + ".meta.json", "w"))
    board = tmp_path / "board"
    board.mkdir()
    for k, ids in enumerate(((3, 5), (9,))):
        coco_acc.write_npz(str(board / f"{k:04d}.npz"), {f"{i:012d}_{n}": t for i in ids
                                                         for n, t in zip(coco_acc.NAMES, tensors(hit=i != 5))})
    run = {"model": "b.rknn", "model_sha256": "abc", "frames": 3,
           "frames_manifest": {"size": [SIZE, SIZE], "mode": "origin", "resample": "bilinear-cv2",
                                "pad": coco_run.PAD}}
    (board / "run.json").write_text(json.dumps(run))
    return board, stem, run


@pytest.mark.parametrize("workers", ["1", "2"])
def test_board_and_simulator_on_the_same_tensors_agree_exactly(scoring, tmp_path, workers):
    board, stem, _run = scoring
    rec = board_coco.main(["score", str(board), "--sim", stem, "--out-dir", str(tmp_path / "res"), "--workers", workers])
    assert rec["subset"] == {"n_images": 3, "first_id": 3, "last_id": 9} and rec["same_build"]
    for r in ("reference", "core"):
        x = rec["rules"][r]
        assert x["board"] == x["sim"] and x["board"]["n_images"] == 3 and x["board"]["n_detections"] == 2
        assert x["board"]["AP"] == pytest.approx(100, abs=0.5)
        g = x["agreement"]
        assert (g["n_sim"], g["sim_matched"], g["board_matched"], g["score_diff_max"]) == (2, 1.0, 1.0, 0.0)
    assert load_detections(str(tmp_path / "res" / "sim-core.npz")).images.tolist() == [3, 5, 9]
    assert load_detections(str(tmp_path / "res" / "board.npz")).image_id.tolist() == [3, 9]
    assert json.load(open(tmp_path / "res" / "board.json"))["board_run"]["model"] == "b.rknn"


def test_a_board_run_of_another_build_is_refused_unless_allowed(scoring):
    board, stem, run = scoring
    (board / "run.json").write_text(json.dumps({**run, "model_sha256": "def"}))
    with pytest.raises(SystemExit, match="allow-other-build"):
        board_coco.main(["score", str(board), "--sim", stem, "--workers", "1"])
    assert not (board / "board.json").exists()
    rec = board_coco.main(["score", str(board), "--sim", stem, "--workers", "1", "--allow-other-build"])
    assert rec["same_build"] is False


def test_board_images_the_simulator_did_not_run_are_refused(scoring):
    board, stem, run = scoring
    coco_acc.write_npz(str(board / "0002.npz"), {f"{13:012d}_{n}": t for n, t in zip(coco_acc.NAMES, tensors(True))})
    (board / "run.json").write_text(json.dumps({**run, "frames": 4}))
    with pytest.raises(SystemExit, match="not run by the simulator"):
        board_coco.main(["score", str(board), "--sim", stem, "--workers", "1"])


def refused(board, stem, match):
    with pytest.raises(SystemExit, match=match):
        board_coco.main(["score", str(board), "--sim", stem, "--workers", "1"])
    assert not (board / "board.json").exists()


def test_run_json_frame_count_must_match_the_chunks(scoring):
    board, stem, run = scoring
    (board / "run.json").write_text(json.dumps({**run, "frames": 5}))
    refused(board, stem, "counts 5 frames, the chunks hold 3")


def test_an_image_in_two_chunks_is_refused(scoring):
    board, stem, run = scoring
    coco_acc.write_npz(str(board / "0002.npz"), {f"{3:012d}_{n}": t for n, t in zip(coco_acc.NAMES, tensors(True))})
    (board / "run.json").write_text(json.dumps({**run, "frames": 4}))
    refused(board, stem, "more than one chunk")


@pytest.mark.parametrize("field,value", [("size", [SIZE, 32]), ("mode", "stretch"), ("resample", "nearest")])
def test_frames_prepared_otherwise_than_the_simulator_ran_are_refused(scoring, field, value):
    board, stem, run = scoring
    fm = {**run["frames_manifest"], field: value}
    (board / "run.json").write_text(json.dumps({**run, "frames_manifest": fm}))
    refused(board, stem, "frames were prepared at")


def test_frames_padded_otherwise_than_the_simulator_pads_are_refused(scoring):
    board, stem, run = scoring
    fm = {**run["frames_manifest"], "pad": coco_run.PAD + 1}
    (board / "run.json").write_text(json.dumps({**run, "frames_manifest": fm}))
    refused(board, stem, f"padded with {coco_run.PAD + 1}, the simulator pads with {coco_run.PAD}")


def test_a_frames_manifest_without_a_pad_is_refused(scoring):
    board, stem, run = scoring
    fm = {k: v for k, v in run["frames_manifest"].items() if k != "pad"}
    (board / "run.json").write_text(json.dumps({**run, "frames_manifest": fm}))
    refused(board, stem, "no pad value")


def test_a_rule_set_from_another_simulator_build_is_refused(scoring):
    board, stem, _run = scoring
    meta = json.load(open(stem + "-core.meta.json"))
    json.dump({**meta, "build": {"name": "b", "rknn_sha256": "old"}}, open(stem + "-core.meta.json", "w"))
    refused(board, stem, "b-sim-origin-bilinear-cv2-core.meta.json is another simulator build")


def test_a_rule_set_without_its_meta_is_refused(scoring):
    board, stem, _run = scoring
    os.remove(stem + "-core.meta.json")
    with pytest.raises(FileNotFoundError, match="core.meta.json"):
        board_coco.main(["score", str(board), "--sim", stem, "--workers", "1"])


def test_a_rule_set_lacking_board_images_is_refused(scoring):
    board, stem, _run = scoring
    d = load_detections(stem + "-core.npz")
    keep = d.image_id != 9
    save = board_coco.score_coco.save_detections
    save(stem + "-core.npz", d.image_id[keep], d.class_id[keep], d.score[keep], d.box[keep],
         [i for i in d.images.tolist() if i != 9])
    refused(board, stem, r"b-sim-origin-bilinear-cv2-core.npz lacks 1 board images, e.g. \[9\]")


@pytest.mark.parametrize("fm", [None, {}])
def test_a_run_without_a_frames_manifest_is_refused(scoring, fm):
    board, stem, run = scoring
    (board / "run.json").write_text(json.dumps({**run, "frames_manifest": fm}))
    refused(board, stem, "manifest.json")


def test_a_chunk_image_missing_an_output_is_refused(scoring):
    board, stem, _run = scoring
    t = {f"{9:012d}_{n}": x for n, x in zip(coco_acc.NAMES, tensors(True)) if n != "cls2"}
    coco_acc.write_npz(str(board / "0001.npz"), t)
    refused(board, stem, "has outputs")


def test_two_missing_build_hashes_are_not_one_build(scoring):
    board, stem, run = scoring
    meta = json.load(open(stem + ".meta.json"))
    for tail in ("", "-core"):
        json.dump({**meta, "build": {"name": "b"}}, open(stem + tail + ".meta.json", "w"))
    (board / "run.json").write_text(json.dumps({k: v for k, v in run.items() if k != "model_sha256"}))
    refused(board, stem, "allow-other-build")
    rec = board_coco.main(["score", str(board), "--sim", stem, "--workers", "1", "--allow-other-build"])
    assert rec["same_build"] is False


def test_board_json_records_every_build_the_simulator_result_spans(scoring):
    board, stem, _run = scoring
    meta = json.load(open(stem + ".meta.json"))
    for tail in ("", "-core"):
        json.dump({**meta, "rknn_sha256s": ["abc", "def"]}, open(stem + tail + ".meta.json", "w"))
    rec = board_coco.main(["score", str(board), "--sim", stem, "--workers", "1"])
    assert rec["sim"]["rknn_sha256s"] == ["abc", "def"]
    assert json.load(open(board / "board.json"))["sim"]["rknn_sha256s"] == ["abc", "def"]

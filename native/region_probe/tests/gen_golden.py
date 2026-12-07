"""Golden data for region-probe's port, from the Python prototype (`regionpipe/`, run on the host).

  python gen_golden.py REGIONPIPE_DIR VIDEO BOARD_JSONL OUT_DIR

motion.json   the synthetic luma sequence of `src/golden_tests.rs` (integer formula, regenerated there) through
              `MotionDetector`, warm and cold: boxes and `calibrating` per frame; and random binary images through
              `findContours(RETR_EXTERNAL)`: bounding rects and areas in OpenCV's order.
replay-*.json the pipeline on VIDEO at 5 fps with `regionpipe.norfair_tracker` (Frigate's tracker on the norfair
              library, so norfair must be importable): the prototype's motion boxes on the decoded frames, and a
              scripted detector that reports BOARD_JSONL's detections of that frame as the crop sees them (fp16
              rows, score order). Per frame: the motion input, the rows each pass got, and the record the pipeline
              wrote.
"""
import json
import os
import sys

import numpy as np

SIZE = (100, 177)


def h32(k, x, y):
    return ((k * 73856093) ^ (x * 19349663) ^ (y * 83492791)) & 0xFFFFFFFF


def synthetic(k):
    """Frame k of the motion sequence (100 x 177 uint8); src/golden_tests.rs has the same formula."""
    H, W = SIZE
    img = np.zeros(SIZE, np.int64)
    for y in range(H):
        for x in range(W):
            v = 40 + (x * 7 + y * 13) % 60 + (h32(k, x, y) >> 7) % 5 - 2
            if 20 <= y < 45 and 10 + 3 * k <= x < 22 + 3 * k:
                v = 210
            if k >= 15 and 60 <= y < 80 and 120 <= x < 150 and not (64 <= y < 76 and 124 <= x < 146):
                v = 200
            if k >= 15 and 68 <= y < 72 and 133 <= x < 137:
                v = 220
            if k >= 25 and (h32(k // 4, x // 6, y // 6) % 97) == 0:
                v = 230
            if k >= 30:
                v = v * 3 // 4 + 20
            if k == 40:
                v = v + 90
            img[y, x] = min(255, max(0, v))
    return img.astype(np.uint8)


def random_image(i):
    """A blobby binary image for the contour cases; same formula in src/golden_tests.rs."""
    H, W = 30, 40
    img = np.zeros((H, W), np.uint8)
    for y in range(H):
        for x in range(W):
            if h32(i + 1000, x // 2, y // 2) % 7 == 0 or h32(i + 2000, x, y) % 23 == 0:
                img[y, x] = 255
    return img


def motion_golden(rp):
    import cv2
    from regionpipe.motion import MotionDetector
    out = {}
    for warm in (True, False):
        md = MotionDetector((1080, 1920), warm=warm)
        frames = []
        for k in range(60):
            boxes = md.detect(synthetic(k))
            frames.append({"boxes": [list(map(int, b)) for b in boxes], "calibrating": bool(md.calibrating)})
        out["warm" if warm else "cold"] = frames
    cases = []
    for i in range(40):
        cnts = cv2.findContours(random_image(i), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cases.append([[*cv2.boundingRect(c), float(cv2.contourArea(c))] for c in cnts])
    out["contours"] = cases
    return out


def oracle_rows(board_dets, k, scale, x0, y0, size):
    """The board run's detections of frame k as a pass with this mapping sees them: clipped to the crop,
    kept when at least 30 % shows, in model pixels at fp16, a 1 px wobble per pass, score order."""
    rows = []
    span = size / scale
    for i, d in enumerate(board_dets):
        bx = np.array(d[:4], np.float64)
        c = [max(bx[0], x0), max(bx[1], y0), min(bx[2], x0 + span), min(bx[3], y0 + span)]
        if c[2] <= c[0] or c[3] <= c[1]:
            continue
        if (c[2] - c[0]) * (c[3] - c[1]) < 0.3 * (bx[2] - bx[0]) * (bx[3] - bx[1]):
            continue
        wob = ((k + i + int(x0)) % 3) - 1
        m = [(c[0] - x0) * scale, (c[1] - y0) * scale, (c[2] - x0) * scale + wob, (c[3] - y0) * scale]
        m = np.clip(np.array(m), 0, size).astype(np.float16).astype(np.float32)
        rows.append([float(np.float16(d[4])), float(d[5]), *map(float, m)])
    rows.sort(key=lambda r: -r[0])
    return rows


def replay(rp, video, board, mode, startup, cap, warm, limit):
    import regionpipe.geometry as g
    from regionpipe.frames import video_frames
    from regionpipe.motion import MotionDetector
    from regionpipe.pipeline import Pipeline

    recorded = [json.loads(line) for line in open(board)]
    dets = [[d for d in r["detections"] if d[6] == "det"] for r in recorded]
    md = MotionDetector((1080, 1920), warm=warm)
    motion = []
    for k, _, t_s, bgr, _ in video_frames(video, 5.0, limit):
        boxes = md.detect_frame(bgr, "bgr")
        motion.append((t_s, [list(map(int, b)) for b in boxes], bool(md.calibrating)))

    class Oracle:
        def __init__(self, size, full):
            self.input_size, self.full, self.k, self.fed = size, full, 0, []

        def submit(self, images):
            out = []
            for j, _ in enumerate(images):
                if self.full:
                    s = g.letterbox_scale(1920, 1080, self.input_size)
                    out.append(oracle_rows(dets[self.k], self.k, s, 0, 0, self.input_size))
                else:
                    r = pl.last_plan[0][j][0]
                    out.append(oracle_rows(dets[self.k], self.k, self.input_size / (r[2] - r[0]), r[0], r[1],
                                           self.input_size))
            self.fed.append(out)
            rows = [np.asarray(o, np.float32).reshape(-1, 6) for o in out]

            class Done:
                def result(self):
                    return rows
            return Done()

    rb, fb = Oracle(320, False), Oracle(640, True)
    pl = Pipeline((1080, 1920), rb, fb, mode, startup, cap, (0, 2, 15, 16), 0.5, warm_motion=warm,
                  tracker="norfair")
    plan = pl._plan

    def keep(*a):
        pl.last_plan = plan(*a)
        return pl.last_plan
    pl._plan = keep
    frame = np.zeros((1080, 1920, 3), np.uint8)
    out = []
    for k, (t_s, boxes, cal) in enumerate(motion):
        pl.motion.detect_frame = lambda *_a, b=boxes: [tuple(x) for x in b]
        pl.motion.calibrating = cal
        rb.k = fb.k = k
        rb.fed, fb.fed = [], []
        rec = pl.step(frame, t_s)
        del rec["ms"]
        out.append({"motion": boxes, "calibrating": cal,
                    "full_rows": fb.fed[0][0] if fb.fed else None,
                    "region_rows": rb.fed[0] if rb.fed else [], "record": rec})
    return {"mode": mode, "startup": startup, "cap": cap, "warm": warm, "frames": out}


def main():
    rp, video, board, out_dir = sys.argv[1:5]
    sys.path.insert(0, rp)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "motion.json"), "w") as f:
        json.dump(motion_golden(rp), f, separators=(",", ":"))
    for name, args in [("frigate", ("frigate", "full", 12, True, 0)),
                       ("hybrid", ("hybrid", "full", 12, True, 30)),
                       ("tiles-cold-cap6", ("frigate", "tiles", 6, False, 40))]:
        with open(os.path.join(out_dir, f"replay-{name}.json"), "w") as f:
            json.dump(replay(rp, video, board, *args), f, separators=(",", ":"))


if __name__ == "__main__":
    main()

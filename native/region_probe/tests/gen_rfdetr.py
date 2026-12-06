"""RF-DETR golden data for region-probe's decode: the float ONNX on COCO images, raw outputs and the reference rows.

  python gen_rfdetr.py RFDETR_ONNX COCO_VAL2017_DIR OUT_DIR IMAGE_ID...

rfdetr-ID.bin   pred_boxes [300,4] then logits [300,91], float32 little-endian, from onnxruntime with graph
                optimisations off, on the image resized square to 384 (cv2.INTER_LINEAR), RGB/255, ImageNet mean/std.
rfdetr.json     per image, the rows of the verified post-processing (model_cmp/rfdetr/rfdetr_lib.py): sigmoid over
                300 x 91, stable top-300, category id -> COCO 80 index (ids without a class dropped), cxcywh x 384 ->
                xyxy, score >= 0.25; rows [score, class80, x1, y1, x2, y2] as float32.
"""
import json
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

SIZE = 384
THRESHOLD = 0.25
# COCO category ids in order: the 80-class index is the position.
IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34,
       35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
       64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]
M91_80 = {cid: i for i, cid in enumerate(IDS)}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def main():
    onnx, coco, out, *ids = sys.argv[1:]
    o = ort.SessionOptions()
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    s = ort.InferenceSession(onnx, o, providers=["CPUExecutionProvider"])
    ref = {}
    for i in ids:
        bgr = cv2.imread(os.path.join(coco, f"{int(i):012d}.jpg"))
        rgb = cv2.cvtColor(cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        x = ((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
        boxes, logits = s.run(["pred_boxes", "logits"], {"pixel_values": np.ascontiguousarray(x)})
        with open(os.path.join(out, f"rfdetr-{i}.bin"), "wb") as f:
            f.write(boxes[0].astype("<f4").tobytes() + logits[0].astype("<f4").tobytes())
        # rfdetr_lib.RFDETR.raw, then home_rfdetr's filter
        p = 1 / (1 + np.exp(-logits[0].astype(np.float64)))
        C = p.shape[1]
        flat = p.reshape(-1)
        idx = np.argsort(-flat, kind="stable")[:300]
        q, lab = idx // C, idx % C
        b = boxes[0][q] * SIZE
        xy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
        sc = flat[idx]
        k = (sc >= THRESHOLD) & np.isin(lab, list(M91_80))
        rows = np.concatenate([sc[k, None], np.array([M91_80[int(c)] for c in lab[k]], np.float32)[:, None], xy[k]],
                              1).astype(np.float32).reshape(-1, 6)
        ref[i] = [[float(v) for v in r] for r in rows]
        print(i, len(ref[i]), "rows; top", ref[i][:2])
    with open(os.path.join(out, "rfdetr.json"), "w") as f:
        json.dump({"threshold": THRESHOLD, "size": SIZE, "images": ref}, f)


if __name__ == "__main__":
    main()

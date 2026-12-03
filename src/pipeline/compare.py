"""
src/pipeline/compare.py

Runs the same ACDC val images through
  1. the routed pipeline (Router)
  2. plain YOLOv8n (COCO weights, classes mapped onto the 7-class set)
and reports mAP@0.5 / mAP@0.5:0.95 against the ACDC detection ground truth,
overall and per weather condition, plus ms/image.

Protocol: every system is run at conf=0.001, NMS iou=0.7 (the Ultralytics val()
defaults) so the PR curves are not truncated. Numbers come from this script's
own mAP implementation: compare systems against each other here, not against
the figures Ultralytics prints during training.

Usage
-----
  python -m src.pipeline.compare
  python -m src.pipeline.compare --limit 20                 # quick smoke test
  python -m src.pipeline.compare --out experiments/runs/compare.csv
"""

import argparse
import csv
import time
from collections import Counter
from pathlib import Path

import numpy as np

from src.settings import CFG

CONDITIONS = list(CFG.dataset.conditions)
IMG_W, IMG_H = CFG.dataset.img_w, CFG.dataset.img_h
GT_ROOT = CFG.paths.root / "data" / "raw" / "gt_detection_trainval"

EVAL_CONF, EVAL_IOU = 0.001, 0.7          # Ultralytics val() defaults
IOUV = np.linspace(0.5, 0.95, 10)         # mAP@0.5:0.95 thresholds

# COCO ids (plain YOLOv8n) -> compact ids used by the labels / detectors
#   0:person 1:bicycle 2:car 3:motorcycle 4:bus 5:train 6:truck
COCO_TO_COMPACT = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4, 6: 5, 7: 6}


# ── Ground truth ──────────────────────────────────────────────────────────────

def load_gt(cond: str, scene: str, frame_id: str):
    """Returns (N,5) array [cls, x1, y1, x2, y2] in pixels, or None if the label file is missing."""
    p = GT_ROOT / cond / "val" / scene / f"{frame_id}.txt"
    if not p.exists():
        return None
    rows = [ln.split() for ln in p.read_text().splitlines() if ln.strip()]
    if not rows:
        return np.zeros((0, 5))
    a = np.array(rows, dtype=float)       # cls xc yc w h (normalised)
    xc, yc = a[:, 1] * IMG_W, a[:, 2] * IMG_H
    w,  h  = a[:, 3] * IMG_W, a[:, 4] * IMG_H
    return np.stack([a[:, 0], xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], axis=1)


# ── mAP (COCO-style, 101 recall points, mean over classes present in GT) ──────

def box_iou(a, b):
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(axis=2)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def _ap(rec, prec):
    """pycocotools-style: precision envelope, sampled at 101 recall points, 0 beyond max recall."""
    mpre = np.flip(np.maximum.accumulate(np.flip(prec)))
    x = np.linspace(0, 1, 101)
    idx = np.searchsorted(rec, x, side="left")
    y = np.where(idx < len(rec), mpre[np.minimum(idx, len(rec) - 1)], 0.0)
    return float(y.mean())


def compute_map(items):
    """items: list of (dets (M,6) [cls, conf, x1,y1,x2,y2], gt (K,5)). Returns (mAP50, mAP50-95)."""
    classes = sorted({int(c) for _, g in items for c in g[:, 0]})
    if not classes:
        return float("nan"), float("nan")
    ap = np.zeros((len(classes), len(IOUV)))
    for ci, c in enumerate(classes):
        gts, recs, n_gt = {}, [], 0
        for i, (d, g) in enumerate(items):
            gts[i] = g[g[:, 0] == c][:, 1:5]
            n_gt += len(gts[i])
            for row in d[d[:, 0] == c]:
                recs.append((row[1], i, row[2:6]))
        if not recs or n_gt == 0:
            continue                       # AP stays 0
        recs.sort(key=lambda r: -r[0])
        ious = [box_iou(box[None], gts[i])[0] if len(gts[i]) else None
                for _, i, box in recs]
        for ti, thr in enumerate(IOUV):
            used = {i: np.zeros(len(gb), bool) for i, gb in gts.items()}
            tp = np.zeros(len(recs))
            for k, (_, i, _) in enumerate(recs):
                if ious[k] is None:
                    continue
                m = np.where(used[i], -1.0, ious[k])
                j = int(m.argmax())
                if m[j] >= thr:
                    used[i][j] = True
                    tp[k] = 1
            ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
            ap[ci, ti] = _ap(ctp / n_gt, ctp / (ctp + cfp + 1e-16))
    return float(ap[:, 0].mean()), float(ap.mean())


# ── Systems ───────────────────────────────────────────────────────────────────

def _yolo_dets(result, remap=None):
    out = []
    if result.boxes is not None:
        for j in range(len(result.boxes)):
            cls = int(result.boxes.cls[j].item())
            if remap is not None:
                if cls not in remap:
                    continue
                cls = remap[cls]
            x1, y1, x2, y2 = result.boxes.xyxy[j].tolist()
            out.append([cls, float(result.boxes.conf[j].item()), x1, y1, x2, y2])
    return np.array(out).reshape(-1, 6)


def make_yolo_system(model, imgsz, remap=None):
    def run(img):
        r = model.predict(str(img), conf=EVAL_CONF, iou=EVAL_IOU, imgsz=imgsz,
                          device=CFG.profile.det_device, verbose=False)[0]
        return _yolo_dets(r, remap), None
    return run


def make_pipeline_system(router):
    def run(img):
        res = router.route(img)
        dets = np.array([[d.class_id, d.confidence, *d.bbox_xyxy]
                         for d in res.detections]).reshape(-1, 6)
        return dets, res.routing_info.model_used
    return run


# ── Main ──────────────────────────────────────────────────────────────────────

def collect_images(conds, limit):
    data, missing = [], 0
    for cond in conds:
        root = CFG.paths.rgb_root / cond / "val"
        imgs = sorted(root.rglob("*.png"))
        if limit and len(imgs) > limit:
            imgs = imgs[::max(1, len(imgs) // limit)][:limit]
        for p in imgs:
            gt = load_gt(cond, p.parent.name, p.stem.replace("_rgb_anon", ""))
            if gt is None:
                missing += 1
                gt = np.zeros((0, 5))
            data.append((cond, p, gt))
    return data, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS)
    ap.add_argument("--limit", type=int, default=0, help="max images per condition (0 = all)")
    ap.add_argument("--sev-gate", type=float, default=None,
                    help="override CFG.router.severity_conf_threshold (0.5 disables the gate)")
    ap.add_argument("--out", default=None, help="optional CSV path for the summary table")
    args = ap.parse_args()

    # evaluation protocol: same NMS / conf for every system, including the router's detectors
    CFG.detector.conf_threshold = EVAL_CONF
    CFG.detector.iou_threshold = EVAL_IOU
    if args.sev_gate is not None:
        CFG.router.severity_conf_threshold = args.sev_gate

    data, missing = collect_images(args.conditions, args.limit)
    if not data:
        raise SystemExit("[compare] no val images found")
    if missing == len(data):
        raise SystemExit(f"[compare] no GT label files found under {GT_ROOT}")
    print(f"[compare] {len(data)} images | label files missing: {missing} (treated as empty)")
    print(f"[compare] sev gate={CFG.router.severity_conf_threshold}  "
          f"cond gate={CFG.router.condition_conf_threshold}  eval conf={EVAL_CONF} iou={EVAL_IOU}")

    from ultralytics import YOLO
    from src.pipeline.router import Router
    router = Router()
    # preload everything so ms/img is not inflated by lazy model loading
    _ = router._cache.condition_clf
    for c in CONDITIONS:
        router._cache.severity_clf(c)
        for s in CFG.dataset.severities:
            router._cache.detector(c, s)

    systems = {
        "pipeline": make_pipeline_system(router),
        "yolov8n":  make_yolo_system(YOLO(CFG.labelling.baseline_model), imgsz=640, remap=COCO_TO_COMPACT),
    }

    table, routing = [], Counter()
    for name, run in systems.items():
        run(data[0][1])                                    # warm-up (not timed)
        preds, t0 = [], time.perf_counter()
        for k, (cond, img, gt) in enumerate(data):
            dets, used = run(img)
            preds.append(dets)
            if name == "pipeline":
                routing[used] += 1
            if (k + 1) % 100 == 0:
                print(f"  [{name}] {k + 1}/{len(data)}")
        ms = 1000 * (time.perf_counter() - t0) / len(data)

        items = [(preds[k], data[k][2]) for k in range(len(data))]
        m50, m5095 = compute_map(items)
        row = {"system": name, "mAP50": m50, "mAP50-95": m5095}
        for cond in args.conditions:
            sub = [it for it, d in zip(items, data) if d[0] == cond]
            row[cond] = compute_map(sub)[1]
        row["ms_per_img"] = ms
        table.append(row)

    cols = ["system", "mAP50", "mAP50-95"] + list(args.conditions) + ["ms_per_img"]
    print(f"\n  per-condition columns are mAP50-95\n")
    print("  " + "".join(f"{c:>11}" for c in cols))
    for r in table:
        print("  " + "".join(f"{r[c]:>11}" if c == "system" else f"{r[c]:>11.3f}" for c in cols))
    print("\n  pipeline routing:", dict(routing.most_common()))

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(table)
        print(f"  saved -> {args.out}")


if __name__ == "__main__":
    main()

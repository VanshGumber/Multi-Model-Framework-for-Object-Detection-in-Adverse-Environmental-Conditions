"""
src/labelling/panoptic_iou.py

NEW Severity Labelling Logic (Stage 1):
Scores each cached YOLO detection result against the ACDC panoptic mask
using the exact two-signal approach defined in the project document.

Signal 1 — Per-box accuracy (average fraction of box pixels that are GT objects)
Signal 2 — Global coverage (fraction of GT object pixels covered by any prediction)
failure_score = 1 - (0.5 * per_box_accuracy + 0.5 * global_coverage)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from src.settings import CFG
from src.tracker import Tracker, _make_run_id

ACDC_TO_YOLO = CFG.dataset.acdc_to_yolo
ISTHING_IDS  = set(ACDC_TO_YOLO.keys())
CONDITIONS   = list(CFG.dataset.conditions)
SPLITS       = list(CFG.dataset.splits)


# ── Mask utilities ────────────────────────────────────────────────────────────

def load_panoptic_mask(mask_path: Path) -> np.ndarray:
    """Load panoptic PNG → 2D array of panoptic_ids (uint32)."""
    try:
        from PIL import Image
    except ImportError:
        print("[error] pip install Pillow")
        sys.exit(1)
    img = np.array(Image.open(mask_path).convert("RGB"), dtype=np.uint32)
    return img[:, :, 0] + img[:, :, 1] * 256 + img[:, :, 2] * 65536


def score_image(cache_json: Path, mask_path: Path) -> dict | None:
    """Score one image using the two-signal method from the project spec."""
    if not mask_path.exists():
        return None

    payload    = json.loads(cache_json.read_text())
    detections = payload["detections"]
    panoptic   = load_panoptic_mask(mask_path)
    H, W       = panoptic.shape

    # Build GT object mask (only isthing categories)
    gt_object_mask = np.zeros((H, W), dtype=bool)
    for pid in np.unique(panoptic):
        cat_id = int(pid) // 1000
        if cat_id in ISTHING_IDS:
            gt_object_mask |= (panoptic == pid)

    total_gt_pixels = int(gt_object_mask.sum())

    if total_gt_pixels == 0:
        return {
            "frame_id":         payload["frame_id"],
            "condition":        payload["condition"],
            "split":            payload["split"],
            "n_gt_pixels":      0,
            "n_detections":     len(detections),
            "per_box_accuracy": 0.0,
            "global_coverage":  0.0,
            "failure_score":    None,   # excluded from severity labelling
        }

    if not detections:
        failure_score = 1.0
        per_box_accuracy = 0.0
        global_coverage = 0.0
    else:
        # === Signal 1: Per-box accuracy ===
        box_qualities = []
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det["bbox_xyxy"]]
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(W, int(x2) + 1)
            y2 = min(H, int(y2) + 1)

            if x2 <= x1 or y2 <= y1:
                continue

            box_mask = gt_object_mask[y1:y2, x1:x2]
            box_area = box_mask.size
            gt_in_box = int(box_mask.sum())

            quality = gt_in_box / box_area if box_area > 0 else 0.0
            box_qualities.append(quality)

        per_box_accuracy = float(np.mean(box_qualities)) if box_qualities else 0.0

        # === Signal 2: Global coverage ===
        covered_mask = np.zeros((H, W), dtype=bool)
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det["bbox_xyxy"]]
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(W, int(x2) + 1)
            y2 = min(H, int(y2) + 1)
            if x2 > x1 and y2 > y1:
                covered_mask[y1:y2, x1:x2] = True

        covered_gt_pixels = int(np.logical_and(covered_mask, gt_object_mask).sum())
        global_coverage = covered_gt_pixels / total_gt_pixels if total_gt_pixels > 0 else 0.0

        # === Combined failure score ===
        # Weights are 0.5 each (temporary, as per project doc) — easy to tune later
        w_per_box = 0.5
        w_coverage = 0.5
        quality_score = (w_per_box * per_box_accuracy + w_coverage * global_coverage)
        failure_score = round(1.0 - quality_score, 6)

    return {
        "frame_id":         payload["frame_id"],
        "condition":        payload["condition"],
        "split":            payload["split"],
        "n_gt_pixels":      total_gt_pixels,
        "n_detections":     len(detections),
        "per_box_accuracy": round(per_box_accuracy, 6),
        "global_coverage":  round(global_coverage, 6),
        "failure_score":    failure_score,
    }


# ── Main run logic (unchanged except using new score_image) ───────────────────

def run(condition: str | None = None, run_id: str | None = None):
    try:
        import pandas as pd   # for convenience if needed
    except ImportError:
        pass

    records = []
    targets = [condition] if condition else CONDITIONS

    for cond in targets:
        for split in SPLITS:
            cache_dir = CFG.paths.cache_root / cond / split
            if not cache_dir.exists():
                continue
            for scene_dir in sorted(cache_dir.iterdir()):
                if not scene_dir.is_dir():
                    continue
                for json_path in sorted(scene_dir.glob("*.json")):
                    if json_path.name.endswith("_scored.json"):
                        continue
                    mask_path = (CFG.paths.pan_root / cond / split /
                                scene_dir.name / json_path.name.replace(".json", "_gt_panoptic.png"))
                    records.append((json_path, mask_path))

    print(f"[panoptic_iou] Scoring {len(records)} images...")

    run_id = run_id or _make_run_id()
    scored_count = 0

    with Tracker(stage="severity_labelling", run_id=run_id) as tracker:
        for cache_json, mask_path in records:
            result = score_image(cache_json, mask_path)
            if result is None:
                continue

            out_path = cache_json.with_name(cache_json.stem + "_scored.json")
            out_path.write_text(json.dumps(result, indent=2))
            scored_count += 1

            if scored_count % 200 == 0:
                print(f"  Scored {scored_count} images...")

        tracker.log("total_scored", scored_count)
        tracker.summary()

    print(f"\n[panoptic_iou] Done. Scored {scored_count} images.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--condition", default=None, help="fog|rain|snow|night")
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()

    try:
        import numpy
    except ImportError:
        print("[error] pip install numpy")
        sys.exit(1)

    run(condition=args.condition, run_id=args.run_id)


if __name__ == "__main__":
    main()
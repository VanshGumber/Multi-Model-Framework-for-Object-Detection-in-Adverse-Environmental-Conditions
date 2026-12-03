"""
src/labelling/build_detection_labels.py

Converts ACDC's COCO-style panoptic JSON annotations (segments_info with
per-segment bbox + category_id) into per-image YOLO-format .txt label files.

This is the missing bridge between:
  data/raw/gt_panoptic_trainval/gt_panoptic/{condition}/{condition}_{split}_gt_panoptic.json
and what src/detectors/train_yolo.py expects to find at:
  data/raw/gt_detection_trainval/{condition}/{split}/{scene}/{frame_id}.txt

Run once (or whenever new conditions are downloaded), before train_yolo.py:
  python -m src.labelling.build_detection_labels
  python -m src.labelling.build_detection_labels --condition fog
"""

import argparse
import json
from pathlib import Path

from src.settings import CFG

CONDITIONS = list(CFG.dataset.conditions)
SPLITS = ("train", "val")   # test split has no GT annotations in ACDC

# ACDC "isthing" category_id -> COMPACT yolo class id (0-6), matching the
# nc=7 order written by train_yolo.py's write_yaml():
#   0:person 1:bicycle 2:car 3:motorcycle 4:bus 5:train 6:truck
# NOTE: this is intentionally different from CFG.dataset.acdc_to_yolo,
# which maps to sparse COCO ids (0,1,2,3,5,6,7) for filtering the
# pretrained baseline model's 80-class output. Reusing that dict here
# would silently produce out-of-range / wrong classes for the fine-tuned
# 7-class detector head (e.g. truck=7 when the head only has 0-6).
CATEGORY_TO_COMPACT_YOLO = {
    24: 0,   # person
    25: 0,   # rider -> person
    26: 2,   # car
    27: 6,   # truck
    28: 4,   # bus
    31: 5,   # train
    32: 3,   # motorcycle
    33: 1,   # bicycle
}


def convert_split(condition: str, split: str) -> dict:
    json_path = (CFG.paths.pan_root / condition /
                 f"{condition}_{split}_gt_panoptic.json")

    if not json_path.exists():
        print(f"  [skip] {condition}/{split}: no json at {json_path}")
        return {"images": 0, "boxes": 0, "empty_images": 0}

    data = json.loads(json_path.read_text())

    # image_id -> (width, height)
    dims = {img["id"]: (img["width"], img["height"]) for img in data["images"]}

    out_root = CFG.paths.root / "data" / "raw" / "gt_detection_trainval"

    n_images = 0
    n_boxes = 0
    n_empty = 0

    for ann in data["annotations"]:
        frame_id = ann["image_id"]
        file_name = ann["file_name"]  # e.g. "fog/train/GOPR0475/xxx_gt_panoptic.png"

        parts = file_name.split("/")
        scene = parts[-2] if len(parts) >= 2 else "unknown_scene"

        if frame_id not in dims:
            continue
        img_w, img_h = dims[frame_id]

        lines = []
        for seg in ann.get("segments_info", []):
            if seg.get("iscrowd", 0) == 1:
                continue
            cat_id = seg["category_id"]
            if cat_id not in CATEGORY_TO_COMPACT_YOLO:
                continue  # stuff category (road, sky, etc.) - not a detector class

            x, y, w, h = seg["bbox"]
            if w <= 0 or h <= 0:
                continue

            cx = (x + w / 2) / img_w
            cy = (y + h / 2) / img_h
            nw = w / img_w
            nh = h / img_h

            # clip to [0,1] defensively
            cx, cy = min(max(cx, 0.0), 1.0), min(max(cy, 0.0), 1.0)
            nw, nh = min(max(nw, 0.0), 1.0), min(max(nh, 0.0), 1.0)

            yolo_cls = CATEGORY_TO_COMPACT_YOLO[cat_id]
            lines.append(f"{yolo_cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        out_path = out_root / condition / split / scene / f"{frame_id}.txt"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(lines) + ("\n" if lines else ""))

        n_images += 1
        n_boxes += len(lines)
        if not lines:
            n_empty += 1

    print(f"  [{condition}/{split}] images={n_images}  boxes={n_boxes}  "
          f"images_with_no_boxes={n_empty}")
    return {"images": n_images, "boxes": n_boxes, "empty_images": n_empty}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default=None, help="fog|rain|snow|night (default: all)")
    args = ap.parse_args()

    targets = [args.condition] if args.condition else CONDITIONS

    print("[build_detection_labels] Converting panoptic JSON -> YOLO .txt labels")
    totals = {"images": 0, "boxes": 0, "empty_images": 0}
    for cond in targets:
        for split in SPLITS:
            r = convert_split(cond, split)
            for k in totals:
                totals[k] += r[k]

    print(f"\n[build_detection_labels] Done. "
          f"Total images={totals['images']}  boxes={totals['boxes']}  "
          f"images_with_no_boxes={totals['empty_images']}")
    if totals["images"] and totals["empty_images"] == totals["images"]:
        print("[warning] every image produced zero boxes - check category_id "
              "mapping or bbox field format before training.")


if __name__ == "__main__":
    main()

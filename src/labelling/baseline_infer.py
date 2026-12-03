"""
src/labelling/baseline_infer.py

Runs the baseline YOLOv8n on every image in the train and val splits of all
four adverse-weather conditions and caches raw detection output to disk.

All configuration (paths, model, conf threshold, device) is read from
src/settings.py — change ACTIVE_PROFILE there to switch machine.

Cache format — one JSON per image:
  data/cache/{condition}/{split}/{scene}/{frame_id}.json

  {
    "frame_id":   "GOPR0475_frame_000041",
    "condition":  "fog",
    "split":      "train",
    "image_path": "...",
    "detections": [
      { "class_id": 2, "class_name": "car", "confidence": 0.83,
        "bbox_xyxy": [x1, y1, x2, y2] },
      ...
    ]
  }

Usage:
  python -m src.labelling.baseline_infer
  python -m src.labelling.baseline_infer --force      # re-run all
  python -m src.labelling.baseline_infer --condition fog  # one condition
"""

import argparse
import json
import sys
from pathlib import Path

from src.settings import CFG
from src.tracker import Tracker, _make_run_id

THING_CLASS_IDS = set(CFG.dataset.yolo_thing_ids)
CONDITIONS      = list(CFG.dataset.conditions)
SPLITS          = list(CFG.dataset.splits)


def get_image_paths(condition: str | None = None) -> list[dict]:
    """
    Walk rgb_anon/{condition}/{split}/{scene}/*.png.
    Returns list of dicts: condition, split, scene, frame_id, path.
    Only train/val splits (not _ref).
    """
    records = []
    targets = [condition] if condition else CONDITIONS
    for cond in targets:
        for split in SPLITS:
            split_dir = CFG.paths.rgb_root / cond / split
            if not split_dir.exists():
                continue
            for scene_dir in sorted(split_dir.iterdir()):
                if not scene_dir.is_dir():
                    continue
                for img_path in sorted(scene_dir.glob("*.png")):
                    frame_id = img_path.stem.replace("_rgb_anon", "")
                    records.append({
                        "condition": cond,
                        "split":     split,
                        "scene":     scene_dir.name,
                        "frame_id":  frame_id,
                        "path":      img_path,
                    })
    return records


def run_inference(force: bool = False, condition: str | None = None,
                  run_id: str | None = None):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[error] pip install ultralytics")
        sys.exit(1)

    records = get_image_paths(condition)
    if not records:
        print(f"[error] No images found under {CFG.paths.rgb_root}")
        sys.exit(1)

    model_name = CFG.labelling.baseline_model
    conf       = CFG.labelling.baseline_conf
    device     = CFG.profile.det_device

    print(f"[baseline_infer] profile={CFG.profile.name}  "
          f"model={model_name}  conf={conf}  device={device}")
    print(f"  {len(records)} images to process  (force={force})")

    model   = YOLO(model_name)
    total   = len(records)
    skipped = done = 0

    run_id = run_id or _make_run_id()

    with Tracker(stage="baseline_infer", run_id=run_id) as tracker:
        for i, rec in enumerate(records):
            cache_path = (CFG.paths.cache_root
                          / rec["condition"] / rec["split"]
                          / rec["scene"] / f"{rec['frame_id']}.json")

            if cache_path.exists() and not force:
                skipped += 1
                continue

            results = model(
                str(rec["path"]),
                conf    = conf,
                device  = device,
                verbose = False,
            )

            detections = []
            for r in results:
                if r.boxes is None:
                    continue
                for j in range(len(r.boxes)):
                    cls_id = int(r.boxes.cls[j].item())
                    if cls_id not in THING_CLASS_IDS:
                        continue
                    x1, y1, x2, y2 = r.boxes.xyxy[j].tolist()
                    detections.append({
                        "class_id":   cls_id,
                        "class_name": model.names[cls_id],
                        "confidence": round(float(r.boxes.conf[j].item()), 4),
                        "bbox_xyxy":  [round(x1, 1), round(y1, 1),
                                       round(x2, 1), round(y2, 1)],
                    })

            payload = {
                "frame_id":   rec["frame_id"],
                "condition":  rec["condition"],
                "split":      rec["split"],
                "image_path": str(rec["path"]),
                "detections": detections,
            }

            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(payload, indent=2))
            done += 1

            if (i + 1) % 100 == 0 or (i + 1) == total:
                print(f"  [{i+1}/{total}]  cached={done}  skipped={skipped}")

        tracker.log("total",   total)
        tracker.log("cached",  done)
        tracker.log("skipped", skipped)
        tracker.log("model",   model_name)
        tracker.log("conf",    conf)

    print(f"\n[baseline_infer] Done.  cached={done}  skipped={skipped}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force",     action="store_true",
                    help="Re-run even if cache file exists")
    ap.add_argument("--condition", default=None,
                    help="Run for one condition only: fog|rain|snow|night")
    ap.add_argument("--run-id",    default=None)
    args = ap.parse_args()
    run_inference(force=args.force, condition=args.condition,
                  run_id=args.run_id)


if __name__ == "__main__":
    main()

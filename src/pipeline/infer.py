"""
src/pipeline/infer.py

End-to-end inference and evaluation entrypoint.

Modes
-----
  single   — route one image, print result
  batch    — route a folder of images, write JSON results
  evaluate — run on ACDC val set, compute mAP vs baseline, log to tracker

Usage
-----
  # single image
  python -m src.pipeline.infer --mode single \
      --image data/raw/rgb_anon/fog/val/GOPR0476/GOPR0476_frame_000761_rgb_anon.png

  # batch
  python -m src.pipeline.infer --mode batch \
      --image-dir data/raw/rgb_anon/fog/val \
      --output experiments/runs/batch_out.json

  # full evaluation vs baseline
  python -m src.pipeline.infer --mode evaluate --run-id my_eval_run
"""

import argparse
import json
import sys
from pathlib import Path

from src.settings import CFG
from src.tracker import Tracker, _make_run_id

CONDITIONS = list(CFG.dataset.conditions)


# ── Single image ──────────────────────────────────────────────────────────────

def infer_single(image_path: Path):
    from src.pipeline.router import Router
    router = Router()
    result = router.route(image_path)
    ri     = result.routing_info

    print(f"\n[infer] {result.frame_id}")
    print(f"  Condition : {ri.pred_condition}  (conf={ri.cond_confidence:.3f})")
    if ri.used_fallback:
        print(f"  Severity  : — (confidence too low, using fallback)")
    else:
        print(f"  Severity  : {ri.pred_severity}  (conf={ri.sev_confidence:.3f})")
    print(f"  Model     : {ri.model_used}")
    print(f"  Detections: {len(result.detections)}")
    for d in result.detections:
        print(f"    {d.class_name:<12} conf={d.confidence:.3f}  "
              f"box={[round(v) for v in d.bbox_xyxy]}")


# ── Batch ─────────────────────────────────────────────────────────────────────

def infer_batch(image_dir: Path, output_path: Path):
    from src.pipeline.router import Router
    router  = Router()
    images  = sorted(image_dir.rglob("*.png"))
    print(f"[infer] batch: {len(images)} images → {output_path}")

    all_results = []
    for i, img_path in enumerate(images):
        result = router.route(img_path)
        ri     = result.routing_info
        all_results.append({
            "frame_id":       result.frame_id,
            "model_used":     ri.model_used,
            "pred_condition": ri.pred_condition,
            "cond_conf":      ri.cond_confidence,
            "pred_severity":  ri.pred_severity,
            "used_fallback":  ri.used_fallback,
            "n_detections":   len(result.detections),
            "detections": [{
                "class": d.class_name,
                "conf":  d.confidence,
                "bbox":  d.bbox_xyxy,
            } for d in result.detections]
        })
        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{len(images)}]")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(all_results, indent=2))
    print(f"[infer] saved {len(all_results)} results → {output_path}")


# ── Full evaluation ────────────────────────────────────────────────────────────

def evaluate(run_id: str):
    """
    Run the routing pipeline over the ACDC val set.
    Logs per-condition routing decisions to tracker.
    mAP computation requires YOLO's val() — called separately per model.
    """
    from src.pipeline.router import Router

    with Tracker(stage="router_eval", run_id=run_id) as tracker:
        router = Router(tracker=tracker)
        total  = 0
        for condition in CONDITIONS:
            val_dir = CFG.paths.rgb_root / condition / "val"
            if not val_dir.exists():
                print(f"[infer] skipping {condition} — val dir not found")
                continue

            images = sorted(val_dir.rglob("*.png"))
            print(f"[infer] evaluating {condition}: {len(images)} images")

            for img_path in images:
                router.route(img_path, true_condition=condition)
                total += 1

        tracker.log("total_images_evaluated", total)
        tracker.summary()

    print(f"\n[infer] evaluation complete — {total} images routed")
    print(f"  Run ID: {run_id}")
    print(f"  Results: {CFG.paths.runs_dir / run_id / 'router_eval'}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode",      choices=["single", "batch", "evaluate"],
                    default="single")
    ap.add_argument("--image",     default=None, help="Single image path")
    ap.add_argument("--image-dir", default=None, help="Directory for batch mode")
    ap.add_argument("--output",    default="experiments/runs/batch_results.json")
    ap.add_argument("--run-id",    default=None)
    args = ap.parse_args()

    try:
        import torch; from PIL import Image  # noqa
        from ultralytics import YOLO         # noqa
    except ImportError as e:
        print(f"[error] {e}\n  pip install torch torchvision Pillow ultralytics")
        sys.exit(1)

    run_id = args.run_id or _make_run_id()

    if args.mode == "single":
        if not args.image:
            print("[error] --image required for single mode")
            sys.exit(1)
        infer_single(Path(args.image))

    elif args.mode == "batch":
        if not args.image_dir:
            print("[error] --image-dir required for batch mode")
            sys.exit(1)
        infer_batch(Path(args.image_dir), Path(args.output))

    elif args.mode == "evaluate":
        evaluate(run_id)


if __name__ == "__main__":
    main()

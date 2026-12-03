"""
src/labelling/severity_score.py

Converts per-image failure scores (from panoptic_iou.py) into discrete
severity labels: low | high.

A single threshold is computed per-condition as a percentile of the
training split failure scores. The percentile is read from
CFG.labelling.split_pct (default: 50 = median split).

Outputs:
  data/processed/severity_labels/{condition}_thresholds.json
  data/processed/severity_labels/{condition}_{split}_labels.csv

Usage:
  python -m src.labelling.severity_score
  python -m src.labelling.severity_score --condition fog
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.settings import CFG
from src.tracker import Tracker, _make_run_id

CONDITIONS = list(CFG.dataset.conditions)
SPLITS     = list(CFG.dataset.splits)


def load_scores(condition: str) -> dict[str, list[dict]]:
    """
    Load all *_scored.json files for a condition across both splits.
    Returns { split: [ {frame_id, scene, failure_score}, ... ] }
    Frames with failure_score=None are excluded.
    """
    result = defaultdict(list)
    for split in SPLITS:
        split_dir = CFG.paths.cache_root / condition / split
        if not split_dir.exists():
            continue
        for scene_dir in sorted(split_dir.iterdir()):
            if not scene_dir.is_dir():
                continue
            for scored_json in sorted(scene_dir.glob("*_scored.json")):
                data = json.loads(scored_json.read_text())
                if data.get("failure_score") is None:
                    continue
                result[split].append({
                    "frame_id":      data["frame_id"],
                    "scene":         scene_dir.name,
                    "failure_score": data["failure_score"],
                })
    return result


def assign_label(score: float, threshold: float) -> str:
    return "low" if score < threshold else "high"


def run(condition: str | None = None, run_id: str | None = None):
    targets     = [condition] if condition else CONDITIONS
    output_root = CFG.paths.label_dir
    output_root.mkdir(parents=True, exist_ok=True)
    run_id      = run_id or _make_run_id()
    split_pct   = CFG.labelling.split_pct

    with Tracker(stage="severity_score", run_id=run_id) as tracker:
        for cond in targets:
            scores_by_split = load_scores(cond)
            train_records   = scores_by_split.get("train", [])

            if not train_records:
                print(f"[severity_score] {cond}: no training scores — skipping")
                continue

            train_scores = np.array([r["failure_score"] for r in train_records])
            threshold    = float(np.percentile(train_scores, split_pct))

            # write thresholds
            thresholds = {
                "condition": cond,
                "split_pct": split_pct,
                "threshold": round(threshold, 6),
                "n_train":   len(train_records),
            }
            (output_root / f"{cond}_thresholds.json").write_text(
                json.dumps(thresholds, indent=2)
            )

            label_counts: dict = defaultdict(lambda: defaultdict(int))

            for split in SPLITS:
                records = scores_by_split.get(split, [])
                if not records:
                    continue
                csv_path = output_root / f"{cond}_{split}_labels.csv"
                with open(csv_path, "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["frame_id", "condition", "split",
                                     "scene", "failure_score", "severity"])
                    for rec in records:
                        label = assign_label(rec["failure_score"], threshold)
                        writer.writerow([rec["frame_id"], cond, split,
                                         rec["scene"],
                                         round(rec["failure_score"], 6),
                                         label])
                        label_counts[split][label] += 1

            # log to tracker
            for split in SPLITS:
                c = label_counts[split]
                tracker.log_label_stats(
                    condition  = cond,
                    split      = split,
                    low        = c.get("low", 0),
                    high       = c.get("high", 0),
                    threshold  = threshold,
                )

            # print distribution
            print(f"\n[severity_score] {cond}")
            print(f"  threshold: low<{threshold:.4f}<=high")
            for split in SPLITS:
                c     = label_counts[split]
                total = sum(c.values())
                if not total:
                    continue
                print(f"  {split:5s}: "
                      f"low={c['low']:4d}({100*c['low']//total:2d}%)  "
                      f"high={c['high']:4d}({100*c['high']//total:2d}%)")

    print(f"\n[severity_score] Done.  Labels → {output_root}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default=None,
                    help="fog|rain|snow|night  (default: all)")
    ap.add_argument("--run-id",    default=None)
    args = ap.parse_args()

    try:
        import numpy  # noqa
    except ImportError:
        print("[error] pip install numpy")
        sys.exit(1)

    run(condition=args.condition, run_id=args.run_id)


if __name__ == "__main__":
    main()

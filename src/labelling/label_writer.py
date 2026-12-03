"""
src/labelling/label_writer.py

Consolidates per-condition CSV label files into:
  data/processed/severity_labels/master_labels.csv
  data/processed/severity_labels/master_labels.json
  data/processed/severity_labels/summary.json

master_labels is the single file read by all downstream training code.

Usage:
  python -m src.labelling.label_writer
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

from src.settings import CFG
from src.tracker import Tracker, _make_run_id

CONDITIONS = list(CFG.dataset.conditions)
SPLITS     = list(CFG.dataset.splits)
SEVERITIES = list(CFG.dataset.severities)


def build_master(run_id: str | None = None):
    label_dir = CFG.paths.label_dir
    run_id    = run_id or _make_run_id()
    all_rows  = []
    missing   = []

    for cond in CONDITIONS:
        for split in SPLITS:
            csv_path = label_dir / f"{cond}_{split}_labels.csv"
            if not csv_path.exists():
                continue
            with open(csv_path, newline="") as f:
                for row in csv.DictReader(f):
                    frame_id = row["frame_id"]
                    scene    = row["scene"]
                    rgb_path  = (CFG.paths.rgb_root / cond / split / scene
                                 / f"{frame_id}_rgb_anon.png")
                    mask_path = (CFG.paths.pan_root / cond / split / scene
                                 / f"{frame_id}_gt_panoptic.png")

                    if not rgb_path.exists():
                        missing.append(str(rgb_path))
                    if not mask_path.exists():
                        missing.append(str(mask_path))

                    all_rows.append({
                        "frame_id":      frame_id,
                        "condition":     cond,
                        "split":         split,
                        "scene":         scene,
                        "failure_score": float(row["failure_score"]),
                        "severity":      row["severity"],
                        "rgb_path":      str(rgb_path),
                        "mask_path":     str(mask_path),
                    })

    if not all_rows:
        print("[label_writer] No label rows found. Run severity_score.py first.")
        sys.exit(1)

    # master CSV
    fieldnames = ["frame_id", "condition", "split", "scene",
                  "failure_score", "severity", "rgb_path", "mask_path"]
    csv_out = label_dir / "master_labels.csv"
    with open(csv_out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    # master JSON
    json_out = label_dir / "master_labels.json"
    json_out.write_text(json.dumps(all_rows, indent=2))

    # summary
    summary: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for row in all_rows:
        summary[row["condition"]][row["split"]][row["severity"]] += 1

    summary_plain = {
        cond: {split: dict(sev) for split, sev in sdict.items()}
        for cond, sdict in summary.items()
    }
    summary_plain["_total"] = len(all_rows)
    summary_out = label_dir / "summary.json"
    summary_out.write_text(json.dumps(summary_plain, indent=2))

    # tracker
    with Tracker(stage="label_writer", run_id=run_id) as tracker:
        tracker.log("total_rows", len(all_rows))
        tracker.log("missing_paths", len(missing))
        for cond in CONDITIONS:
            for split in SPLITS:
                if cond in summary_plain and split in summary_plain[cond]:
                    c = summary_plain[cond][split]
                    tracker.log_label_stats(
                        condition   = cond,
                        split       = split,
                        low         = c.get("low", 0),
                        high        = c.get("high", 0),
                        threshold   = 0.0,
                    )

    # report
    print(f"\n[label_writer] Written:")
    print(f"  {csv_out}")
    print(f"  {json_out}")
    print(f"  {summary_out}")
    print(f"\n  Total labelled frames: {len(all_rows)}")

    if missing:
        print(f"\n  WARNING: {len(missing)} file paths missing on disk.")
        for p in missing[:3]:
            print(f"    {p}")

    print(f"\n  Distribution:")
    header = f"  {'condition':<8} {'split':<6} {'low':>6} {'high':>6} {'total':>7}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for cond in CONDITIONS:
        if cond not in summary_plain:
            continue
        for split in SPLITS:
            if split not in summary_plain[cond]:
                continue
            c   = summary_plain[cond][split]
            tot = sum(c.values())
            print(f"  {cond:<8} {split:<6} "
                  f"{c.get('low',0):>6} "
                  f"{c.get('high',0):>6} {tot:>7}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()
    build_master(run_id=args.run_id)


if __name__ == "__main__":
    main()

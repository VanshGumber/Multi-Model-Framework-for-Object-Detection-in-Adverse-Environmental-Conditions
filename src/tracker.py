"""
src/tracker.py

Centralised metrics tracker for every stage of the Capstone pipeline.
Writes to experiments/runs/{run_id}/ so each training run is isolated.

Tracks
------
  Stage 1 — Labelling
    - Per-condition failure score distributions
    - Severity label class balance per condition/split

  Stage 2 — Condition classifier
    - Per-epoch train/val loss and accuracy
    - Final confusion matrix
    - Per-class precision/recall

  Stage 3 — Severity classifiers (one tracker instance per condition)
    - Same as condition classifier metrics, tagged by condition

  Stage 4 — Detectors
    - Per-model mAP@0.5, mAP@0.5:0.95
    - Per-class AP
    - Training loss curves (box, cls, dfl)

  Stage 5 — Router (end-to-end evaluation)
    - Per-image routing decisions (condition predicted, severity predicted, model used)
    - Confidence score distributions
    - Fallback rate
    - Final mAP per condition vs baseline comparison

Usage
-----
  from src.tracker import Tracker

  t = Tracker(stage="condition_clf", run_id="run_001")
  t.log_epoch(epoch=1, train_loss=0.8, train_acc=0.61, val_loss=0.6, val_acc=0.74)
  t.log_confusion(matrix=[[...]], labels=["fog","rain","snow","night"])
  t.save()

  # or use as context manager — auto-saves on exit
  with Tracker(stage="condition_clf") as t:
      t.log_epoch(...)
"""

from __future__ import annotations
import csv
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from src.settings import CFG


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_run_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, Path):          return str(obj)
    if isinstance(obj, (list, tuple)): return [_json_safe(x) for x in obj]
    if isinstance(obj, dict):          return {k: _json_safe(v) for k, v in obj.items()}
    return obj


# ── Tracker ───────────────────────────────────────────────────────────────────

class Tracker:
    """
    One Tracker instance per training run / evaluation stage.

    Parameters
    ----------
    stage   : str   e.g. "condition_clf", "severity_clf_fog", "detector_fog_high",
                         "labelling", "router_eval"
    run_id  : str   Auto-generated timestamp if not provided. Pass the same
                    run_id across stages to group them in one experiment folder.
    tag     : str   Optional free-text tag written into the metadata.
    """

    def __init__(self, stage: str, run_id: str | None = None, tag: str = ""):
        self.stage   = stage
        self.run_id  = run_id or _make_run_id()
        self.tag     = tag
        self.created = datetime.now().isoformat()

        self.run_dir = CFG.paths.runs_dir / self.run_id / stage
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # in-memory stores
        self._epoch_rows:    list[dict] = []
        self._metrics:       dict       = {}   # arbitrary key/value snapshots
        self._routing_rows:  list[dict] = []
        self._label_stats:   dict       = {}
        self._confusion:     list | None = None
        self._confusion_labels: list | None = None
        self._detector_results: dict    = {}

        self._start_time = time.time()

    # ── Epoch logging (classifiers) ──────────────────────────────────────────

    def log_epoch(self, epoch: int, **kwargs):
        """
        Log one training epoch. Pass any scalar metrics as kwargs.
        e.g. t.log_epoch(1, train_loss=0.8, train_acc=0.61, val_loss=0.6, val_acc=0.74, lr=1e-3)
        """
        row = {"epoch": epoch, "timestamp": datetime.now().isoformat()}
        row.update(kwargs)
        self._epoch_rows.append(row)

        # live print
        parts = [f"epoch {epoch}"] + [f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in kwargs.items()]
        print(f"  [tracker/{self.stage}] " + "  ".join(parts))

    def best_epoch(self, metric: str = "val_acc") -> dict | None:
        """Return the epoch row with the highest value of `metric`."""
        rows = [r for r in self._epoch_rows if metric in r]
        if not rows:
            return None
        return max(rows, key=lambda r: r[metric])

    # ── Confusion matrix ─────────────────────────────────────────────────────

    def log_confusion(self, matrix: list[list[int]], labels: list[str]):
        """
        Log a confusion matrix.
        matrix[i][j] = number of true-class-i predicted as class-j.
        """
        self._confusion        = matrix
        self._confusion_labels = labels

    # ── Per-class precision / recall ─────────────────────────────────────────

    def log_per_class(self, label: str, precision: float, recall: float, f1: float):
        if "per_class" not in self._metrics:
            self._metrics["per_class"] = {}
        self._metrics["per_class"][label] = {
            "precision": round(precision, 4),
            "recall":    round(recall, 4),
            "f1":        round(f1, 4),
        }

    # ── Severity label distribution ───────────────────────────────────────────

    def log_label_stats(self, condition: str, split: str,
                        low: int, high: int,
                        threshold: float):
        key = f"{condition}_{split}"
        total = low + high
        self._label_stats[key] = {
            "condition":   condition,
            "split":       split,
            "low":         low,
            "high":        high,
            "total":       total,
            "low_pct":     round(100 * low   / total, 1) if total else 0,
            "high_pct":    round(100 * high  / total, 1) if total else 0,
            "threshold":   round(threshold, 4),
        }

    # ── Detector results (YOLOv8 val output) ─────────────────────────────────

    def log_detector(self, condition: str, severity: str,
                     map50: float, map50_95: float,
                     per_class_ap: dict | None = None):
        key = f"{condition}_{severity}"
        self._detector_results[key] = {
            "condition":    condition,
            "severity":     severity,
            "mAP@0.5":      round(map50, 4),
            "mAP@0.5:0.95": round(map50_95, 4),
            "per_class_ap": per_class_ap or {},
        }

    # ── Router / end-to-end ───────────────────────────────────────────────────

    def log_routing(self, frame_id: str, true_condition: str,
                    pred_condition: str, cond_confidence: float,
                    pred_severity: str | None, sev_confidence: float | None,
                    model_used: str, used_fallback: bool,
                    detections: int):
        """Log one image's routing decision."""
        self._routing_rows.append({
            "frame_id":        frame_id,
            "true_condition":  true_condition,
            "pred_condition":  pred_condition,
            "cond_confidence": round(cond_confidence, 4),
            "pred_severity":   pred_severity or "N/A",
            "sev_confidence":  round(sev_confidence, 4) if sev_confidence else None,
            "model_used":      model_used,
            "used_fallback":   used_fallback,
            "n_detections":    detections,
        })

    def routing_summary(self) -> dict:
        """Compute aggregate routing stats from logged decisions."""
        if not self._routing_rows:
            return {}
        total     = len(self._routing_rows)
        fallbacks = sum(1 for r in self._routing_rows if r["used_fallback"])
        correct   = sum(1 for r in self._routing_rows
                        if r["pred_condition"] == r["true_condition"])
        by_cond: dict = defaultdict(lambda: {"total": 0, "correct": 0, "fallback": 0})
        for r in self._routing_rows:
            c = r["true_condition"]
            by_cond[c]["total"]   += 1
            by_cond[c]["correct"] += int(r["pred_condition"] == r["true_condition"])
            by_cond[c]["fallback"]+= int(r["used_fallback"])
        return {
            "total_images":      total,
            "condition_acc":     round(correct / total, 4),
            "fallback_rate":     round(fallbacks / total, 4),
            "by_condition":      dict(by_cond),
        }

    # ── Generic key/value metric ──────────────────────────────────────────────

    def log(self, key: str, value: Any):
        """Log any scalar or dict under an arbitrary key."""
        self._metrics[key] = value

    # ── Save ─────────────────────────────────────────────────────────────────

    def save(self):
        """Write all tracked data to disk."""

        # metadata
        meta = {
            "stage":    self.stage,
            "run_id":   self.run_id,
            "tag":      self.tag,
            "created":  self.created,
            "saved":    datetime.now().isoformat(),
            "elapsed_s": round(time.time() - self._start_time, 1),
            "profile":  CFG.profile.name,
        }
        (self.run_dir / "meta.json").write_text(
            json.dumps(meta, indent=2, default=_json_safe)
        )

        # epoch log → CSV + JSON
        if self._epoch_rows:
            csv_path = self.run_dir / "epoch_log.csv"
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self._epoch_rows[0].keys())
                writer.writeheader()
                writer.writerows(self._epoch_rows)
            (self.run_dir / "epoch_log.json").write_text(
                json.dumps(self._epoch_rows, indent=2)
            )

        # confusion matrix
        if self._confusion is not None:
            cm_data = {
                "labels": self._confusion_labels,
                "matrix": self._confusion,
            }
            if self._confusion_labels:
                # add per-class accuracy
                cm_data["per_class_acc"] = {
                    lbl: round(self._confusion[i][i] / max(sum(self._confusion[i]), 1), 4)
                    for i, lbl in enumerate(self._confusion_labels)
                }
            (self.run_dir / "confusion.json").write_text(
                json.dumps(cm_data, indent=2)
            )

        # label stats
        if self._label_stats:
            (self.run_dir / "label_stats.json").write_text(
                json.dumps(self._label_stats, indent=2)
            )

        # detector results
        if self._detector_results:
            (self.run_dir / "detector_results.json").write_text(
                json.dumps(self._detector_results, indent=2)
            )

        # routing log → CSV + summary JSON
        if self._routing_rows:
            csv_path = self.run_dir / "routing_log.csv"
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self._routing_rows[0].keys())
                writer.writeheader()
                writer.writerows(self._routing_rows)
            (self.run_dir / "routing_summary.json").write_text(
                json.dumps(self.routing_summary(), indent=2)
            )

        # all other metrics
        if self._metrics:
            (self.run_dir / "metrics.json").write_text(
                json.dumps(self._metrics, indent=2, default=_json_safe)
            )

        print(f"  [tracker] saved → {self.run_dir}")

    # ── Context manager ───────────────────────────────────────────────────────

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.save()

    # ── Pretty print summary ──────────────────────────────────────────────────

    def summary(self):
        print(f"\n{'='*55}")
        print(f"  Stage : {self.stage}")
        print(f"  Run   : {self.run_id}")
        print(f"  Dir   : {self.run_dir}")

        if self._epoch_rows:
            best = self.best_epoch("val_acc")
            if best:
                print(f"  Best  : epoch {best['epoch']}  val_acc={best.get('val_acc', '?'):.4f}")

        if self._detector_results:
            print("  Detector mAP@0.5:")
            for k, v in self._detector_results.items():
                print(f"    {k:<20} {v['mAP@0.5']:.4f}")

        if self._routing_rows:
            rs = self.routing_summary()
            print(f"  Routing: cond_acc={rs['condition_acc']:.3f}  "
                  f"fallback_rate={rs['fallback_rate']:.3f}")

        print(f"{'='*55}\n")


# ── Convenience: load a saved tracker run ────────────────────────────────────

def load_run(run_id: str, stage: str) -> dict:
    """
    Load all JSON artifacts from a saved tracker run into a dict.
    Useful in notebooks for plotting.
    """
    run_dir = CFG.paths.runs_dir / run_id / stage
    result  = {}
    for json_file in run_dir.glob("*.json"):
        result[json_file.stem] = json.loads(json_file.read_text())
    return result

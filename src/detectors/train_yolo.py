"""
src/detectors/train_yolo.py

Staged YOLOv8 fine-tuning.

  Stage 0  fallback            all conditions, all severities        (from base_model)
  Stage 1  condition expert    ALL data of one condition             (from the fallback)
                               backbone frozen, neck + head train
  Stage 2  severity expert     one condition x severity band         (from that condition's expert)
                               backbone + neck frozen, only the Detect head trains

Layer map for YOLOv8 n/s/m/l/x:  0-9 backbone | 10-21 neck | 22 Detect head.
`freeze=N` freezes layers 0..N-1.

Outputs
-------
  models/detectors/fallback/best.pt          stage 0
  models/detectors/<condition>/all/best.pt   stage 1  (4 models)
  models/detectors/<condition>/<sev>/best.pt stage 2  (8 models, used by the router)

Usage
-----
  python -m src.detectors.train_yolo --fallback                    # stage 0
  python -m src.detectors.train_yolo --condition fog               # stage 1, one condition
  python -m src.detectors.train_yolo --condition fog --severity low  # stage 2, one band
  python -m src.detectors.train_yolo --all                         # stages 1 + 2 for every condition
  python -m src.detectors.train_yolo --all --with-fallback         # stages 0 + 1 + 2
  python -m src.detectors.train_yolo --all --configs-only          # build splits / YAMLs only
"""

import argparse
import csv
import shutil
import sys
from pathlib import Path

import yaml

from src.settings import CFG
from src.tracker import Tracker, _make_run_id

CONDITIONS = list(CFG.dataset.conditions)
SEVERITIES = list(CFG.dataset.severities)

# Per-stage fine-tuning settings. Starting values, not tuned.
S1 = dict(freeze=CFG.detector.freeze, lr0=1e-4, epochs=150, patience=100)   # backbone frozen
S2 = dict(freeze=18,                  lr0=1e-4, epochs=150,  patience=100)   # backbone + neck frozen

GT_ROOT = CFG.paths.root / "data" / "raw" / "gt_detection_trainval"


# ── YAML config generation ────────────────────────────────────────────────────

def write_yaml(condition: str, severity: str, split_dir: Path) -> Path:
    """Write a YOLO dataset YAML for a condition/severity split (severity may be 'all')."""
    cfg_dir = Path(__file__).parent / "configs"
    cfg_dir.mkdir(exist_ok=True)

    tag = f"{condition}_{severity}"
    yaml_path = cfg_dir / f"{tag}.yaml"

    data = {
        "path":  str(split_dir),
        "train": "images/train",
        "val":   "images/val",
        "nc":    7,
        "names": {
            0: "person", 1: "bicycle", 2: "car", 3: "motorcycle",
            4: "bus", 5: "train", 6: "truck"
        }
    }
    yaml_path.write_text(yaml.dump(data, default_flow_style=False))
    return yaml_path


def write_fallback_yaml(split_dir: Path) -> Path:
    cfg_dir = Path(__file__).parent / "configs"
    cfg_dir.mkdir(exist_ok=True)
    yaml_path = cfg_dir / "fallback.yaml"
    data = {
        "path":  str(split_dir),
        "train": "images/train",
        "val":   "images/val",
        "nc":    7,
        "names": {0:"person",1:"bicycle",2:"car",3:"motorcycle",4:"bus",5:"train",6:"truck"}
    }
    yaml_path.write_text(yaml.dump(data, default_flow_style=False))
    return yaml_path


# ── Split preparation ─────────────────────────────────────────────────────────

def _load_severity_frame_ids(condition: str, severity: str, split: str) -> set[str]:
    master = CFG.paths.label_dir / "master_labels.csv"
    if not master.exists():
        raise FileNotFoundError(f"master_labels.csv not found at {master}")
    ids = set()
    with open(master, newline="") as f:
        for row in csv.DictReader(f):
            if (row["condition"] == condition and
                row["split"] == split and
                row["severity"] == severity):
                ids.add(row["frame_id"])
    return ids


def _symlink_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    try:
        dst.symlink_to(src)
    except (OSError, NotImplementedError):
        shutil.copy2(src, dst)


def prepare_split(condition: str, severity: str) -> Path:
    """Stage 2: one condition x severity band."""
    tag = f"{condition}_{severity}"
    split_dir = CFG.paths.splits_dir / tag

    for yolo_split, acdc_split in [("train", "train"), ("val", "val")]:
        frame_ids = _load_severity_frame_ids(condition, severity, acdc_split)
        adv_scenes = CFG.paths.rgb_root / condition / acdc_split

        img_out = split_dir / "images" / yolo_split
        label_out = split_dir / "labels" / yolo_split
        img_out.mkdir(parents=True, exist_ok=True)
        label_out.mkdir(parents=True, exist_ok=True)

        for scene_dir in sorted(adv_scenes.iterdir()):
            if not scene_dir.is_dir():
                continue
            for img_path in sorted(scene_dir.glob("*.png")):
                frame_id = img_path.stem.replace("_rgb_anon", "")
                if frame_id not in frame_ids:
                    continue
                _symlink_or_copy(img_path, img_out / img_path.name)

                # label
                label_src = GT_ROOT / condition / acdc_split / scene_dir.name / f"{frame_id}.txt"
                if label_src.exists():
                    _symlink_or_copy(label_src, label_out / f"{img_path.stem}.txt")

    return split_dir


def prepare_condition_split(condition: str) -> Path:
    """Stage 1: every train/val image of one condition, regardless of severity."""
    split_dir = CFG.paths.splits_dir / f"{condition}_all"

    for yolo_split, acdc_split in [("train", "train"), ("val", "val")]:
        img_out = split_dir / "images" / yolo_split
        label_out = split_dir / "labels" / yolo_split
        img_out.mkdir(parents=True, exist_ok=True)
        label_out.mkdir(parents=True, exist_ok=True)

        scenes = CFG.paths.rgb_root / condition / acdc_split
        if not scenes.exists():
            continue
        for scene_dir in sorted(scenes.iterdir()):
            if not scene_dir.is_dir():
                continue
            for img_path in sorted(scene_dir.glob("*.png")):
                frame_id = img_path.stem.replace("_rgb_anon", "")
                _symlink_or_copy(img_path, img_out / img_path.name)
                label_src = GT_ROOT / condition / acdc_split / scene_dir.name / f"{frame_id}.txt"
                if label_src.exists():
                    _symlink_or_copy(label_src, label_out / f"{img_path.stem}.txt")

    return split_dir


def prepare_fallback_split() -> Path:
    split_dir = CFG.paths.splits_dir / "fallback"
    for yolo_split, acdc_split in [("train", "train"), ("val", "val")]:
        img_out = split_dir / "images" / yolo_split
        label_out = split_dir / "labels" / yolo_split
        img_out.mkdir(parents=True, exist_ok=True)
        label_out.mkdir(parents=True, exist_ok=True)

        for condition in CONDITIONS:
            scenes = CFG.paths.rgb_root / condition / acdc_split
            if not scenes.exists():
                continue
            for scene_dir in sorted(scenes.iterdir()):
                if not scene_dir.is_dir():
                    continue
                for img_path in sorted(scene_dir.glob("*.png")):
                    frame_id = img_path.stem.replace("_rgb_anon", "")
                    dst_name = f"{condition}_{img_path.name}"
                    _symlink_or_copy(img_path, img_out / dst_name)
                    label_src = GT_ROOT / condition / acdc_split / scene_dir.name / f"{frame_id}.txt"
                    if label_src.exists():
                        _symlink_or_copy(label_src, label_out / f"{condition}_{img_path.stem}.txt")
    return split_dir


# ── Training ──────────────────────────────────────────────────────────────────

def _count(split_dir: Path, split: str) -> int:
    return len(list((split_dir / "images" / split).glob("*.png")))


def _finetune(tag: str, yaml_path: Path, weights: Path, out_dir: Path, hp: dict,
              run_id: str, log_condition: str, log_severity: str):
    """Shared fine-tuning call for stages 1 and 2."""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[error] pip install ultralytics")
        sys.exit(1)

    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights))
    results = model.train(
        data=str(yaml_path),
        epochs=hp["epochs"],
        patience=hp["patience"],
        imgsz=CFG.detector.img_size,
        batch=CFG.profile.det_batch,
        device=CFG.profile.det_device,
        freeze=hp["freeze"],
        optimizer="AdamW",                  # explicit, so lr0 is honoured (optimizer=auto ignores it)
        lr0=hp["lr0"],
        lrf=CFG.detector.lrf,
        momentum=CFG.detector.momentum,
        weight_decay=CFG.detector.weight_decay,
        warmup_epochs=CFG.detector.warmup_epochs,
        project=str(out_dir),
        name="train",
        exist_ok=True,
        verbose=False,
    )

    with Tracker(stage=f"detector_{tag}", run_id=run_id) as t:
        if hasattr(results, "results_dict"):
            rd = results.results_dict
            t.log_detector(log_condition, log_severity,
                           rd.get("metrics/mAP50(B)", 0.0),
                           rd.get("metrics/mAP50-95(B)", 0.0))
        t.summary()

    best_src = out_dir / "train" / "weights" / "best.pt"
    if best_src.exists():
        shutil.copy2(best_src, out_dir / "best.pt")


def train_condition(condition: str, run_id: str, configs_only: bool = False):
    """Stage 1: condition expert, initialised from the fallback."""
    tag = f"{condition}_all"
    split_dir = prepare_condition_split(condition)
    yaml_path = write_yaml(condition, "all", split_dir)
    print(f"[train_yolo] {tag}  train={_count(split_dir, 'train')}  "
          f"val={_count(split_dir, 'val')}  yaml={yaml_path.name}")
    if configs_only:
        return

    base = Path(CFG.detector.specialist_base)          # fallback best.pt
    if not base.exists():
        raise SystemExit(f"[error] fallback weights not found: {base}\n"
                         "  Train stage 0 first: python -m src.detectors.train_yolo --fallback")

    _finetune(tag, yaml_path, base, CFG.paths.detectors / condition / "all",
              S1, run_id, condition, "all")


def train_model(condition: str, severity: str, run_id: str, configs_only: bool = False):
    """Stage 2: severity expert, initialised from the condition expert."""
    tag = f"{condition}_{severity}"
    split_dir = prepare_split(condition, severity)
    yaml_path = write_yaml(condition, severity, split_dir)
    print(f"[train_yolo] {tag}  train={_count(split_dir, 'train')}  "
          f"val={_count(split_dir, 'val')}  yaml={yaml_path.name}")
    if configs_only:
        return

    base = CFG.paths.detectors / condition / "all" / "best.pt"
    if not base.exists():
        raise SystemExit(f"[error] stage-1 weights not found: {base}\n"
                         f"  Train it first: python -m src.detectors.train_yolo --condition {condition}")

    _finetune(tag, yaml_path, base, CFG.paths.detectors / condition / severity,
              S2, run_id, condition, severity)


def train_fallback(run_id: str, configs_only: bool = False):
    """Stage 0: generalist on all conditions."""
    split_dir = prepare_fallback_split()
    yaml_path = write_fallback_yaml(split_dir)
    print(f"[train_yolo] fallback  yaml={yaml_path.name}")
    if configs_only:
        return

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[error] pip install ultralytics")
        sys.exit(1)

    out_dir = CFG.paths.fallback_det
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(CFG.detector.base_model)
    results = model.train(
        data=str(yaml_path),
        epochs=CFG.detector.epochs,
        imgsz=CFG.detector.img_size,
        batch=CFG.profile.det_batch,
        device=CFG.profile.det_device,
        project=str(out_dir),
        name="train",
        exist_ok=True,
        verbose=False,
    )

    with Tracker(stage="detector_fallback", run_id=run_id) as t:
        if hasattr(results, "results_dict"):
            rd = results.results_dict
            t.log_detector("all", "fallback",
                           rd.get("metrics/mAP50(B)", 0.0),
                           rd.get("metrics/mAP50-95(B)", 0.0))
        t.summary()

    best_src = out_dir / "train" / "weights" / "best.pt"
    if best_src.exists():
        shutil.copy2(best_src, out_dir / "best.pt")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default=None)
    ap.add_argument("--severity", default=None)
    ap.add_argument("--all", action="store_true", help="stages 1 + 2 for every condition")
    ap.add_argument("--with-fallback", action="store_true", help="with --all: train stage 0 first")
    ap.add_argument("--fallback", action="store_true")
    ap.add_argument("--configs-only", action="store_true")
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()

    run_id = args.run_id or _make_run_id()

    if args.all:
        if args.with_fallback:
            train_fallback(run_id, args.configs_only)
        for cond in CONDITIONS:
            train_condition(cond, run_id, args.configs_only)
            for sev in SEVERITIES:
                train_model(cond, sev, run_id, args.configs_only)
    elif args.fallback:
        train_fallback(run_id, args.configs_only)
    elif args.condition and args.severity:
        train_model(args.condition, args.severity, run_id, args.configs_only)
    elif args.condition:
        train_condition(args.condition, run_id, args.configs_only)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()

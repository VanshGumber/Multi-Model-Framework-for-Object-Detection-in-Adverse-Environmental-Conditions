"""
src/settings.py

Single source of truth for every tunable in the Capstone pipeline.
Switch machine profiles by changing ACTIVE_PROFILE at the top of this file.

Usage anywhere in the codebase:
  from src.settings import CFG
  print(CFG.batch_size)          # respects active profile
  print(CFG.paths.rgb_root)      # resolved absolute path
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
ACTIVE_PROFILE = "laptop"       # "laptop" | "gpu_pc" | "cluster"
# ─────────────────────────────────────────────────────────────────────────────

_ROOT = Path(__file__).resolve().parent.parent


# ── Path config ───────────────────────────────────────────────────────────────

@dataclass
class Paths:
    root:           Path = _ROOT

    # raw data
    rgb_root:       Path = _ROOT / "data" / "raw" / "rgb_anon"
    pan_root:       Path = _ROOT / "data" / "raw" / "gt_panoptic_trainval" / "gt_panoptic"

    # cache & processed
    cache_root:     Path = _ROOT / "data" / "cache"
    label_dir:      Path = _ROOT / "data" / "processed" / "severity_labels"
    splits_dir:     Path = _ROOT / "data" / "processed" / "splits"

    # models
    models_root:    Path = _ROOT / "models"
    condition_clf:  Path = _ROOT / "models" / "condition_clf"
    severity_clf:   Path = _ROOT / "models" / "severity_clf"
    detectors:      Path = _ROOT / "models" / "detectors"
    fallback_det:   Path = _ROOT / "models" / "detectors" / "fallback"

    # experiments
    runs_dir:       Path = _ROOT / "experiments" / "runs"
    tracker_dir:    Path = _ROOT / "experiments" / "runs"

    # notebooks
    notebooks:      Path = _ROOT / "notebooks"


# ── Dataset constants ──────────────────────────────────────────

@dataclass
class DatasetCfg:
    conditions:     tuple = ("fog", "rain", "snow", "night")
    severities:     tuple = ("low", "high")
    splits:         tuple = ("train", "val")
    img_h:          int   = 1080
    img_w:          int   = 1920

    # ACDC isthing category IDs → YOLO COCO class IDs
    acdc_to_yolo:   dict  = field(default_factory=lambda: {
        24: 0,   # person
        25: 0,   # rider  → person
        26: 2,   # car
        27: 7,   # truck
        28: 5,   # bus
        31: 6,   # train
        32: 3,   # motorcycle
        33: 1,   # bicycle
    })

    # YOLO thing class IDs used in baseline_infer
    yolo_thing_ids: tuple = (0, 1, 2, 3, 5, 6, 7)


# ── Labelling pipeline ────────────────────────────────────────────────────────

@dataclass
class LabellingCfg:
    baseline_model: str   = "yolov8n.pt"   # auto-downloaded
    baseline_conf:  float = 0.25
    split_pct:      float = 50.0           # percentile boundary low / high (median split)


# ── Condition classifier ───────────────────────────────────────────────────────

@dataclass
class ConditionClfCfg:
    img_size:       int   = 320
    num_classes:    int   = 4
    dropout:        float = 0.4
    # training
    epochs:         int   = 30
    lr:             float = 1e-3
    lr_min_ratio:   float = 0.01           # cosine annealing eta_min = lr * ratio
    # augmentation
    hflip:          bool  = True
    color_jitter:   tuple = (0.2, 0.2, 0.1, 0.05)   # brightness, contrast, saturation, hue
    # inference
    confidence_threshold: float = 0.70    # below this → fallback detector


# ── Severity classifier ────────────────────────────────────────────────────────

@dataclass
class SeverityClfCfg:
    img_size:       int   = 320
    num_classes:    int   = 2
    dropout:        float = 0.4
    epochs:         int   = 64
    lr:             float = 1e-3
    lr_min_ratio:   float = 0.01
    hflip:          bool  = True
    color_jitter:   tuple = (0, 0, 0, 0)


# ── YOLOv8 detectors ──────────────────────────────────────────────────────────

@dataclass
class DetectorCfg:
    base_model:     str   = "yolov8s.pt"
    specialist_base: str = str(_ROOT / "models" / "detectors" / "fallback" / "best.pt")
    img_size:       int   = 960
    epochs:         int   = 150
    lr0:            float = 0.01
    lrf:            float = 0.01
    momentum:       float = 0.937
    weight_decay:   float = 5e-4
    warmup_epochs:  float = 0.0
    conf_threshold: float = 0.25
    iou_threshold:  float = 0.45
    freeze: int = 6
    


# ── Router ─────────────────────────────────────────────────────────────────────

@dataclass
class RouterCfg:
    condition_conf_threshold:  float = 0.70   # below → fallback
    severity_conf_threshold:   float = 0.60   # below → use severity_default detector
    severity_default:          str   = "low"  # safe default when severity clf is unsure
    fallback_on_no_instances:  bool  = True   # if mask has 0 instances → fallback


# ── GradCAM ────────────────────────────────────────────────────────────────────

@dataclass
class GradCAMCfg:
    # Target layer name inside ConditionCNN / SeverityCNN
    # Last conv block before global avg pool
    target_layer:   str   = "features.3"    # 4th conv block
    alpha:          float = 0.5             # heatmap overlay opacity
    colormap:       str   = "jet"


# ── Machine profiles ───────────────────────────────────────────────────────────

@dataclass
class MachineProfile:
    name:           str
    device:         str   # "cpu" | "cuda" | "cuda:0" | "mps"
    num_workers:    int
    # condition clf
    cond_batch:     int
    # severity clf
    sev_batch:      int
    # yolo detector fine-tuning
    det_batch:      int
    det_device:     str   # yolo uses "cpu" or device index "0"
    # baseline infer
    infer_batch:    int   # images per YOLO call (1 = safest on low RAM)
    # misc
    pin_memory:     bool
    amp:            bool  # automatic mixed precision (GPU only)
    note:           str   = ""


PROFILES: dict[str, MachineProfile] = {

    "laptop": MachineProfile(
        name         = "laptop",
        device       = "cpu",
        num_workers  = 0,       # 0 = main process only, avoids Windows/macOS fork issues
        cond_batch   = 8,
        sev_batch    = 8,
        det_batch    = 4,
        det_device   = "cpu",
        infer_batch  = 1,
        pin_memory   = False,
        amp          = False,
        note         = "Laptop (No GPU)"
    ),

    "gpu_pc": MachineProfile(
        name         = "gpu_pc",
        device       = "cuda",
        num_workers  = 8,
        cond_batch   = 64,
        sev_batch    = 16,
        det_batch    = 32,
        det_device   = "0",     # YOLO uses device index string
        infer_batch  = 1,
        pin_memory   = True,
        amp          = True,
        note         = "PC (Has GPU)"
    ),

    "cluster": MachineProfile(
        name         = "cluster",
        device       = "cuda",
        num_workers  = 16,
        cond_batch   = 128,
        sev_batch    = 128,
        det_batch    = 32,
        det_device   = "0",
        infer_batch  = 1,
        pin_memory   = True,
        amp          = True,
        note         = "Server rack"
    ),
}


# ── Master config object ───────────────────────────────────────────────────────

@dataclass
class Config:
    profile:    MachineProfile
    paths:      Paths      = field(default_factory=Paths)
    dataset:    DatasetCfg = field(default_factory=DatasetCfg)
    labelling:  LabellingCfg  = field(default_factory=LabellingCfg)
    condition:  ConditionClfCfg = field(default_factory=ConditionClfCfg)
    severity:   SeverityClfCfg  = field(default_factory=SeverityClfCfg)
    detector:   DetectorCfg   = field(default_factory=DetectorCfg)
    router:     RouterCfg     = field(default_factory=RouterCfg)
    gradcam:    GradCAMCfg    = field(default_factory=GradCAMCfg)

    # convenience passthrough to active profile
    @property
    def device(self):      return self.profile.device
    @property
    def num_workers(self): return self.profile.num_workers
    @property
    def pin_memory(self):  return self.profile.pin_memory
    @property
    def amp(self):         return self.profile.amp


def _build() -> Config:
    if ACTIVE_PROFILE not in PROFILES:
        raise ValueError(
            f"Unknown profile '{ACTIVE_PROFILE}'. "
            f"Choose from: {list(PROFILES.keys())}"
        )
    return Config(profile=PROFILES[ACTIVE_PROFILE])


# Module-level singleton — import this everywhere
CFG: Config = _build()


# ── CLI: print current config ──────────────────────────────────────────────────

if __name__ == "__main__":
    import json

    def _serialise(obj):
        if isinstance(obj, Path):    return str(obj)
        if isinstance(obj, (tuple, list)): return list(obj)
        if hasattr(obj, "__dict__"): return obj.__dict__
        return str(obj)

    print(f"\n{'='*60}")
    print(f"  Active profile: {CFG.profile.name}")
    print(f"  Note: {CFG.profile.note}")
    print(f"  Device: {CFG.device}  |  Workers: {CFG.num_workers}  |  AMP: {CFG.amp}")
    print(f"{'='*60}\n")
    print(json.dumps(CFG.__dict__, indent=2, default=_serialise))

"""
src/pipeline/router.py

Confidence-gated adaptive router.

Routing logic
-------------
1. Run condition classifier → predicted condition + confidence
2. If confidence < CFG.router.condition_conf_threshold → fallback detector
3. Else run severity classifier for predicted condition → severity + confidence
4. If severity confidence < CFG.router.severity_conf_threshold → use CFG.router.severity_default
5. Dispatch to specialised detector for (condition, severity)

All routing decisions are optionally logged via Tracker.

Usage (programmatic)
---------------------
  from src.pipeline.router import Router

  router = Router()
  result = router.route("path/to/image.png")
  print(result.detections)      # list of dicts with bbox, class, confidence
  print(result.routing_info)    # what decisions were made and why
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import numpy as np

from src.settings import CFG


CONDITIONS = list(CFG.dataset.conditions)
SEVERITIES = list(CFG.dataset.severities)


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class Detection:
    class_id:   int
    class_name: str
    confidence: float
    bbox_xyxy:  list[float]   # [x1, y1, x2, y2] pixel coords


@dataclass
class RoutingInfo:
    pred_condition:   str
    cond_confidence:  float
    used_fallback:    bool
    pred_severity:    Optional[str]
    sev_confidence:   Optional[float]
    model_used:       str   # e.g. "fog_high" or "fallback"


@dataclass
class RouteResult:
    frame_id:     str
    detections:   list[Detection]
    routing_info: RoutingInfo


# ── Model loader (lazy, cached) ───────────────────────────────────────────────

class _ModelCache:
    """Loads models on first access and keeps them in memory."""

    def __init__(self):
        self._condition_clf  = None
        self._severity_clfs: dict[str, object] = {}
        self._detectors:     dict[str, object] = {}
        self._fallback       = None
        self._device         = torch.device(CFG.device)

    def _load_torch_model(self, ckpt_path: Path, model_fn):
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {ckpt_path}\n"
                "Train the model first before running the router."
            )
        from src.classifiers.condition_cnn import build_model as build_cond
        from src.classifiers.severity_cnn  import build_model as build_sev
        builder = build_cond if model_fn == "condition" else build_sev
        model   = builder().to(self._device)
        ckpt    = torch.load(ckpt_path, map_location=self._device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        return model

    @property
    def condition_clf(self):
        if self._condition_clf is None:
            ckpt = CFG.paths.condition_clf / "best.pt"
            self._condition_clf = self._load_torch_model(ckpt, "condition")
        return self._condition_clf

    def severity_clf(self, condition: str):
        if condition not in self._severity_clfs:
            ckpt = CFG.paths.severity_clf / condition / "best.pt"
            self._severity_clfs[condition] = self._load_torch_model(ckpt, "severity")
        return self._severity_clfs[condition]

    def detector(self, condition: str, severity: str):
        key = f"{condition}_{severity}"
        if key not in self._detectors:
            from ultralytics import YOLO
            ckpt = CFG.paths.detectors / condition / severity / "best.pt"
            if not ckpt.exists():
                raise FileNotFoundError(f"Detector not found: {ckpt}")
            self._detectors[key] = YOLO(str(ckpt))
        return self._detectors[key]

    @property
    def fallback(self):
        if self._fallback is None:
            from ultralytics import YOLO
            ckpt = CFG.paths.fallback_det / "best.pt"
            if not ckpt.exists():
                raise FileNotFoundError(f"Fallback detector not found: {ckpt}")
            self._fallback = YOLO(str(ckpt))
        return self._fallback


# ── Transforms (shared with classifiers) ─────────────────────────────────────

def _get_val_transform():
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize((CFG.condition.img_size, CFG.condition.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


# ── Router ────────────────────────────────────────────────────────────────────

class Router:
    """
    Main routing object. Instantiate once and call .route() per image.

    Parameters
    ----------
    tracker : Tracker | None
        Optional Tracker instance. If provided, every routing decision
        is logged via tracker.log_routing().
    """

    def __init__(self, tracker=None):
        self._cache     = _ModelCache()
        self._transform = _get_val_transform()
        self._tracker   = tracker
        self._device    = torch.device(CFG.device)

    def _load_image_tensor(self, image_path: Path):
        from PIL import Image
        img = Image.open(image_path).convert("RGB")
        return self._transform(img).unsqueeze(0).to(self._device)

    def _classify_condition(self, tensor) -> tuple[str, float]:
        """Returns (predicted_condition, confidence)."""
        with torch.no_grad():
            logits = self._cache.condition_clf(tensor)
            probs  = torch.softmax(logits, dim=1)[0]
        idx  = probs.argmax().item()
        conf = probs[idx].item()
        return CONDITIONS[idx], conf

    def _classify_severity(self, tensor, condition: str) -> tuple[str, float]:
        """Returns (predicted_severity, confidence)."""
        with torch.no_grad():
            logits = self._cache.severity_clf(condition)(tensor)
            probs  = torch.softmax(logits, dim=1)[0]
        idx  = probs.argmax().item()
        conf = probs[idx].item()
        return SEVERITIES[idx], conf

    def _run_detector(self, image_path: Path, model) -> list[Detection]:
        """Run a YOLO detector and return structured detections."""
        results = model(
            str(image_path),
            conf    = CFG.detector.conf_threshold,
            iou     = CFG.detector.iou_threshold,
            imgsz   = CFG.detector.img_size, 
            verbose = False,
        )
        detections = []
        for r in results:
            if r.boxes is None:
                continue
            for j in range(len(r.boxes)):
                cls_id = int(r.boxes.cls[j].item())
                x1, y1, x2, y2 = r.boxes.xyxy[j].tolist()
                detections.append(Detection(
                    class_id   = cls_id,
                    class_name = model.names[cls_id],
                    confidence = round(float(r.boxes.conf[j].item()), 4),
                    bbox_xyxy  = [round(v, 1) for v in [x1, y1, x2, y2]],
                ))
        return detections

    def route(self, image_path: str | Path,
              true_condition: str | None = None) -> RouteResult:
        """
        Route one image through the full pipeline.

        Parameters
        ----------
        image_path      : path to input image
        true_condition  : ground-truth condition (optional, used for tracker logging)

        Returns
        -------
        RouteResult with detections and routing metadata
        """
        image_path = Path(image_path)
        frame_id   = image_path.stem.replace("_rgb_anon", "")
        tensor     = self._load_image_tensor(image_path)

        # ── Step 1: condition classification ──────────────────────────────
        pred_cond, cond_conf = self._classify_condition(tensor)

        # ── Step 2: confidence gate ────────────────────────────────────────
        if cond_conf < CFG.router.condition_conf_threshold:
            detections   = self._run_detector(image_path, self._cache.fallback)
            routing_info = RoutingInfo(
                pred_condition  = pred_cond,
                cond_confidence = cond_conf,
                used_fallback   = True,
                pred_severity   = None,
                sev_confidence  = None,
                model_used      = "fallback",
            )
        else:
            # ── Step 3: severity classification ───────────────────────────
            pred_sev, sev_conf = self._classify_severity(tensor, pred_cond)

            # ── Step 4: severity confidence gate ──────────────────────────
            if sev_conf < CFG.router.severity_conf_threshold:
                pred_sev = CFG.router.severity_default   # safe default

            # ── Step 5: dispatch ──────────────────────────────────────────
            detector     = self._cache.detector(pred_cond, pred_sev)
            detections   = self._run_detector(image_path, detector)
            routing_info = RoutingInfo(
                pred_condition  = pred_cond,
                cond_confidence = cond_conf,
                used_fallback   = False,
                pred_severity   = pred_sev,
                sev_confidence  = sev_conf,
                model_used      = f"{pred_cond}_{pred_sev}",
            )

        result = RouteResult(
            frame_id     = frame_id,
            detections   = detections,
            routing_info = routing_info,
        )

        # ── Tracker logging ────────────────────────────────────────────────
        if self._tracker is not None:
            self._tracker.log_routing(
                frame_id        = frame_id,
                true_condition  = true_condition or "unknown",
                pred_condition  = routing_info.pred_condition,
                cond_confidence = routing_info.cond_confidence,
                pred_severity   = routing_info.pred_severity,
                sev_confidence  = routing_info.sev_confidence,
                model_used      = routing_info.model_used,
                used_fallback   = routing_info.used_fallback,
                detections      = len(detections),
            )

        return result

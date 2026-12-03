"""
src/xai/gradcam.py

GradCAM implementation for ConditionCNN and SeverityCNN.

Generates a heatmap showing which spatial regions most influenced
the model's classification decision — used to verify that classifiers
attend to meaningful degradation cues rather than spurious correlations.

Usage
-----
  from src.xai.gradcam import GradCAM
  from src.classifiers.condition_cnn import build_model

  model = build_model()
  # load weights...

  cam = GradCAM(model, target_layer="features.3")
  heatmap = cam(image_tensor, class_idx=0)   # shape: (H, W), values 0–1
"""

from __future__ import annotations
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path

from src.settings import CFG


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping.

    Parameters
    ----------
    model        : nn.Module     Trained classifier (ConditionCNN or SeverityCNN)
    target_layer : str           Dot-path to the conv layer to hook.
                                 Default: CFG.gradcam.target_layer ("features.3")

    The last conv block before global average pooling is the standard
    GradCAM target. For our 4-block architecture that is "features.3".
    """

    def __init__(self, model: nn.Module,
                 target_layer: str | None = None):
        self.model        = model
        self.target_layer = target_layer or CFG.gradcam.target_layer
        self._activations = None
        self._gradients   = None
        self._hooks: list = []
        self._register_hooks()

    # ── Hook registration ─────────────────────────────────────────────────────

    def _get_layer(self) -> nn.Module:
        """Traverse dot-path like 'features.3' to get the layer."""
        layer = self.model
        for part in self.target_layer.split("."):
            layer = layer[int(part)] if part.isdigit() else getattr(layer, part)
        return layer

    def _register_hooks(self):
        layer = self._get_layer()

        def forward_hook(module, input, output):
            self._activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self._gradients = grad_out[0].detach()

        self._hooks.append(layer.register_forward_hook(forward_hook))
        self._hooks.append(layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    # ── Forward pass ─────────────────────────────────────────────────────────

    def __call__(self, tensor: torch.Tensor,
                 class_idx: int | None = None) -> np.ndarray:
        """
        Compute GradCAM heatmap for one image.

        Parameters
        ----------
        tensor    : (1, C, H, W) float tensor, already normalised
        class_idx : target class index. If None, uses the predicted class.

        Returns
        -------
        heatmap : np.ndarray shape (H, W), values in [0, 1]
                  Spatial resolution matches the target layer output,
                  upsampled to match the input image dimensions.
        """
        self.model.eval()
        tensor = tensor.requires_grad_(True)

        logits = self.model(tensor)
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        self.model.zero_grad()
        logits[0, class_idx].backward()

        # global average pool the gradients over spatial dims
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        # weighted combination of activation maps
        cam = (weights * self._activations).sum(dim=1, keepdim=True)  # (1, 1, H', W')
        cam = torch.relu(cam)

        # normalise to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)

        # upsample to input size
        input_h = tensor.shape[2]
        input_w = tensor.shape[3]
        cam_tensor = torch.from_numpy(cam).unsqueeze(0).unsqueeze(0)
        cam_up = torch.nn.functional.interpolate(
            cam_tensor, size=(input_h, input_w),
            mode="bilinear", align_corners=False
        ).squeeze().numpy()

        return cam_up   # (H, W) float32, 0–1

    def predict(self, tensor: torch.Tensor) -> tuple[int, float]:
        """Return (class_idx, confidence) for a tensor without computing CAM."""
        self.model.eval()
        with torch.no_grad():
            probs = torch.softmax(self.model(tensor), dim=1)[0]
        idx = probs.argmax().item()
        return idx, probs[idx].item()

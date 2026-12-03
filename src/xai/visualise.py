"""
src/xai/visualise.py

Visualisation utilities:
  1. Overlay GradCAM heatmap on input image
  2. Draw detection bounding boxes with routing metadata
  3. Side-by-side comparison panel (original | heatmap | detections)

Usage
-----
  from src.xai.visualise import overlay_heatmap, draw_detections, comparison_panel

  heatmap = cam(tensor)
  vis     = overlay_heatmap(image_pil, heatmap)
  vis.save("output.png")
"""

from __future__ import annotations
from pathlib import Path

import numpy as np

from src.settings import CFG


# ── Colour maps ───────────────────────────────────────────────────────────────

# Per-condition accent colours for box drawing (RGB)
CONDITION_COLOURS = {
    "fog":   (180, 180, 255),
    "rain":  (100, 180, 255),
    "snow":  (220, 240, 255),
    "night": (255, 200,  80),
}
FALLBACK_COLOUR = (200, 200, 200)

SEVERITY_COLOURS = {
    "low":    (100, 220, 100),
    "high":   (255,  80,  80),
}


def _pil_to_np(img) -> np.ndarray:
    return np.array(img, dtype=np.float32) / 255.0


def _np_to_pil(arr: np.ndarray):
    from PIL import Image
    return Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))


# ── Heatmap overlay ───────────────────────────────────────────────────────────

def overlay_heatmap(image_pil, heatmap: np.ndarray,
                    alpha: float | None = None,
                    colormap: str | None = None):
    """
    Overlay a GradCAM heatmap on the original image.

    Parameters
    ----------
    image_pil : PIL.Image   Original RGB image (any size)
    heatmap   : np.ndarray  (H, W) float32 in [0, 1], already upsampled
    alpha     : float       Heatmap opacity. Default: CFG.gradcam.alpha
    colormap  : str         Matplotlib colormap name. Default: CFG.gradcam.colormap

    Returns
    -------
    PIL.Image  RGB composite
    """
    import matplotlib.pyplot as plt
    from PIL import Image

    alpha    = alpha    or CFG.gradcam.alpha
    colormap = colormap or CFG.gradcam.colormap

    # Resize heatmap to match image if needed
    h, w = np.array(image_pil).shape[:2]
    if heatmap.shape != (h, w):
        import torch
        ht = torch.from_numpy(heatmap).unsqueeze(0).unsqueeze(0)
        ht = torch.nn.functional.interpolate(ht, size=(h, w),
                                             mode="bilinear", align_corners=False)
        heatmap = ht.squeeze().numpy()

    cmap     = plt.get_cmap(colormap)
    heat_rgb = cmap(heatmap)[:, :, :3]   # drop alpha channel from colormap

    img_np = _pil_to_np(image_pil)
    composite = img_np * (1 - alpha) + heat_rgb * alpha
    return _np_to_pil(composite)


# ── Detection drawing ─────────────────────────────────────────────────────────

def draw_detections(image_pil, detections: list,
                    routing_info=None,
                    thickness: int = 2):
    """
    Draw bounding boxes and class labels on image.

    Parameters
    ----------
    image_pil    : PIL.Image
    detections   : list of Detection dataclass instances (from router.py)
    routing_info : RoutingInfo | None   Used to colour boxes by condition
    thickness    : int   Box line thickness in pixels
    """
    from PIL import ImageDraw, ImageFont

    img  = image_pil.copy()
    draw = ImageDraw.Draw(img)

    if routing_info is not None and not routing_info.used_fallback:
        box_colour = CONDITION_COLOURS.get(
            routing_info.pred_condition, FALLBACK_COLOUR
        )
    else:
        box_colour = FALLBACK_COLOUR

    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except Exception:
        font = ImageFont.load_default()

    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det.bbox_xyxy]
        for t in range(thickness):
            draw.rectangle([x1-t, y1-t, x2+t, y2+t], outline=box_colour)

        label = f"{det.class_name} {det.confidence:.2f}"
        # label background
        bbox_text = draw.textbbox((x1, y1 - 18), label, font=font)
        draw.rectangle(bbox_text, fill=box_colour)
        draw.text((x1, y1 - 18), label, fill=(0, 0, 0), font=font)

    return img


# ── Routing label banner ──────────────────────────────────────────────────────

def draw_routing_banner(image_pil, routing_info, font_size: int = 20):
    """
    Draw a top banner on the image showing routing metadata.
    """
    from PIL import Image, ImageDraw, ImageFont

    ri = routing_info
    if ri.used_fallback:
        text = (f"FALLBACK  |  pred: {ri.pred_condition}  "
                f"conf={ri.cond_confidence:.2f}  (below threshold)")
        bg = (80, 80, 80)
    else:
        text = (f"{ri.pred_condition.upper()}  |  "
                f"severity: {ri.pred_severity}  "
                f"(cond_conf={ri.cond_confidence:.2f}  "
                f"sev_conf={ri.sev_confidence:.2f})")
        bg = CONDITION_COLOURS.get(ri.pred_condition, (100, 100, 100))

    banner_h = font_size + 12
    banner   = Image.new("RGB", (image_pil.width, banner_h), bg)
    draw     = ImageDraw.Draw(banner)
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()
    draw.text((8, 6), text, fill=(255, 255, 255), font=font)

    combined = Image.new("RGB", (image_pil.width, image_pil.height + banner_h))
    combined.paste(banner,    (0, 0))
    combined.paste(image_pil, (0, banner_h))
    return combined


# ── Full comparison panel ─────────────────────────────────────────────────────

def comparison_panel(image_pil, heatmap: np.ndarray,
                     detections: list, routing_info,
                     label: str = "",
                     save_path: Path | None = None):
    """
    Three-panel horizontal layout:
      [Original + routing banner] | [GradCAM overlay] | [Detections]

    Parameters
    ----------
    image_pil    : PIL.Image
    heatmap      : np.ndarray (H, W) GradCAM output
    detections   : list of Detection instances
    routing_info : RoutingInfo instance
    label        : optional title string
    save_path    : if provided, saves the panel as PNG

    Returns
    -------
    PIL.Image  Wide composite panel
    """
    from PIL import Image, ImageDraw, ImageFont

    w, h = image_pil.size

    panel_orig = draw_routing_banner(image_pil, routing_info)
    panel_cam  = overlay_heatmap(image_pil, heatmap)
    panel_det  = draw_detections(image_pil, detections, routing_info)

    # equalise heights after banner
    banner_h = panel_orig.height - h
    panel_cam_padded = Image.new("RGB", (w, h + banner_h), (30, 30, 30))
    panel_cam_padded.paste(panel_cam, (0, banner_h))
    panel_det_padded = Image.new("RGB", (w, h + banner_h), (30, 30, 30))
    panel_det_padded.paste(panel_det, (0, banner_h))

    total_w  = w * 3 + 4   # 2px gaps
    total_h  = h + banner_h + (30 if label else 0)
    panel    = Image.new("RGB", (total_w, total_h), (20, 20, 20))

    panel.paste(panel_orig,       (0,       0))
    panel.paste(panel_cam_padded, (w + 2,   0))
    panel.paste(panel_det_padded, (w * 2 + 4, 0))

    # panel labels
    draw = ImageDraw.Draw(panel)
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except Exception:
        font = ImageFont.load_default()

    for i, sublabel in enumerate(["Original + Route", "GradCAM", "Detections"]):
        draw.text((i * (w + 2) + 4, h + banner_h + 4),
                  sublabel, fill=(180, 180, 180), font=font)

    if label:
        draw.text((4, 4), label, fill=(255, 255, 255), font=font)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        panel.save(save_path)

    return panel


# ── Batch visualisation ───────────────────────────────────────────────────────

def visualise_batch(image_paths: list[Path], router, cam,
                    output_dir: Path, n_max: int = 20):
    """
    Run router + GradCAM on up to n_max images and save comparison panels.

    Parameters
    ----------
    image_paths : list of Path
    router      : Router instance
    cam         : GradCAM instance (condition classifier)
    output_dir  : where to save PNGs
    n_max       : maximum number of images to process
    """
    import torch
    from PIL import Image
    from torchvision import transforms

    output_dir.mkdir(parents=True, exist_ok=True)
    transform = transforms.Compose([
        transforms.Resize((CFG.condition.img_size, CFG.condition.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    for i, img_path in enumerate(image_paths[:n_max]):
        pil_img = Image.open(img_path).convert("RGB")
        tensor  = transform(pil_img).unsqueeze(0)

        # routing
        result  = router.route(img_path)
        ri      = result.routing_info

        # GradCAM on condition classifier
        pred_idx = list(CFG.dataset.conditions).index(ri.pred_condition)
        heatmap  = cam(tensor, class_idx=pred_idx)

        save_path = output_dir / f"{result.frame_id}_panel.png"
        comparison_panel(
            image_pil    = pil_img,
            heatmap      = heatmap,
            detections   = result.detections,
            routing_info = ri,
            label        = f"{result.frame_id}  [{ri.model_used}]",
            save_path    = save_path,
        )
        print(f"  [{i+1}/{min(len(image_paths), n_max)}] saved → {save_path.name}")

    print(f"[visualise] done → {output_dir}")

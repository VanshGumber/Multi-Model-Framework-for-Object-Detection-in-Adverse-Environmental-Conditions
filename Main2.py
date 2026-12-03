"""
app.py

Streamlit demo for the adaptive-router weather detection pipeline.
(Main2: 4-column variant that also runs plain YOLOv8n on the input for comparison.)

Upload a driving-scene image -> condition classifier -> severity classifier
-> specialised YOLOv8 detector, with GradCAM explainability and a live
status panel showing which of the 9 detectors (4 conditions x 2 severities
+ fallback) are actually trained.

Run from the repo root (same level as src/):
  streamlit run app.py
"""

from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="Adaptive Weather Detection Router",
    page_icon="🌫️",
    layout="wide",
)

import pandas as pd
import torch
from PIL import Image

from src.settings import CFG
from src.pipeline.router import Router, Detection
from src.xai.gradcam import GradCAM
from src.xai.visualise import overlay_heatmap, draw_detections

CONDITIONS = list(CFG.dataset.conditions)
SEVERITIES = list(CFG.dataset.severities)


# ── Cached loaders (survive across uploads within a session) ──────────────────

@st.cache_resource
def get_router():
    return Router()


@st.cache_resource
def get_baseline_model():
    """Plain pretrained YOLOv8n (the labelling baseline) for side-by-side comparison."""
    from ultralytics import YOLO
    return YOLO(CFG.labelling.baseline_model)


def run_baseline(img_path) -> list:
    """Run plain YOLOv8n; keep only the project's road-user classes (COCO ids)."""
    model = get_baseline_model()
    r = model.predict(str(img_path), conf=CFG.detector.conf_threshold, imgsz=640,
                      device=CFG.profile.det_device, verbose=False)[0]
    keep = set(CFG.dataset.yolo_thing_ids)
    out = []
    if r.boxes is not None:
        for j in range(len(r.boxes)):
            cls = int(r.boxes.cls[j].item())
            if cls not in keep:
                continue
            out.append(Detection(
                class_id   = cls,
                class_name = model.names[cls],
                confidence = float(r.boxes.conf[j].item()),
                bbox_xyxy  = [float(v) for v in r.boxes.xyxy[j].tolist()],
            ))
    return out


@st.cache_resource
def get_condition_model():
    """Separate raw model instance (with grad enabled) for GradCAM."""
    ckpt_path = CFG.paths.condition_clf / "best.pt"
    if not ckpt_path.exists():
        return None
    from src.classifiers.condition_cnn import build_model
    device = torch.device(CFG.device)
    model = build_model().to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


@st.cache_resource
def get_severity_model(condition: str):
    ckpt_path = CFG.paths.severity_clf / condition / "best.pt"
    if not ckpt_path.exists():
        return None
    from src.classifiers.severity_cnn import build_model
    device = torch.device(CFG.device)
    model = build_model().to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def get_val_transform():
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize((CFG.condition.img_size, CFG.condition.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


# ── Model status (what's actually trained on disk right now) ──────────────────

def check_model_status() -> dict:
    status = {
        "condition_clf": (CFG.paths.condition_clf / "best.pt").exists(),
        "severity_clf": {
            c: (CFG.paths.severity_clf / c / "best.pt").exists() for c in CONDITIONS
        },
        "detectors": {
            c: {s: (CFG.paths.detectors / c / s / "best.pt").exists() for s in SEVERITIES}
            for c in CONDITIONS
        },
        "fallback": (CFG.paths.fallback_det / "best.pt").exists(),
    }
    return status


# ── Sidebar: pipeline status panel ─────────────────────────────────────────────

with st.sidebar:
    st.title("📊 Pipeline status")
    status = check_model_status()

    st.markdown(
        f"**Condition classifier** — "
        f"{'✅ ready' if status['condition_clf'] else '❌ not trained'}"
    )

    st.markdown("**Severity classifiers**")
    for c in CONDITIONS:
        ok = status["severity_clf"][c]
        st.markdown(f"&nbsp;&nbsp;{'✅' if ok else '❌'} {c}")

    st.markdown("**Detectors**")
    det_rows = []
    for c in CONDITIONS:
        for s in SEVERITIES:
            det_rows.append({
                "condition": c,
                "severity": s,
                "ready": "✅" if status["detectors"][c][s] else "❌",
            })
    det_rows.append({
        "condition": "fallback", "severity": "—",
        "ready": "✅" if status["fallback"] else "❌",
    })
    st.dataframe(pd.DataFrame(det_rows), hide_index=True)

    n_total = len(CONDITIONS) * len(SEVERITIES) + 1      # severity experts + fallback
    n_trained = sum(
        status["detectors"][c][s] for c in CONDITIONS for s in SEVERITIES
    ) + int(status["fallback"])
    st.progress(n_trained / n_total, text=f"{n_trained}/{n_total} detectors trained")

    st.divider()
    st.caption(f"Device: `{CFG.device}`  •  Profile: `{CFG.profile.name}`")
    st.caption(
        f"Condition gate: {CFG.router.condition_conf_threshold:.0%}  •  "
        f"Severity gate: {CFG.router.severity_conf_threshold:.0%}"
    )


# ── Main ────────────────────────────────────────────────────────────────────

st.title("🌫️ Adaptive Weather-Condition Object Detector")
st.caption(
    "Upload a driving-scene image. It's routed through a condition classifier "
    "-> severity classifier -> a specialised YOLOv8 detector chosen for that "
    "exact condition/severity combination."
)

uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

if uploaded is None:
    st.info("👆 Upload an image to run the pipeline.")
    st.stop()

image = Image.open(uploaded).convert("RGB")

tmp_dir = Path("data/tmp_uploads")
tmp_dir.mkdir(parents=True, exist_ok=True)
tmp_path = tmp_dir / uploaded.name
image.save(tmp_path)

router = get_router()

with st.spinner("Running condition -> severity -> detector pipeline..."):
    try:
        result = router.route(tmp_path)
        route_error = None
    except FileNotFoundError as e:
        result = None
        route_error = str(e)

if route_error is not None:
    st.error(
        "⚠️ Couldn't complete routing — a required checkpoint isn't trained yet:\n\n"
        f"`{route_error}`"
    )
    st.info("Check the sidebar status panel to see which models are ready so far.")
    st.stop()

ri = result.routing_info
dets = result.detections

# ── Four-panel visual comparison ───────────────────────────────────────────────

base_dets = run_baseline(tmp_path)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.subheader("Input")
    st.image(image, width="stretch")

with col2:
    st.subheader("GradCAM")
    cond_model = get_condition_model()
    if cond_model is not None:
        transform = get_val_transform()
        tensor = transform(image).unsqueeze(0).to(torch.device(CFG.device))
        cam = GradCAM(cond_model)
        pred_idx = CONDITIONS.index(ri.pred_condition)
        heatmap = cam(tensor, class_idx=pred_idx)
        cam.remove_hooks()
        st.image(overlay_heatmap(image, heatmap), width="stretch")
        st.caption(f"Heatmap explains the **{ri.pred_condition}** prediction.")
    else:
        st.warning("Condition classifier not trained — GradCAM unavailable.")

with col3:
    st.subheader("Router detections")
    st.image(draw_detections(image, dets, ri), width="stretch")
    st.caption(f"{len(dets)} objects via **{ri.model_used}**.")

with col4:
    st.subheader("YOLOv8n detections")
    st.image(draw_detections(image, base_dets, None), width="stretch")
    st.caption(f"{len(base_dets)} objects via plain **YOLOv8n**.")


st.divider()

# ── Routing decision panel (middle-step outputs) ───────────────────────────────

st.subheader("🧭 Routing decision")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Predicted condition", ri.pred_condition.capitalize(),
          f"{ri.cond_confidence:.1%} confidence")

if ri.used_fallback:
    m2.metric("Path taken", "Fallback detector",
              "condition confidence below gate")
else:
    m2.metric("Predicted severity", ri.pred_severity.capitalize(),
              f"{ri.sev_confidence:.1%} confidence" if ri.sev_confidence else "")

m3.metric("Model dispatched", ri.model_used)
m4.metric("Objects detected", len(dets))

# ── Full softmax distributions (bonus: peek inside the classifiers) ───────────

with st.expander("🔬 Classifier confidence breakdown (all classes, not just top-1)"):
    cc1, cc2 = st.columns(2)

    cond_model = get_condition_model()
    if cond_model is not None:
        transform = get_val_transform()
        tensor = transform(image).unsqueeze(0).to(torch.device(CFG.device))
        with torch.no_grad():
            probs = torch.softmax(cond_model(tensor), dim=1)[0].cpu().numpy()
        df_cond = pd.DataFrame({"condition": CONDITIONS, "probability": probs})
        with cc1:
            st.caption("Condition classifier")
            st.bar_chart(df_cond.set_index("condition"))
    else:
        with cc1:
            st.caption("Condition classifier not trained yet.")

    if not ri.used_fallback:
        sev_model = get_severity_model(ri.pred_condition)
        if sev_model is not None:
            with torch.no_grad():
                probs = torch.softmax(sev_model(tensor), dim=1)[0].cpu().numpy()
            df_sev = pd.DataFrame({"severity": SEVERITIES, "probability": probs})
            with cc2:
                st.caption(f"Severity classifier ({ri.pred_condition})")
                st.bar_chart(df_sev.set_index("severity"))
        else:
            with cc2:
                st.caption("Severity classifier not trained yet.")
    else:
        with cc2:
            st.caption("Skipped — fallback path doesn't run severity classification.")

# ── Detections table ────────────────────────────────────────────────────────────

st.subheader("📦 Detections")
if dets:
    df = pd.DataFrame([{
        "class": d.class_name,
        "confidence": round(d.confidence, 3),
        "x1": d.bbox_xyxy[0], "y1": d.bbox_xyxy[1],
        "x2": d.bbox_xyxy[2], "y2": d.bbox_xyxy[3],
    } for d in dets])
    st.dataframe(df, hide_index=True)
else:
    st.info("No objects detected above the confidence threshold "
            f"({CFG.detector.conf_threshold:.0%}).")
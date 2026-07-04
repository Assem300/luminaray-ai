import streamlit as st
import numpy as np
from PIL import Image
import onnxruntime as ort
import os

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

LABELS = [
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
]

THRESHOLDS = {
    "No Finding": 0.70,
    "Enlarged Cardiomediastinum": 0.50,
    "Cardiomegaly": 0.70,
    "Lung Opacity": 0.35,
    "Lung Lesion": 0.60,
    "Edema": 0.55,
    "Consolidation": 0.60,
    "Pneumonia": 0.45,
    "Atelectasis": 0.55,
    "Pneumothorax": 0.75,
    "Pleural Effusion": 0.45,
    "Pleural Other": 0.45,
    "Fracture": 0.45,
    "Support Devices": 0.40,
}

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@st.cache_resource
def load_onnx():
    return ort.InferenceSession(
        os.path.join(MODEL_DIR, "cxr_chexpert14_densenet121.onnx"),
        providers=["CPUExecutionProvider"],
    )


def _patch_inplace_relus(model):
    import types, torch, torch.nn.functional as F_nn

    for m in model.modules():
        if isinstance(m, torch.nn.ReLU):
            m.inplace = False

    def _forward(self, x):
        features = self.features(x)
        out = F_nn.relu(features, inplace=False)
        out = F_nn.adaptive_avg_pool2d(out, (1, 1))
        out = torch.flatten(out, 1)
        return self.classifier(out)

    model.forward = types.MethodType(_forward, model)
    return model


@st.cache_resource
def load_torch_model():
    import torch
    import torch.nn as nn
    from torchvision import models

    ckpt = torch.load(os.path.join(MODEL_DIR, "best.pt"), map_location="cpu", weights_only=False)
    model = models.densenet121(weights=None)
    model.classifier = nn.Linear(model.classifier.in_features, 14)
    model.load_state_dict(ckpt["model_state"])
    model = _patch_inplace_relus(model)
    model.eval()
    return model


def preprocess(image: Image.Image) -> np.ndarray:
    img = image.convert("RGB").resize((224, 224), Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return arr.transpose(2, 0, 1)[np.newaxis]


def predict(session, img_array: np.ndarray):
    logits = session.run(None, {"input": img_array})[0][0]
    probs = 1 / (1 + np.exp(-logits))
    results = []
    for label, prob in zip(LABELS, probs):
        th = THRESHOLDS[label]
        results.append({"label": label, "prob": float(prob), "threshold": th, "positive": prob >= th})
    return sorted(results, key=lambda x: x["prob"], reverse=True)


def make_heatmap_overlay(cam_hw: np.ndarray, original: Image.Image, alpha: float) -> Image.Image:
    """Inferno colormap overlay — quick visual reference."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cv2
    from scipy.ndimage import gaussian_filter

    w, h = original.size
    cam_up = cv2.resize(cam_hw, (w, h), interpolation=cv2.INTER_CUBIC)
    cam_up = np.clip(cam_up, 0, None)
    cam_up = gaussian_filter(cam_up, sigma=max(w, h) * 0.015)
    if cam_up.max() > 0:
        cam_up /= cam_up.max()

    base = np.array(original.convert("L").convert("RGB"), dtype=np.float32)
    cmap = plt.get_cmap("inferno")
    heat = (cmap(cam_up)[:, :, :3] * 255).astype(np.float32)
    blended = ((1 - alpha) * base + alpha * heat).clip(0, 255).astype(np.uint8)
    return Image.fromarray(blended)


# ── UI ───────────────────────────────────────────────────────────────────────

st.set_page_config(page_title="Chest X-Ray Analyzer", page_icon="🫁", layout="wide")
st.title("🫁 Chest X-Ray Analyzer")
st.caption("DenseNet121 · CheXpert · 14 conditions · Guided Grad-CAM++ · Precise lesion contours")

st.warning(
    "**For research and educational use only.** "
    "Not a substitute for professional medical diagnosis. "
    "Always consult a qualified radiologist or physician.",
    icon="⚠️",
)

uploaded = st.file_uploader("Upload a chest X-ray (JPEG / PNG)", type=["jpg", "jpeg", "png"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    arr   = preprocess(image)

    with st.spinner("Running inference..."):
        session = load_onnx()
        results = predict(session, arr)

    positives  = [r for r in results if r["positive"] and r["label"] != "Support Devices"]
    no_finding = next((r for r in results if r["label"] == "No Finding"), None)

    if no_finding and no_finding["positive"]:
        st.success("No significant findings detected.")
    elif positives:
        st.error(f"{len(positives)} finding(s) detected: " + ", ".join(r["label"] for r in positives))
    else:
        st.info("No conditions exceeded detection thresholds.")

    # ── Load PyTorch model ───────────────────────────────────────────────────
    try:
        torch_model = load_torch_model()
        torch_error = None
    except Exception as e:
        torch_model = None
        torch_error = str(e)

    if torch_model is None:
        st.warning(f"PyTorch model unavailable: {torch_error}")
    else:
        st.divider()
        st.subheader("Disease Localization")

        # ── Condition selector ───────────────────────────────────────────────
        label_list  = [r["label"] for r in results]
        default_idx = 0
        if positives and positives[0]["label"] in label_list:
            default_idx = label_list.index(positives[0]["label"])

        selected_label = st.selectbox("Condition to analyze:", label_list, index=default_idx)
        class_idx = LABELS.index(selected_label)
        sel_prob  = next(r["prob"] for r in results if r["label"] == selected_label)

        # ── Mode tabs ────────────────────────────────────────────────────────
        tab_precise, tab_heatmap = st.tabs(["Precise Localization (Guided Grad-CAM++)", "Heatmap overlay"])

        # ════════════════════════════════════════════════════════════════════
        # TAB 1 — Precise localization with contours
        # ════════════════════════════════════════════════════════════════════
        with tab_precise:
            st.caption(
                "Guided Grad-CAM++ identifies lesion boundaries pixel-by-pixel. "
                "Orange fill = detected region · Green outline = exact contour edge."
            )

            c1, c2, c3 = st.columns(3)
            with c1:
                thresh_mode = st.selectbox(
                    "Threshold method",
                    ["percentile", "otsu", "manual", "adaptive"],
                    help=(
                        "percentile: keep top-N% of activation (most precise)\n"
                        "otsu: automatic global threshold\n"
                        "manual: set exact threshold yourself\n"
                        "adaptive: local block-level threshold"
                    ),
                )
            with c2:
                pct_val = st.slider(
                    "Percentile cutoff",
                    50.0, 95.0, 70.0, 1.0,
                    disabled=(thresh_mode != "percentile"),
                    help="70 = keep top 30% of activation. Higher = tighter boundaries.",
                )
                manual_th = st.slider(
                    "Manual threshold",
                    0.10, 0.90, 0.45, 0.05,
                    disabled=(thresh_mode != "manual"),
                    help="Higher = tighter, lower = looser.",
                )
            with c3:
                fill_alpha = st.slider(
                    "Fill opacity", 0.10, 0.80, 0.35, 0.05,
                )
                use_edge_snap = st.toggle("Edge snap", value=True,
                    help="Snap contour vertices to nearest real tissue edge in the X-ray.")

            adv = st.expander("Advanced controls")
            with adv:
                col_a, col_b, col_c = st.columns(3)
                min_area      = col_a.number_input("Min region area (px²)", 10, 5000, 100, 10,
                                                    help="Raise to 300–500 to remove noise blobs.")
                morph_k       = col_b.number_input("Morphology kernel", 3, 15, 5, 2,
                                                    help="Larger = smoother filled contours.")
                ig_steps      = col_c.number_input("IG steps (quality)", 10, 100, 30, 5,
                                                    help="More steps = more precise, slower. 30=fast, 50=best.")
                cam_wt        = col_a.slider("CAM semantic weight", 0.0, 1.0, 0.35, 0.05,
                                              help="0=pure pixel IG, 1=pure CAM. 0.35 balances both.")
                use_grabcut   = col_b.toggle("GrabCut refinement", value=True,
                                              help="Refine contours to actual tissue boundaries using GrabCut.")
                grabcut_iters = col_c.number_input("GrabCut iterations", 1, 15, 5, 1,
                                                    disabled=not use_grabcut)

            with st.spinner("Running Integrated Gradients + GrabCut…"):
                import sys
                sys.path.insert(0, MODEL_DIR)
                import localization as loc

                out = loc.localize(
                    model            = torch_model,
                    target_layer     = torch_model.features.denseblock4,
                    img_array        = arr,
                    original_image   = image,
                    class_idx        = class_idx,
                    label            = selected_label,
                    probability      = sel_prob,
                    threshold_mode   = thresh_mode,
                    percentile       = float(pct_val),
                    manual_threshold = manual_th,
                    min_area         = int(min_area),
                    morph_kernel     = int(morph_k),
                    fill_alpha       = fill_alpha,
                    ig_steps         = int(ig_steps),
                    cam_weight       = float(cam_wt),
                    use_grabcut      = bool(use_grabcut),
                    grabcut_iters    = int(grabcut_iters),
                )

            # Results
            col_orig, col_ov = st.columns(2)
            with col_orig:
                st.image(image, caption="Original X-Ray", use_container_width=True)
            with col_ov:
                st.image(
                    out["overlay"],
                    caption=f"Precise localization — {selected_label} ({sel_prob*100:.1f}%)",
                    use_container_width=True,
                )

            # Stats strip
            n = out["n_regions"]
            import cv2
            total_px = sum(cv2.contourArea(c) for c in out["contours"])
            total_img_px = image.width * image.height
            coverage = total_px / total_img_px * 100 if total_img_px else 0

            m1, m2, m3 = st.columns(3)
            m1.metric("Detected regions", n)
            m2.metric("Total lesion area", f"{int(total_px)} px²")
            m3.metric("Image coverage", f"{coverage:.2f}%")

            # Intermediate maps expander
            with st.expander("Show intermediate maps"):
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                titles = ["Integrated Gradients\n(224×224, pixel-precise)",
                          "Multi-Scale Grad-CAM++\n(semantic region)",
                          "Combined map\n(IG × CAM)"]
                maps   = [out["ig_map"], out["cam_map"], out["fused_map"]]

                fig, axes = plt.subplots(1, 3, figsize=(12, 4))
                fig.patch.set_facecolor("#0e1117")
                for ax, title, m in zip(axes, titles, maps):
                    if m is not None:
                        ax.imshow(m, cmap="inferno")
                    ax.set_title(title, color="white", fontsize=8)
                    ax.axis("off")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        # ════════════════════════════════════════════════════════════════════
        # TAB 2 — Smooth heatmap overlay
        # ════════════════════════════════════════════════════════════════════
        with tab_heatmap:
            heat_alpha = st.slider("Heatmap intensity", 0.1, 0.9, 0.45, 0.05)

            with st.spinner("Generating heatmap…"):
                import localization as loc
                cam_map, _, _ = loc.compute_guided_gradcam(
                    torch_model, torch_model.features.denseblock4, arr, class_idx
                )
                blended = make_heatmap_overlay(cam_map, image, heat_alpha)

            col1, col2 = st.columns(2)
            with col1:
                st.image(image, caption="Original X-Ray", use_container_width=True)
            with col2:
                st.image(
                    blended,
                    caption=f"Grad-CAM++ heatmap — {selected_label} ({sel_prob*100:.1f}%)",
                    use_container_width=True,
                )
            st.caption("Red/yellow = high model attention · Dark = low attention")

    # ── All probabilities ────────────────────────────────────────────────────
    st.divider()
    st.subheader("All Probabilities")
    for r in results:
        label = r["label"]
        prob  = r["prob"]
        th    = r["threshold"]
        if r["positive"] and label != "Support Devices":
            icon = "🔴"
        elif label == "No Finding" and r["positive"]:
            icon = "🟢"
        else:
            icon = "⚪"
        st.progress(float(prob), text=f"{icon} {label}  —  {prob*100:.1f}%  (threshold {th*100:.0f}%)")

    st.caption("🔴 Detected · ⚪ Below threshold · 🟢 No Finding")

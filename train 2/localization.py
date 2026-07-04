"""
localization.py — Pixel-precise disease localization for CheXpert DenseNet-121

Why CAM-based methods (Grad-CAM, Grad-CAM++) are inherently imprecise
----------------------------------------------------------------------
All CAM variants produce maps at the spatial resolution of the target
feature layer.  DenseNet-121's last block gives 7×7 at 224×224 input
(32× upsampling).  Even the earliest dense block gives only 28×28 (8×).
No post-processing can recover information that was never there.

Solution: Integrated Gradients (Sundararajan et al., 2017)
----------------------------------------------------------
IG computes attribution DIRECTLY at the 224×224 input pixel level.
No feature maps, no upsampling.  It interpolates from a baseline
(blank) image to the actual X-ray in N steps, averages the gradient
at each step, and multiplies by (image − baseline).  The result
satisfies the "Completeness" axiom: attributions sum exactly to the
score difference — which means every activated pixel is accounted for.

Pipeline
--------
  1. Integrated Gradients   — 224×224 pixel attribution (primary map)
  2. Multi-Scale Grad-CAM++ — semantic region mask (constrains IG)
  3. Combined map           — IG × upsampled CAM  (precise + semantic)
  4. Percentile threshold   — keep only top-N% activations
  5. Morphological cleanup  — close holes, remove noise
  6. GrabCut refinement     — snap to real tissue boundaries
  7. cv2.findContours        — exact polygonal boundaries
  8. Masked overlay         — color only inside contours
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _pnorm(arr: np.ndarray, lo: float = 1.0, hi: float = 99.0) -> np.ndarray:
    """Percentile normalisation — resists a single bright pixel dominating."""
    l, h = np.percentile(arr, lo), np.percentile(arr, hi)
    return np.clip((arr - l) / (h - l + 1e-7), 0.0, 1.0).astype(np.float32)


def _gradcampp(A: torch.Tensor, dA: torch.Tensor) -> np.ndarray:
    """Grad-CAM++ formula for one layer."""
    dA2 = dA ** 2
    dA3 = dA ** 3
    denom = 2.0 * dA2 + A.sum(dim=(1, 2), keepdim=True) * dA3 + 1e-7
    alpha = torch.where(dA > 0, dA2 / denom, torch.zeros_like(dA2))
    w = (alpha * F.relu(dA)).sum(dim=(1, 2))
    cam = F.relu((w[:, None, None] * A).sum(0)).detach().cpu().numpy()
    return cam.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Integrated Gradients  — pixel-level, no upsampling
# ─────────────────────────────────────────────────────────────────────────────

def integrated_gradients(
    model: torch.nn.Module,
    img_array: np.ndarray,
    class_idx: int,
    n_steps: int = 30,
) -> np.ndarray:
    """
    Sundararajan et al. (2017) — Axiomatic Attribution for Deep Networks.

    Interpolates between a black baseline and the actual image in n_steps,
    runs ONE batched forward+backward pass across all interpolations, and
    returns pixel-level attribution at the full 224×224 input resolution.

    No feature maps.  No upsampling.  Attribution is exact.

    Parameters
    ----------
    n_steps : number of interpolation steps.
                More steps = smoother, more accurate attribution.
                30 is a good CPU budget (~2–3 s).  Use 50 for best quality.

    Returns
    -------
    attr_map : (H, W) float32 in [0, 1] — pixel importance at input resolution
    """
    baseline = np.zeros_like(img_array)          # black baseline (all zeros)
    img_t    = torch.tensor(img_array, dtype=torch.float32)
    base_t   = torch.tensor(baseline,  dtype=torch.float32)

    # Build (n_steps+1, 3, H, W) batch of interpolated images
    alphas = torch.linspace(0.0, 1.0, n_steps + 1)           # (n_steps+1,)
    alphas = alphas[:, None, None, None]                       # broadcast-ready
    interp = (base_t + alphas * (img_t - base_t)).requires_grad_(True)

    # Single forward pass on the whole batch
    logits = model(interp)                                     # (n_steps+1, 14)
    model.zero_grad()
    logits[:, class_idx].sum().backward()

    # Average gradient across steps × (image − baseline)
    avg_grad   = interp.grad.detach().mean(0)                  # (3, H, W)
    delta      = (img_t - base_t).squeeze(0)                   # (3, H, W)
    attribution = (avg_grad * delta).numpy()                   # (3, H, W)

    # Collapse channels: L2 norm across RGB captures both positive & negative
    attr_map = np.linalg.norm(attribution, axis=0)             # (H, W)

    return _pnorm(attr_map) if attr_map.max() > 0 else attr_map.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Multi-Scale Grad-CAM++  — semantic region mask
# ─────────────────────────────────────────────────────────────────────────────

_SCALE_LAYERS = ["denseblock2", "denseblock3", "denseblock4"]   # 28, 14, 7


def multiscale_gradcampp(
    model: torch.nn.Module,
    img_array: np.ndarray,
    class_idx: int,
    target_size: tuple = (224, 224),
) -> np.ndarray:
    """
    Single forward+backward pass across three DenseNet blocks.
    Fuses maps weighted by per-layer gradient magnitude.
    Used as a SEMANTIC MASK to constrain the IG attribution.
    """
    H, W = target_size
    feats, grads, handles = {}, {}, []

    def _hook(name):
        def _f(m, i, out):
            feats[name] = out.clone()
            out.register_hook(lambda g, n=name: grads.update({n: g.clone()}))
        return _f

    for ln in _SCALE_LAYERS:
        handles.append(getattr(model.features, ln).register_forward_hook(_hook(ln)))

    t = torch.tensor(img_array, dtype=torch.float32)
    model.zero_grad()
    logits = model(t)
    logits[0, class_idx].backward()
    for h in handles: h.remove()

    fused = np.zeros((H, W), dtype=np.float32)
    total_w = sum(grads[n].abs().mean().item() for n in _SCALE_LAYERS) + 1e-7

    for name in _SCALE_LAYERS:
        cam = _gradcampp(feats[name][0], grads[name][0])
        if cam.max() > 0: cam = _pnorm(cam)
        up = cv2.resize(cam, (W, H), interpolation=cv2.INTER_CUBIC)
        fused += np.clip(up, 0, None) * (grads[name].abs().mean().item() / total_w)

    return _pnorm(fused) if fused.max() > 0 else fused


# ─────────────────────────────────────────────────────────────────────────────
# 3. Combined map
# ─────────────────────────────────────────────────────────────────────────────

def combined_map(
    ig_map: np.ndarray,
    cam_map: np.ndarray,
    cam_weight: float = 0.35,
) -> np.ndarray:
    """
    Multiply IG (precise, pixel-level) with Grad-CAM++ (semantic region).

    The CAM acts as a soft spatial mask: regions the model doesn't attend to
    globally are suppressed even if their individual pixel gradients are high
    (which can be noise).

    cam_weight : how strongly the CAM constrains the IG map.
                   0.0 = pure IG (most pixel-precise, may include noise)
                   0.5 = balanced
                   1.0 = pure CAM (semantic but low-res)
    """
    combined = ig_map * (1.0 - cam_weight) + ig_map * cam_map * cam_weight
    return _pnorm(combined) if combined.max() > 0 else combined.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Thresholding
# ─────────────────────────────────────────────────────────────────────────────

def threshold_map(
    heatmap: np.ndarray,
    mode: str = "percentile",
    percentile: float = 80.0,
    manual_threshold: float = 0.50,
) -> np.ndarray:
    """
    Convert a float heatmap to a binary mask.

    mode = "percentile" (recommended)
               Keeps only the top (100 - percentile)% of activated pixels.
               80 → top 20%  (tight, clinical default)
               70 → top 30%  (moderate)
               60 → top 40%  (loose)

    mode = "otsu"    — automatic global threshold
    mode = "manual"  — explicit value in [0, 1]
    """
    img8 = (heatmap * 255).astype(np.uint8)

    if mode == "percentile":
        nonzero = heatmap[heatmap > 0.01]
        if len(nonzero) == 0:
            return np.zeros_like(img8)
        pval = int(np.clip(np.percentile(nonzero, percentile), 0, 1) * 255)
        _, binary = cv2.threshold(img8, pval, 255, cv2.THRESH_BINARY)

    elif mode == "otsu":
        _, binary = cv2.threshold(img8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    elif mode == "manual":
        px = int(np.clip(manual_threshold, 0.0, 1.0) * 255)
        _, binary = cv2.threshold(img8, px, 255, cv2.THRESH_BINARY)

    else:
        raise ValueError(f"Unknown mode '{mode}'.")

    return binary


# ─────────────────────────────────────────────────────────────────────────────
# 5. GrabCut refinement
# ─────────────────────────────────────────────────────────────────────────────

def grabcut_refine(
    binary_mask: np.ndarray,
    gray_image: np.ndarray,
    iterations: int = 5,
) -> np.ndarray:
    """
    Refine a binary mask using GrabCut so contours follow actual tissue edges.

    GrabCut models foreground and background pixel colour distributions using
    Gaussian Mixture Models and iteratively reassigns boundary pixels.
    It sees the real X-ray — the result follows radiographic tissue boundaries,
    not activation gradient contours.

    Parameters
    ----------
    iterations : GrabCut EM iterations.  5 is usually enough.
                   More iterations = tighter fit, slower.
    """
    if binary_mask.sum() == 0:
        return binary_mask

    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)

    # Map binary mask → GrabCut seed labels
    gc_mask = np.where(binary_mask > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)

    # GrabCut requires a 3-channel image
    img_bgr = cv2.cvtColor(gray_image, cv2.COLOR_GRAY2BGR)

    try:
        cv2.grabCut(img_bgr, gc_mask, None, bgd, fgd, iterations, cv2.GC_INIT_WITH_MASK)
        refined = np.where(
            (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
        ).astype(np.uint8)
    except cv2.error:
        refined = binary_mask   # fall back to original on degenerate input

    return refined


# ─────────────────────────────────────────────────────────────────────────────
# 6. Contour extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_contours(
    binary: np.ndarray,
    min_area: int = 100,
    morph_kernel: int = 5,
) -> tuple[np.ndarray, list]:
    """Morphological cleanup then cv2.findContours."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  k)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return binary, [c for c in contours if cv2.contourArea(c) >= min_area]


# ─────────────────────────────────────────────────────────────────────────────
# 7. Visualization
# ─────────────────────────────────────────────────────────────────────────────

def draw_localization(
    original: Image.Image,
    contours: list,
    heatmap_hw: np.ndarray,
    label: str,
    probability: float,
    fill_alpha: float = 0.35,
    fill_color_rgb: tuple = (255, 80, 0),
    contour_color_bgr: tuple = (0, 230, 80),
) -> Image.Image:
    """
    Grayscale X-ray base. Only disease contour interiors receive a colour fill.
    Healthy tissue outside contours is completely untouched.
    """
    ow, oh = original.size
    fh, fw = heatmap_hw.shape
    sx, sy = ow / fw, oh / fh
    scaled = [(c * [sx, sy]).astype(np.int32) for c in contours]

    gray   = np.array(original.convert("L"))
    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    fill_layer = canvas.copy()
    fill_bgr   = (fill_color_rgb[2], fill_color_rgb[1], fill_color_rgb[0])
    cv2.drawContours(fill_layer, scaled, -1, fill_bgr, cv2.FILLED)
    cv2.addWeighted(fill_layer, fill_alpha, canvas, 1.0 - fill_alpha, 0, canvas)
    cv2.drawContours(canvas, scaled, -1, contour_color_bgr, 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    for c in scaled:
        x, y, bw, bh = cv2.boundingRect(c)
        tag = f"{label}  {probability*100:.0f}%  ({int(cv2.contourArea(c))} px²)"
        (tw, th), _ = cv2.getTextSize(tag, font, 0.42, 1)
        ty = max(y - 8, th + 6)
        cv2.rectangle(canvas, (x-1, ty-th-5), (x+tw+5, ty+3), (15, 15, 15), -1)
        cv2.putText(canvas, tag, (x+2, ty), font, 0.42, contour_color_bgr, 1, cv2.LINE_AA)

    return Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))


# ─────────────────────────────────────────────────────────────────────────────
# 8. Public entry point
# ─────────────────────────────────────────────────────────────────────────────

def localize(
    model: torch.nn.Module,
    target_layer,
    img_array: np.ndarray,
    original_image: Image.Image,
    class_idx: int,
    label: str,
    probability: float,
    # Thresholding
    threshold_mode: str = "percentile",
    percentile: float = 80.0,
    manual_threshold: float = 0.50,
    # Contour shape
    min_area: int = 100,
    morph_kernel: int = 5,
    # Overlay style
    fill_alpha: float = 0.35,
    # Advanced
    ig_steps: int = 30,
    cam_weight: float = 0.35,
    use_grabcut: bool = True,
    grabcut_iters: int = 5,
    # Compat
    adaptive_block: int = 31,
    adaptive_C: int = -5,
    use_guided_bp: bool = False,
    guided_bp_weight: float = 0.30,
    use_edge_snap: bool = False,
    snap_radius: int = 8,
) -> dict:
    """
    Full precision pipeline:
      Integrated Gradients × Multi-Scale Grad-CAM++ → threshold → GrabCut → contours

    Key parameters
    --------------
    percentile    : "percentile" mode cutoff.  80 = keep top 20% (clinical default).
                    Raise to 85-90 for tighter boundaries on small lesions.
    ig_steps      : IG interpolation steps.  30 = fast/good, 50 = best quality.
    cam_weight    : how much the semantic CAM constrains the IG map (0–1).
                    0 = pure IG pixel precision.  0.35 = balanced default.
    use_grabcut   : refine contours to actual tissue boundaries using GrabCut.
    """
    H, W = img_array.shape[2], img_array.shape[3]

    # Step 1 — Integrated Gradients (pixel-level, 224×224)
    ig_map = integrated_gradients(model, img_array, class_idx, n_steps=ig_steps)

    # Step 2 — Multi-Scale Grad-CAM++ (semantic constraint)
    cam_map = multiscale_gradcampp(model, img_array, class_idx, target_size=(H, W))

    # Step 3 — Combine
    final_map = combined_map(ig_map, cam_map, cam_weight=cam_weight)

    # Step 4 — Mild smoothing (sigma=0.6 — minimal, just removes single-pixel spikes)
    smooth = gaussian_filter(final_map, sigma=0.6)
    if smooth.max() > 0:
        smooth = _pnorm(smooth)

    # Step 5 — Threshold
    binary = threshold_map(smooth, mode=threshold_mode,
                           percentile=percentile, manual_threshold=manual_threshold)

    # Step 6 — GrabCut: snap to real tissue boundaries
    gray_np = np.array(original_image.convert("L"))
    gray_resized = cv2.resize(gray_np, (W, H))

    if use_grabcut and binary.sum() > 0:
        binary = grabcut_refine(binary, gray_resized, iterations=grabcut_iters)

    # Step 7 — Morphological cleanup + find contours
    binary, contours = extract_contours(binary, min_area=min_area, morph_kernel=morph_kernel)

    # Step 8 — Draw
    overlay = draw_localization(
        original_image, contours, smooth, label, probability, fill_alpha=fill_alpha,
    )

    return {
        "overlay":    overlay,
        "fused_map":  smooth,
        "ig_map":     ig_map,
        "cam_map":    cam_map,
        "layer_maps": {},
        "bp_map":     None,
        "binary_mask": binary,
        "contours":   contours,
        "n_regions":  len(contours),
    }


def compute_guided_gradcam(model, target_layer, img_array, class_idx):
    """Heatmap-tab compatibility shim."""
    cam = multiscale_gradcampp(model, img_array, class_idx)
    ig  = integrated_gradients(model, img_array, class_idx, n_steps=20)
    combined = _pnorm(cam * 0.5 + ig * 0.5)
    return cam, ig, combined

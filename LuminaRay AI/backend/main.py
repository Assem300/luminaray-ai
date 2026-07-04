"""
LuminaRay AI  —  Backend v4.0
FastAPI · DenseNet-121 · Grad-CAM · Gemini Chatbot · ReportLab PDF
Temperature Scaling · Quality Assessment · DICOM Support · SQLite Persistence
"""

import io, base64, uuid, re, sqlite3, hashlib, secrets, logging, os, sys, json, time
from datetime import datetime
from pathlib import Path
from typing import Optional

# Ensure backend/ directory is on the path so local modules resolve correctly
sys.path.insert(0, str(Path(__file__).parent))

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("luminarray")

# ── Optional .env support ─────────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / "../.env")
    log.info("Loaded .env configuration")
except ImportError:
    pass

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# ── ReportLab ────────────────────────────────────────────────────────────────
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer,
        Table, TableStyle, HRFlowable, Image as RLImage,
    )
    from reportlab.lib.enums import TA_CENTER, TA_RIGHT
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False

# ── Gemini — direct REST (no SDK, avoids cffi/cryptography on Python 3.14) ───
import httpx as _httpx

GEMINI_KEY = os.getenv("GEMINI_API_KEY", "")
HAS_GEMINI = bool(GEMINI_KEY)
if not HAS_GEMINI:
    log.warning("GEMINI_API_KEY not set — chatbot running in fallback mode.")

# Model is overridable via GEMINI_MODEL. gemini-2.5-flash is the current default
# (gemini-2.0-flash free-tier quota is easily exhausted → 429).
_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
_GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{_GEMINI_MODEL}:generateContent?key={{key}}"
)

def _call_gemini(system_prompt: str, history: list, message: str) -> str:
    """Call Gemini REST API directly — no SDK dependency."""
    contents = []
    for h in history[-10:]:
        role = "user" if h.get("role") == "user" else "model"
        text = h.get("content", "").strip()
        if text:
            contents.append({"role": role, "parts": [{"text": text}]})
    contents.append({"role": "user", "parts": [{"text": message}]})

    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {
            "temperature": 0.7,
            "maxOutputTokens": 1024,
        },
    }
    url = _GEMINI_URL.format(key=GEMINI_KEY)
    with _httpx.Client(timeout=30) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
    data = resp.json()
    return data["candidates"][0]["content"]["parts"][0]["text"].strip()


_GEMINI_STREAM_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{_GEMINI_MODEL}:streamGenerateContent?alt=sse&key={{key}}"
)

def _stream_gemini(system_prompt: str, history: list, message: str):
    """Yield incremental text chunks from Gemini's SSE streaming endpoint."""
    contents = []
    for h in history[-10:]:
        role = "user" if h.get("role") == "user" else "model"
        text = h.get("content", "").strip()
        if text:
            contents.append({"role": role, "parts": [{"text": text}]})
    contents.append({"role": "user", "parts": [{"text": message}]})

    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {"temperature": 0.7, "maxOutputTokens": 1024},
    }
    url = _GEMINI_STREAM_URL.format(key=GEMINI_KEY)
    with _httpx.Client(timeout=60) as client:
        with client.stream("POST", url, json=payload) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == "[DONE]":
                    continue
                try:
                    obj = json.loads(raw)
                    part = obj["candidates"][0]["content"]["parts"][0]["text"]
                except (KeyError, IndexError, json.JSONDecodeError):
                    continue
                if part:
                    yield part

# ── Arabic text rendering (for PDF) ──────────────────────────────────────────
try:
    import arabic_reshaper as _arabic_reshaper
    from bidi.algorithm import get_display as _bidi_display
    HAS_ARABIC = True
except ImportError:
    HAS_ARABIC = False

# Register an Arabic-capable TTF font for ReportLab.
# Falls back to Helvetica (no Arabic glyphs) if no suitable font is found.
_PDF_ARABIC_FONT = "Helvetica"
if HAS_REPORTLAB:
    from reportlab.pdfbase import pdfmetrics as _pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont as _TTFont
    _ARABIC_FONT_CANDIDATES = [
        ("AmiriReg",   Path(__file__).parent / "fonts" / "Amiri-Regular.ttf"),
        ("NotoArabic", Path(__file__).parent / "fonts" / "NotoNaskhArabic-Regular.ttf"),
        ("Tahoma",     Path("C:/Windows/Fonts/tahoma.ttf")),
        ("Arial",      Path("C:/Windows/Fonts/arial.ttf")),
    ]
    for _af_name, _af_path in _ARABIC_FONT_CANDIDATES:
        if _af_path.exists():
            try:
                _pdfmetrics.registerFont(_TTFont(_af_name, str(_af_path)))
                _PDF_ARABIC_FONT = _af_name
                print(f"[LuminaRay] Arabic PDF font registered: {_af_name}")
                break
            except Exception as _af_err:
                print(f"[LuminaRay] Font {_af_name} failed: {_af_err}")


def _pdf_arabic(text: str) -> str:
    """Reshape and bidi-reorder Arabic text for correct ReportLab glyph rendering."""
    if not HAS_ARABIC or not text:
        return text
    try:
        return _bidi_display(_arabic_reshaper.reshape(text))
    except Exception:
        return text

# ── Local modules ─────────────────────────────────────────────────────────────
from quality       import assess_xray_quality, QualityReport
from database      import init_db, save_analysis, load_analysis, list_analyses, delete_analysis, get_stats, verify_ownership
from dicom_handler import load_dicom, dicom_quality_note

# Initialise DB on startup
init_db()

# ════════════════════════════════════════════════════════════════════════════
# Config
# ════════════════════════════════════════════════════════════════════════════
MODEL_PATH  = Path(__file__).parent.parent / "models" / "best.pt"
HIGH_CONF      = 0.65   # above this → confident wording in narrative
PRED_THRESHOLD = 0.45   # fallback threshold if class not in PER_CLASS_THRESH
MAX_FINDINGS   = 3      # cap on reported active findings
# CheXpert label set — matches new model output order exactly
OVER_DIAG      = {"Pleural Other", "Lung Lesion"}  # require HIGH_CONF to report

PER_CLASS_THRESH: dict[str, float] = {
    "No Finding":               0.70,
    "Enlarged Cardiomediastinum": 0.50,
    "Cardiomegaly":             0.70,
    "Lung Opacity":             0.35,
    "Lung Lesion":              0.60,
    "Edema":                    0.55,
    "Consolidation":            0.60,
    "Pneumonia":                0.45,
    "Atelectasis":              0.55,
    "Pneumothorax":             0.75,
    "Pleural Effusion":         0.45,
    "Pleural Other":            0.45,
    "Fracture":                 0.45,
    "Support Devices":          0.40,
}
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXPORTS_DIR = Path(__file__).parent / "../exports"
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_META: dict[str, str] = {
    "name":    os.getenv("MODEL_NAME",      "LuminaRay-CheXpert-DenseNet121-v2"),
    "arch":    "DenseNet-121",
    "version": os.getenv("MODEL_VERSION",   "v2.0"),
    "dataset": os.getenv("DATASET_VERSION", "CheXpert-14"),
    "classes": "14",
}

# ════════════════════════════════════════════════════════════════════════════
# Disease dictionary  { scientific_name -> arabic_common_name }
# ════════════════════════════════════════════════════════════════════════════
# CheXpert 14-class label map — output index order must match model weights exactly
DISEASE_MAP: dict[str, str] = {
    "No Finding":                 "لا توجد نتائج مرضية",
    "Enlarged Cardiomediastinum": "توسع المنصف القلبي",
    "Cardiomegaly":               "تضخم القلب",
    "Lung Opacity":               "عتامة رئوية",
    "Lung Lesion":                "آفة رئوية",
    "Edema":                      "وذمة رئوية",
    "Consolidation":              "تكثف رئوي",
    "Pneumonia":                  "التهاب رئوي (ذات الرئة)",
    "Atelectasis":                "انخماص الرئة",
    "Pneumothorax":               "استرواح الصدر",
    "Pleural Effusion":           "الانصباب الجنبي",
    "Pleural Other":              "تغيرات جنبية أخرى",
    "Fracture":                   "كسر ضلعي",
    "Support Devices":            "أجهزة دعم طبية",
}
DISEASES = list(DISEASE_MAP.keys())   # all 14 labels including No Finding at index 0

# ════════════════════════════════════════════════════════════════════════════
# Model — architecture must match training/model.py exactly
# ════════════════════════════════════════════════════════════════════════════
def _build_model() -> nn.Module:
    """Construct DenseNet-121 with a 14-class linear head — matches new checkpoint exactly."""
    import types
    m = models.densenet121(weights=None)
    m.classifier = nn.Linear(m.classifier.in_features, 14)
    # Disable inplace ReLU so Grad-CAM backward hooks receive correct gradients
    for mod in m.modules():
        if isinstance(mod, nn.ReLU):
            mod.inplace = False
    def _forward(self, x):
        feat   = self.features(x)
        out    = F.relu(feat, inplace=False)
        out    = F.adaptive_avg_pool2d(out, (1, 1))
        return self.classifier(torch.flatten(out, 1))
    m.forward = types.MethodType(_forward, m)
    return m

# ════════════════════════════════════════════════════════════════════════════
# Grad-CAM  (hooks on features.denseblock4 — final dense block of DenseNet-121)
# ════════════════════════════════════════════════════════════════════════════
class GradCAM:
    def __init__(self, model: nn.Module):
        self.model       = model
        self.activations = None
        self.gradients   = None
        # Hook on denseblock4 — last dense block before classification head
        model.features.denseblock4.register_forward_hook(self._save_act)
        model.features.denseblock4.register_full_backward_hook(self._save_grad)

    def _save_act(self, _, __, out): self.activations = out.clone().detach()
    def _save_grad(self, _, __, g):  self.gradients   = g[0].clone().detach()

    def generate(self, tensor: torch.Tensor, cls: int) -> np.ndarray:
        self.model.zero_grad()
        self.activations = self.gradients = None
        with torch.enable_grad():
            self.model(tensor)[0, cls].backward()
        if self.gradients is None:
            return np.zeros((224, 224), dtype=np.float32)
        w   = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (w * self.activations).sum(1).squeeze().cpu().numpy()
        cam = np.maximum(cam, 0).astype(np.float32)
        cam = cv2.GaussianBlur(cv2.resize(cam, (224, 224)), (11, 11), 0)
        mn, mx = cam.min(), cam.max()
        return (cam - mn) / (mx - mn + 1e-8)

    def generate_multi(
        self,
        tensor: torch.Tensor,
        orig_np: np.ndarray,
        active: dict,
        min_prob: float = 0.40,
    ) -> list:
        """Grad-CAM for each active finding ≥ min_prob.

        Returns list of {disease, prob, heatmap, overlay} — one entry per top finding.
        Suppresses heatmaps for weak predictions to prevent misleading visualisations.
        """
        results = []
        for disease, prob in list(active.items())[:3]:
            if prob < min_prob:
                continue
            try:
                idx = DISEASES.index(disease)
                cam = self.generate(tensor, idx)
                # Suppress if the heatmap has no clear focal region (flat activation)
                cam_std = float(cam.std())
                if cam_std < 0.05:
                    continue
                _, heat_b64, over_b64 = build_images(orig_np, cam)
                results.append({
                    "disease": disease,
                    "prob":    round(prob * 100, 1),
                    "heatmap": heat_b64,
                    "overlay": over_b64,
                })
            except Exception as exc:
                print(f"[Multi Grad-CAM] Skipped {disease}: {exc}")
        return results

# ════════════════════════════════════════════════════════════════════════════
# Singleton model loader
# ════════════════════════════════════════════════════════════════════════════
_model:   Optional[nn.Module] = None
_gradcam: Optional[GradCAM]        = None

def get_model():
    global _model, _gradcam
    if _model is None:
        log.info("Loading CheXpert model on %s — %s", DEVICE, MODEL_PATH)
        _model = _build_model().to(DEVICE)
        if MODEL_PATH.exists():
            ckpt  = torch.load(str(MODEL_PATH), map_location=DEVICE, weights_only=False)
            # New checkpoint stores weights under "model_state" key
            state = ckpt.get("model_state", ckpt)
            _model.load_state_dict(state, strict=True)
            log.info("Checkpoint loaded from %s", MODEL_PATH.name)
        else:
            log.warning("Checkpoint not found at %s — inference will use random weights.", MODEL_PATH)
        _model.eval()
        _gradcam = GradCAM(_model)
        log.info("Model ready — CheXpert DenseNet-121 (14 classes)")
    return _model, _gradcam

TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ════════════════════════════════════════════════════════════════════════════
# Image helpers
# ════════════════════════════════════════════════════════════════════════════
def to_b64(bgr: np.ndarray, ext: str = ".jpg") -> str:
    _, buf = cv2.imencode(ext, bgr)
    mime   = "image/png" if ext == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf).decode()

def build_images(orig_rgb: np.ndarray, cam: np.ndarray):
    """Returns (original_b64, heatmap_b64, overlay_b64)."""
    img224  = cv2.resize(orig_rgb, (224, 224))
    hm_bgr  = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    hm_rgb  = cv2.cvtColor(hm_bgr, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img224, 0.55, hm_rgb, 0.45, 0)
    return (
        to_b64(cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)),
        to_b64(hm_bgr, ".png"),
        to_b64(cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR), ".png"),
    )

# ════════════════════════════════════════════════════════════════════════════
# Input validation — reject non-X-ray images before model inference
# ════════════════════════════════════════════════════════════════════════════
def validate_xray_image(raw: bytes, content_type: str) -> Image.Image:
    """Validate that the uploaded file is a plausible chest radiograph.

    Applies four heuristic gates (size, MIME, resolution, grayscale dominance).
    Returns a decoded PIL Image on success; raises HTTPException on failure.
    Plain radiographs are nearly monochromatic — strongly coloured images fail
    the inter-channel spread test, rejecting photographs and non-medical images.
    """
    if len(raw) > 15 * 1024 * 1024:
        raise HTTPException(400, "File exceeds the 15 MB size limit.")

    allowed_mime = {"image/jpeg", "image/png", "image/webp", "image/tiff"}
    ct = (content_type or "").lower().split(";")[0].strip()
    if ct not in allowed_mime:
        raise HTTPException(
            415,
            f"Unsupported file type '{ct}'. "
            "Please upload a chest radiograph as JPEG or PNG."
        )

    try:
        probe = Image.open(io.BytesIO(raw))
        probe.verify()
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Invalid or corrupted image file — cannot be decoded.")

    w, h = pil.size
    if w < 64 or h < 64:
        raise HTTPException(
            400,
            f"Image resolution ({w}×{h}) is too low. "
            "Minimum accepted size is 64 × 64 pixels."
        )

    if max(w, h) / max(min(w, h), 1) > 4.0:
        raise HTTPException(
            400,
            "Unusual image aspect ratio detected. "
            "Please upload a standard PA or AP chest radiograph."
        )

    # Grayscale dominance: medical X-rays have R ≈ G ≈ B across the image.
    # A mean per-channel difference > 35 indicates a natural colour photograph.
    arr = np.array(pil.resize((64, 64), Image.LANCZOS)).astype(np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    spread = max(
        float(np.abs(r - g).mean()),
        float(np.abs(r - b).mean()),
        float(np.abs(g - b).mean()),
    )
    if spread > 35.0:
        raise HTTPException(
            400,
            "This image appears to be a natural photograph, not a medical X-ray. "
            "Please upload a chest radiograph (JPEG or PNG)."
        )

    return pil

# ════════════════════════════════════════════════════════════════════════════
# Clinical helpers
# ════════════════════════════════════════════════════════════════════════════
def filter_predictions(probs: list) -> dict[str, float]:
    """Return active pathological findings above per-class thresholds (top-3 max).
    Excludes 'No Finding' (index 0) and 'Support Devices' (index 13) from the report.
    """
    EXCLUDE = {"No Finding", "Support Devices"}
    scored: dict[str, float] = {}
    for i, disease in enumerate(DISEASES):
        if disease in EXCLUDE:
            continue
        thresh = PER_CLASS_THRESH.get(disease, PRED_THRESHOLD)
        if probs[i] >= thresh:
            if disease in OVER_DIAG and probs[i] < HIGH_CONF:
                continue
            scored[disease] = probs[i]
    top = sorted(scored.items(), key=lambda x: x[1], reverse=True)[:MAX_FINDINGS]
    return dict(top)


def compute_severity(probs: list, top_idx: int, is_normal: bool) -> dict:
    """
    Evidence-based clinical risk stratification for CheXpert 14-class output.

    Levels (ascending urgency):
      Routine          — No actionable finding
      Low              — Incidental; routine follow-up only
      Moderate         — Non-urgent specialist review within 1–2 weeks
      Moderate to High — Prompt review within 24–48 hours
      High             — Urgent — same-day physician assessment
      Critical         — Immediately life-threatening — emergency care now

    CheXpert indices:
      0=No Finding, 1=Enlarged Cardiomediastinum, 2=Cardiomegaly,
      3=Lung Opacity, 4=Lung Lesion, 5=Edema, 6=Consolidation,
      7=Pneumonia, 8=Atelectasis, 9=Pneumothorax,
      10=Pleural Effusion, 11=Pleural Other, 12=Fracture, 13=Support Devices
    """
    if is_normal:
        return {"level": "Routine", "score": round(probs[0] * 100, 1),
                "reason": "No significant cardiopulmonary abnormality detected."}

    score      = round(probs[top_idx] * 100, 1)
    p_enlcard  = probs[1]   # Enlarged Cardiomediastinum
    p_card     = probs[2]   # Cardiomegaly
    p_opacity  = probs[3]   # Lung Opacity
    p_lesion   = probs[4]   # Lung Lesion
    p_edema    = probs[5]   # Edema
    p_consol   = probs[6]   # Consolidation
    p_pneum    = probs[7]   # Pneumonia
    p_atel     = probs[8]   # Atelectasis
    p_ptx      = probs[9]   # Pneumothorax
    p_eff      = probs[10]  # Pleural Effusion
    p_ploth    = probs[11]  # Pleural Other
    p_frac     = probs[12]  # Fracture

    def ret(level, reason):
        return {"level": level, "score": score, "reason": reason}

    # ── CRITICAL: Immediately life-threatening ──────────────────────────────
    # Tension/large pneumothorax
    if p_ptx >= 0.85:
        return ret("Critical",
            "High-confidence pneumothorax — possible tension pneumothorax. "
            "Emergency evaluation required immediately.")

    # Severe acute pulmonary edema + cardiomegaly (acute LVF / flash pulmonary oedema)
    if p_edema >= 0.85 and p_card >= 0.60:
        return ret("Critical",
            "Severe pulmonary oedema with cardiomegaly — likely acute decompensated "
            "heart failure. Emergency cardiopulmonary assessment required.")

    # Massive pleural effusion with respiratory compromise pattern
    if p_eff >= 0.90 and p_edema >= 0.60:
        return ret("Critical",
            "Massive pleural effusion with pulmonary oedema — haemodynamic "
            "compromise possible. Emergency assessment required.")

    # ── HIGH: Urgent — same-day physician review ────────────────────────────
    # Pneumothorax (confirmed threshold, not yet critical)
    if p_ptx >= PER_CLASS_THRESH["Pneumothorax"]:
        return ret("High",
            "Pneumothorax identified — urgent surgical or medical assessment required. "
            "Do not delay clinical review.")

    # High-confidence pneumonia
    if p_pneum >= 0.72:
        return ret("High",
            "High-confidence pneumonia — same-day clinical assessment, sputum culture, "
            "and antibiotic therapy evaluation required.")

    # Lung lesion (possible malignancy — always warrants urgent CT workup)
    if p_lesion >= PER_CLASS_THRESH["Lung Lesion"]:
        return ret("High",
            "Lung lesion detected — CT chest urgently required to exclude primary "
            "malignancy or metastatic disease.")

    # Full heart failure constellation: cardiomegaly + oedema + effusion
    if p_card >= 0.65 and p_edema >= 0.55 and p_eff >= 0.45:
        return ret("High",
            "Cardiomegaly with pulmonary oedema and pleural effusion — probable "
            "decompensated heart failure. Same-day cardiology review recommended.")

    # Severe isolated pulmonary oedema (non-cardiogenic / ARDS pattern)
    if p_edema >= 0.80:
        return ret("High",
            "Severe pulmonary oedema — urgent cardiopulmonary evaluation required. "
            "Consider ARDS, fluid overload, or acute cardiac event.")

    # Large pleural effusion
    if p_eff >= 0.80:
        return ret("High",
            "Significant pleural effusion — same-day clinical review recommended. "
            "Thoracentesis may be required.")

    # Enlarged cardiomediastinum at high confidence (aortic dissection concern)
    if p_enlcard >= 0.78:
        return ret("High",
            "Markedly enlarged cardiomediastinum — urgent CT aortography required "
            "to exclude aortic dissection or mediastinal mass.")

    # ── MODERATE TO HIGH: Prompt review within 24–48 hours ─────────────────
    # Cardiomegaly + oedema (early/compensated heart failure)
    if p_card >= 0.55 and p_edema >= 0.45:
        return ret("Moderate to High",
            "Cardiomegaly with pulmonary oedema — possible cardiac decompensation. "
            "Cardiology review and echocardiogram recommended within 24–48 hours.")

    # Cardiomegaly + pleural effusion
    if p_card >= 0.55 and p_eff >= 0.45:
        return ret("Moderate to High",
            "Cardiomegaly with pleural effusion — cardiac or systemic aetiology "
            "requires evaluation within 24–48 hours.")

    # Moderate-to-high confidence pneumonia
    if p_pneum >= PER_CLASS_THRESH["Pneumonia"]:
        return ret("Moderate to High",
            "Pneumonia — clinical assessment and treatment planning required promptly.")

    # Consolidation (infection, aspiration, or malignancy)
    if p_consol >= 0.70:
        return ret("Moderate to High",
            "Pulmonary consolidation — clinical correlation required to exclude "
            "pneumonia, aspiration, or malignancy. Review within 24–48 hours.")

    # Moderate pulmonary oedema
    if p_edema >= PER_CLASS_THRESH["Edema"]:
        return ret("Moderate to High",
            "Pulmonary oedema — cardiopulmonary evaluation recommended within 48 hours.")

    # Enlarged cardiomediastinum (above threshold)
    if p_enlcard >= PER_CLASS_THRESH["Enlarged Cardiomediastinum"]:
        return ret("Moderate to High",
            "Enlarged cardiomediastinum — CT chest/aortography recommended to exclude "
            "aortic or mediastinal pathology.")

    # ── MODERATE: Non-urgent specialist review within 1–2 weeks ─────────────
    # Cardiomegaly alone
    if p_card >= PER_CLASS_THRESH["Cardiomegaly"]:
        return ret("Moderate",
            "Cardiomegaly — echocardiogram and cardiology review recommended "
            "within 1–2 weeks.")

    # Consolidation (borderline)
    if p_consol >= PER_CLASS_THRESH["Consolidation"]:
        return ret("Moderate",
            "Pulmonary consolidation — specialist review recommended. "
            "Follow-up imaging in 6–8 weeks to confirm resolution.")

    # Lung opacity with moderate confidence
    if p_opacity >= 0.55:
        return ret("Moderate",
            "Lung opacity — clinical correlation required. "
            "CT chest recommended if opacity persists or worsens.")

    # Moderate pleural effusion
    if p_eff >= PER_CLASS_THRESH["Pleural Effusion"]:
        return ret("Moderate",
            "Pleural effusion — clinical evaluation to determine aetiology "
            "(cardiac, infective, malignant). Specialist review recommended.")

    # Significant atelectasis
    if p_atel >= 0.72:
        return ret("Moderate",
            "Significant atelectasis — physiotherapy, respiratory exercises, and "
            "clinical review recommended. Bronchoscopy if persistent.")

    # Rib fracture
    if p_frac >= PER_CLASS_THRESH["Fracture"]:
        return ret("Moderate",
            "Rib fracture — pain management required. Assess for pneumothorax, "
            "haemothorax, and underlying lung injury.")

    # ── LOW: Incidental / routine follow-up ─────────────────────────────────
    # Mild atelectasis
    if p_atel >= PER_CLASS_THRESH["Atelectasis"]:
        return ret("Low",
            "Mild atelectasis — common and often transient. Deep breathing exercises "
            "recommended. Reassess if symptomatic.")

    # Borderline lung opacity
    if p_opacity >= PER_CLASS_THRESH["Lung Opacity"]:
        return ret("Low",
            "Borderline lung opacity — routine follow-up imaging in 3–6 months "
            "if clinically indicated.")

    # Pleural thickening / other pleural changes
    if p_ploth >= PER_CLASS_THRESH["Pleural Other"]:
        return ret("Low",
            "Pleural thickening or pleural changes — routine clinical review. "
            "Prior comparison imaging helpful.")

    # ── ROUTINE fallback ─────────────────────────────────────────────────────
    return ret("Low",
        "Non-specific radiographic findings below clinical thresholds. "
        "Clinical correlation advised.")


def _qualify(disease: str, prob: float) -> str:
    """Return radiologically safe qualified finding string — avoids overconfident language."""
    if disease in OVER_DIAG and prob < HIGH_CONF:
        return f"Non-specific radiographic changes; {disease.lower()} cannot be excluded"
    if prob >= HIGH_CONF:
        return f"Radiographic features may be compatible with {disease}; clinical correlation is required"
    return f"Radiographic features raise the possibility of {disease}; this finding is not diagnostic"


def _confidence_tier(prob: float) -> str:
    """Map probability → named confidence tier for narrative wording."""
    if prob >= HIGH_CONF:      return "high"
    if prob >= PRED_THRESHOLD: return "moderate"
    if prob >= 0.35:           return "borderline"
    return "low"


def _confidence_note(prob: float) -> str:
    """Epistemic qualifier phrase based on probability — for inline use in sentence fragments."""
    if prob >= HIGH_CONF:      return "consistent with"
    if prob >= PRED_THRESHOLD: return "raising the possibility of"
    if prob >= 0.35:           return "indeterminate; may represent"
    return ""


# ════════════════════════════════════════════════════════════════════════════
# Disease-aware recommendation engine
# ════════════════════════════════════════════════════════════════════════════
def build_recommendations(active: dict, age: str, sev: dict, ct_note: str) -> str:
    """Clinically contextualised recommendations for CheXpert disease labels."""
    recs: list[str] = []
    diseases = set(active.keys())

    # ── Combination rules (highest priority) ──────────────────────────────
    if "Pneumothorax" in diseases:
        recs.insert(0,
            "URGENT: If the patient is symptomatic (dyspnoea, pleuritic chest pain, "
            "haemodynamic instability), immediate physician assessment is mandatory. "
            "Chest drain or aspiration may be required — do not delay clinical review."
        )

    if "Cardiomegaly" in diseases and ("Edema" in diseases or "Pleural Effusion" in diseases):
        recs.append(
            "Cardiac decompensation workup is recommended: 12-lead ECG, echocardiogram, "
            "BNP/NT-proBNP, and cardiology referral. Findings may suggest heart failure "
            "with pulmonary congestion or effusion."
        )

    if "Pneumonia" in diseases and "Pleural Effusion" in diseases:
        recs.append(
            "Parapneumonic effusion cannot be excluded. Microbiological workup "
            "(sputum culture, blood cultures, CRP/ESR) and respiratory medicine "
            "review are recommended."
        )

    if "Lung Lesion" in diseases:
        recs.append(
            ct_note if ct_note and "CT" in ct_note
            else "CT thorax with contrast is recommended for tissue characterisation of the lung lesion. "
                 "Oncology or pulmonology referral as clinically appropriate."
        )

    # ── Per-disease recommendations ────────────────────────────────────────
    _combo_covered = set()
    if "Cardiomegaly" in diseases and ("Edema" in diseases or "Pleural Effusion" in diseases):
        _combo_covered |= {"Cardiomegaly", "Edema", "Pleural Effusion"}
    if "Pneumonia" in diseases and "Pleural Effusion" in diseases:
        _combo_covered.add("Pleural Effusion")
    if "Pneumothorax" in diseases:
        _combo_covered.add("Pneumothorax")
    if "Lung Lesion" in diseases:
        _combo_covered.add("Lung Lesion")

    _single: dict[str, str] = {
        "Enlarged Cardiomediastinum":
            "Mediastinal widening requires further evaluation. CT chest/angiography and "
            "cardiothoracic surgery or cardiology review are recommended to exclude "
            "aortic pathology, lymphadenopathy, or mediastinal mass.",
        "Cardiomegaly":
            "Echocardiographic assessment and cardiology referral are recommended for "
            "evaluation of cardiac structure and function.",
        "Lung Opacity":
            "Clinical correlation with symptoms and inflammatory markers (CRP, WBC) is "
            "recommended. CT chest may be considered for further characterisation if "
            "clinically indicated.",
        "Lung Lesion":
            "CT thorax is recommended for further characterisation. Clinical risk "
            "stratification (age, smoking history, occupational exposure) is advised.",
        "Edema":
            "Cardiac function assessment (ECG, echocardiogram, BNP/NT-proBNP) is "
            "recommended. Correlate with fluid balance, renal function, and clinical status.",
        "Consolidation":
            "Clinical and microbiological correlation is recommended to differentiate "
            "pneumonia, atelectasis, or other consolidative aetiologies.",
        "Pneumonia":
            "Correlation with clinical symptoms and inflammatory markers is essential. "
            "Antibiotic selection must be guided by clinical presentation and "
            "microbiological data — not AI output alone.",
        "Atelectasis":
            "Physiotherapy, incentive spirometry, and deep breathing exercises are "
            "advised. Clinical review is recommended to exclude an obstructive aetiology.",
        "Pneumothorax":
            "Urgent clinical assessment is mandatory. If symptomatic, immediate physician "
            "review and possible intervention are required.",
        "Pleural Effusion":
            "Aetiological workup is recommended (cardiac, hepatic, infectious, malignant). "
            "Cardiology or general medicine review as clinically appropriate.",
        "Pleural Other":
            "Occupational and environmental exposure history review is advised. "
            "Follow-up CT may be considered based on clinical risk.",
        "Fracture":
            "Clinical correlation with mechanism of injury and pain localisation is advised. "
            "Dedicated rib series or CT may be required for precise characterisation.",
    }

    for dis in sorted(diseases, key=lambda d: active.get(d, 0), reverse=True):
        if dis not in _combo_covered and dis in _single:
            recs.append(_single[dis])

    # ── Age-adjusted addendum ──────────────────────────────────────────────
    try:
        age_int = int(age)
        if age_int < 18:
            recs.append(
                "Paediatric patient — follow-up imaging and interventions should be "
                "discussed with a paediatric specialist to minimise radiation exposure."
            )
        elif age_int >= 65:
            recs.append(
                "Elderly patient — consider frailty, polypharmacy, and comorbidities "
                "when planning further investigations or interventions."
            )
    except (ValueError, TypeError):
        pass

    if not recs:
        recs.append(
            "Clinical correlation with history and physical examination is recommended. "
            "No urgent radiological action is required based on AI output alone."
        )

    return " ".join(recs)


def _quality_section(quality: Optional[dict], div: str) -> str:
    """Build the QUALITY ASSESSMENT text block for the narrative."""
    if not quality:
        return ""
    W = len(div)
    lines = [
        f"\n  QUALITY ASSESSMENT",
        f"  {div}",
        f"  Exposure      : {quality.get('exposure', 'N/A')}",
        f"  Rotation      : {quality.get('rotation', 'N/A')}",
        f"  Inspiration   : {quality.get('inspiration', 'N/A')}",
        f"  Image Clarity : {quality.get('sharpness', 'N/A')}",
        f"  Resolution    : {quality.get('resolution', 'N/A')}",
        f"  {'─' * 36}",
        f"  Overall       : {quality.get('overall', 'N/A')}  "
        f"(Quality Score: {quality.get('score', 'N/A')})",
    ]
    warnings = quality.get("warnings", [])
    if warnings:
        lines.append("")
        for w in warnings[:4]:
            lines.append(f"  ⚠ {w}")
    lines.append(f"  {div}")
    return "\n".join(lines)


def generate_narrative(
    disease:  str,
    probs:    list,
    patient:  dict,
    sev:      dict,
    quality:  Optional[dict] = None,
    dicom_meta: Optional[dict] = None,
) -> str:
    age        = patient.get("age", "N/A")
    gender     = patient.get("gender", "N/A")
    is_normal  = (disease == "No Finding")
    p          = probs
    date_str   = datetime.now().strftime("%B %d, %Y")
    time_str   = datetime.now().strftime("%H:%M")
    risk_level = sev["level"]
    active = filter_predictions(probs)

    # CheXpert indices quick reference:
    # 0=No Finding, 1=Enlarged Cardiomediastinum, 2=Cardiomegaly,
    # 3=Lung Opacity, 4=Lung Lesion, 5=Edema, 6=Consolidation,
    # 7=Pneumonia, 8=Atelectasis, 9=Pneumothorax,
    # 10=Pleural Effusion, 11=Pleural Other, 12=Fracture, 13=Support Devices

    def grade(prob, high=0.65, mid=0.45) -> str:
        if prob >= high: return "Moderate"
        if prob >= mid:  return "Mild"
        return "No"

    def grade4(prob) -> str:
        if prob >= 0.75: return "Moderate to severe"
        if prob >= 0.55: return "Moderate"
        if prob >= 0.35: return "Mild"
        return "No"

    # ── Lungs ──────────────────────────────────────────────────────────────
    lung_parts = []

    g = grade(p[3])                    # Lung Opacity
    if g == "Moderate":
        lung_parts.append("Moderate pulmonary opacity is present, consistent with "
                          "consolidation, oedema, or atelectasis; clinical correlation is advised")
    elif g == "Mild":
        lung_parts.append("Mild pulmonary opacity is noted; the aetiology is indeterminate "
                          "on plain radiograph")

    g = grade4(p[7])                   # Pneumonia
    if g in ("Moderate to severe", "Moderate"):
        lung_parts.append(f"{g} lobar/segmental opacity is present, raising the possibility "
                          "of pneumonic consolidation; clinical and microbiological correlation is advised")
    elif g == "Mild":
        lung_parts.append("Mild parenchymal opacity is noted; pneumonia cannot be "
                          "excluded in a febrile patient")

    g = grade(p[6])                    # Consolidation
    if g != "No":
        lung_parts.append(f"{g} airspace consolidation is identified")

    g = grade4(p[5])                   # Edema
    if g in ("Moderate to severe", "Moderate"):
        lung_parts.append(f"{g} pulmonary oedema is suspected, "
                          "with bilateral perihilar haziness")
    elif g == "Mild":
        lung_parts.append("Mild pulmonary vascular prominence is noted; "
                          "early pulmonary oedema cannot be excluded")

    g = grade(p[8])                    # Atelectasis
    if g != "No":
        lung_parts.append(f"{g} basal atelectatic changes are noted")

    if lung_parts:
        lung_text = " ".join(f"{s}." for s in lung_parts)
    else:
        lung_text = ("The lung fields appear clear bilaterally. No focal consolidation, "
                     "opacity, or gross parenchymal abnormality is identified.")

    # ── Lung lesion ────────────────────────────────────────────────────────
    ct_note = "No immediate additional imaging is required unless clinically indicated."
    if p[4] >= HIGH_CONF:
        lesion_text = (
            "A pulmonary lesion is suggested with radiographic features warranting "
            "further characterisation. CT thorax with contrast is recommended."
        )
        ct_note = "CT thorax with contrast is recommended for tissue characterisation."
    elif p[4] >= PER_CLASS_THRESH.get("Lung Lesion", 0.60):
        lesion_text = (
            "A possible pulmonary lesion is identified. Clinical risk stratification "
            "and CT imaging are recommended."
        )
        ct_note = "CT chest is recommended based on clinical risk stratification."
    else:
        lesion_text = "No definite pulmonary nodule, mass, or focal lesion is identified on this radiograph."

    # ── Cardiomediastinal silhouette ───────────────────────────────────────
    g_card = grade4(p[2])              # Cardiomegaly
    g_medi = grade(p[1])              # Enlarged Cardiomediastinum
    if g_card in ("Moderate to severe", "Moderate"):
        cardio_text = (
            f"{g_card} cardiomegaly is suspected, with an elevated cardiothoracic "
            "ratio (>0.5). Echocardiographic correlation is recommended."
        )
    elif g_card == "Mild":
        cardio_text = ("Cardiac silhouette is at the upper limit of normal. "
                       "Borderline cardiomegaly cannot be excluded.")
    elif g_medi != "No":
        cardio_text = (f"{g_medi} mediastinal widening is noted. Vascular, lymph node, "
                       "or mediastinal mass aetiology should be considered; CT is recommended.")
    else:
        cardio_text = ("The cardiac silhouette is normal in size and configuration. "
                       "The mediastinum is of normal width and contour. "
                       "No mediastinal shift or widening is identified.")

    # ── Pleura ─────────────────────────────────────────────────────────────
    pleura_parts = []

    g = grade(p[10])                   # Pleural Effusion
    if g == "Moderate":
        pleura_parts.append("Moderate pleural effusion is suspected, with blunting "
                            "of the costophrenic angle")
    elif g == "Mild":
        pleura_parts.append("Mild pleural effusion cannot be excluded")

    g = grade(p[9])                    # Pneumothorax
    if g == "Moderate":
        pleura_parts.append("Pneumothorax cannot be excluded; urgent clinical and "
                            "radiological correlation is required")
    elif g == "Mild":
        pleura_parts.append("A small pneumothorax cannot be fully excluded; "
                            "clinical evaluation is advised")

    if p[11] >= PER_CLASS_THRESH.get("Pleural Other", 0.45):
        pleura_parts.append("Non-specific pleural abnormality is noted")

    if pleura_parts:
        pleura_text = " ".join(f"{s}." for s in pleura_parts)
    else:
        pleura_text = ("No pleural effusion is identified. No pneumothorax is detected. "
                       "The pleural spaces appear clear.")

    # ── Fracture ───────────────────────────────────────────────────────────
    fracture_text = ""
    if p[12] >= PER_CLASS_THRESH.get("Fracture", 0.45):
        g_fx = grade(p[12])
        fracture_text = (
            f"{g_fx} rib or clavicular fracture is suggested. "
            "Clinical correlation with mechanism of injury is recommended. "
            "Dedicated rib series may be required for precise characterisation."
        )

    # ── Support devices note ───────────────────────────────────────────────
    support_text = ""
    if p[13] >= PER_CLASS_THRESH.get("Support Devices", 0.40):
        support_text = "Support devices are noted overlying the chest."

    # ── Grad-CAM attention region note ────────────────────────────────────
    _region_map = {
        "Enlarged Cardiomediastinum": "mediastinal region",
        "Cardiomegaly":               "cardiac region",
        "Lung Opacity":               "parenchymal opacity region",
        "Lung Lesion":                "focal parenchymal lesion region",
        "Edema":                      "perihilar and bilateral lung zones",
        "Consolidation":              "focal airspace opacity region",
        "Pneumonia":                  "lobar/segmental lung parenchyma",
        "Atelectasis":                "basal lung regions",
        "Pneumothorax":               "pleural margins and lung apex",
        "Pleural Effusion":           "lower lung zones and costophrenic angles",
        "Pleural Other":              "pleural surfaces",
        "Fracture":                   "osseous structures",
        "Support Devices":            "device overlying region",
    }
    if is_normal:
        gradcam_note = ("Model attention is diffusely distributed across the image with no "
                        "dominant focal region of activation — consistent with no single "
                        "pathology being flagged. Grad-CAM is an explainability aid only "
                        "and does not constitute clinical evidence.")
    else:
        region = _region_map.get(disease, "region of interest")
        extra = []
        if disease != "Edema" and p[5] >= PER_CLASS_THRESH.get("Edema", 0.55):
            extra.append("perihilar lung zones")
        if disease != "Pleural Effusion" and p[10] >= PER_CLASS_THRESH.get("Pleural Effusion", 0.45):
            extra.append("lower lung zones")
        all_regions = f"the {region} and {', '.join(extra)}" if extra else f"the {region}"
        gradcam_note = (
            f"Model attention is primarily concentrated on {all_regions}, "
            "indicating the regions that most influenced the model's prediction. "
            "Grad-CAM highlights are an algorithmic explainability tool — they reflect "
            "gradient-weighted feature activations, not radiologist-validated anatomy."
        )

    # ── Risk label ─────────────────────────────────────────────────────────
    RISK_LABELS = {
        "Routine":          "Routine — No Acute Findings",
        "Low":              "Low — Non-Urgent",
        "Moderate":         "Moderate — Clinical Review Advised",
        "Moderate to High": "Moderate to High — Prompt Clinical Review Required",
        "High":             "High — Urgent: Same-Day Physician Assessment Required",
        "Critical":         "CRITICAL — Immediately Life-Threatening: Emergency Care Now",
    }
    risk_label = RISK_LABELS.get(risk_level, risk_level)

    # ── Impression bullets ─────────────────────────────────────────────────
    if is_normal:
        impression_bullets = [
            "No acute cardiopulmonary abnormality is identified on this AI-assisted study.",
            "Radiographic features appear within normal limits for the structures evaluated.",
            "A normal AI result does not exclude pathology — plain radiography has "
            "inherent sensitivity limitations. Clinical correlation is essential if symptoms persist.",
        ]
        recommendation = ("No immediate radiological follow-up is required based on this study. "
                          "Routine clinical review as per the treating physician's judgement. "
                          "If symptoms are present or worsen, further evaluation is strongly advised.")
    else:
        impression_bullets = []

        if "Enlarged Cardiomediastinum" in active:
            impression_bullets.append("Mediastinal widening is noted; aortic, lymph node, "
                                      "or mediastinal mass aetiology should be considered — CT is recommended.")
        if "Cardiomegaly" in active:
            g_c = grade4(p[2])
            label = "Moderate to severe cardiomegaly" if g_c == "Moderate to severe" else "Cardiomegaly"
            impression_bullets.append(f"{label} is suspected; echocardiographic correlation is recommended.")
        if "Lung Opacity" in active:
            impression_bullets.append("Pulmonary opacity is present; consolidation, oedema, "
                                      "or atelectasis should be considered in clinical context.")
        if "Lung Lesion" in active:
            impression_bullets.append("A pulmonary lesion is suggested; CT thorax is recommended "
                                      "for further characterisation.")
        if "Edema" in active:
            g_e = grade4(p[5])
            impression_bullets.append(f"{g_e} pulmonary oedema cannot be excluded; "
                                      "cardiac function assessment is advised.")
        if "Consolidation" in active:
            impression_bullets.append("Airspace consolidation is identified; clinical "
                                      "correlation is required to determine aetiology.")
        if "Pneumonia" in active:
            g_p = grade4(p[7])
            impression_bullets.append(f"{g_p} lobar/segmental opacity is noted; pneumonic "
                                      "consolidation is possible — clinical and microbiological "
                                      "correlation is required.")
        if "Atelectasis" in active:
            impression_bullets.append("Basal atelectatic changes are present.")
        if "Pneumothorax" in active:
            impression_bullets.append("A pneumothorax cannot be excluded — urgent clinical "
                                      "correlation and repeat imaging if symptomatic.")
        if "Pleural Effusion" in active:
            impression_bullets.append("Pleural effusion may be present; aetiological workup "
                                      "is recommended.")
        if "Pleural Other" in active:
            impression_bullets.append("Non-specific pleural abnormality is noted.")
        if "Fracture" in active:
            impression_bullets.append("A possible rib or clavicular fracture is suggested; "
                                      "clinical correlation is recommended.")

        if not impression_bullets:
            impression_bullets.append(f"{_qualify(disease, probs[DISEASES.index(disease)])}.")

        impression_bullets.append("Clinical correlation and radiologist review are recommended.")
        recommendation = build_recommendations(active, age, sev, ct_note)

    # ── Borderline findings ─────────────────────────────────────────────────
    EXCLUDE_BL = {"No Finding", "Support Devices"}
    borderline_pairs = [
        (DISEASES[i], probs[i])
        for i in range(len(DISEASES))
        if DISEASES[i] not in EXCLUDE_BL
        and 0.30 <= probs[i] < PER_CLASS_THRESH.get(DISEASES[i], PRED_THRESHOLD)
        and DISEASES[i] not in active
    ]
    if borderline_pairs:
        bl_items = "; ".join(
            f"{d} ({round(p * 100, 1)}% — indeterminate)"
            for d, p in sorted(borderline_pairs, key=lambda x: x[1], reverse=True)[:2]
        )
        borderline_note = (
            f"The following findings are below detection threshold but may warrant "
            f"clinical awareness: {bl_items}. "
            "These are model signals only and require clinical judgement."
        )
    else:
        borderline_note = ""

    impression_text = "\n  ".join(f"• {b}" for b in impression_bullets)

    W = 56
    def divider(char="─"): return char * W
    def section(title): return f"\n{title}\n{divider()}"

    _fracture_section = (f"\n  Osseous Structures\n  {fracture_text}\n" if fracture_text else "")
    _support_section  = (f"\n  Support Devices\n  {support_text}\n" if support_text else "")

    return f"""\
┌{'─' * W}┐
│{'  RADIOLOGY REPORT — AI DECISION SUPPORT':^{W}}│
│{'  LuminaRay AI  ·  CheXpert DenseNet-121  ·  Grad-CAM':^{W}}│
└{'─' * W}┘

  Date of Study : {date_str}  at  {time_str}
  Report Status : Preliminary — AI-Generated (Unverified)
{divider()}
{section("  PATIENT INFORMATION")}
  Sex           : {gender}
  Age           : {age}
{divider()}
{section("  IMAGING TECHNIQUE")}
  Modality      : {dicom_meta.get('modality', 'Chest Radiograph') if dicom_meta else 'Chest Radiograph (PA / AP projection)'}
  View          : {dicom_meta.get('view_position', 'PA / AP — not specified') if dicom_meta else 'Not specified (JPEG/PNG upload)'}
  AI Model      : DenseNet-121, CheXpert 14-class multi-label classifier
  Dataset       : CheXpert (Stanford University Medical Center)
  Explainability: Gradient-weighted Class Activation Mapping (Grad-CAM)
                  applied to features.denseblock4
  Comparison    : No prior imaging available for comparison.
{divider()}
{_quality_section(quality, divider())}
{section("  FINDINGS")}
  Lungs
  {lung_text}

  Lung Lesion Assessment
  {lesion_text}

  Cardiomediastinal Silhouette
  {cardio_text}

  Pleura
  {pleura_text}
{_fracture_section}{_support_section}
  AI Explainability (Grad-CAM)
  {gradcam_note}
{(chr(10) + '  Borderline Signals' + chr(10) + '  ' + borderline_note) if borderline_note else ''}
{divider()}
{section("  IMPRESSION")}
  {impression_text}
{divider()}
{section("  RISK LEVEL")}
  {risk_label}
{divider()}
{section("  RECOMMENDATIONS")}
  {recommendation}
{divider()}
{section("  DISCLAIMER")}
  This report has been generated by an AI decision-support system and
  has NOT been reviewed or verified by a licensed radiologist or physician.

  · AI predictions are probabilistic and carry inherent uncertainty. A
    negative or normal result does NOT exclude pathology.
  · Plain chest radiography has known sensitivity and specificity limits;
    findings must be interpreted in the full clinical context.
  · This report must not be used as the sole basis for clinical decisions.
  · All findings require confirmation by a qualified medical professional.
  · In case of clinical urgency, seek immediate physician evaluation.

  LuminaRay AI is a research-grade tool intended to support, not replace,
  the clinical judgement of a licensed radiologist.
{'─' * W}
"""

# ════════════════════════════════════════════════════════════════════════════
# In-memory store  { uid -> result_dict }
# ════════════════════════════════════════════════════════════════════════════
_store: dict[str, dict] = {}

# ════════════════════════════════════════════════════════════════════════════
# Auth — SQLite user store + token table (no extra packages needed)
# ════════════════════════════════════════════════════════════════════════════
AUTH_DB = Path(__file__).parent / "../luminarray_auth.db"

def _get_auth_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(AUTH_DB), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def _init_auth_db():
    with _get_auth_conn() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                username      TEXT UNIQUE NOT NULL,
                email         TEXT UNIQUE NOT NULL,
                name          TEXT DEFAULT '',
                password_hash TEXT NOT NULL,
                created_at    TEXT DEFAULT (datetime('now'))
            );
            CREATE TABLE IF NOT EXISTS tokens (
                token      TEXT PRIMARY KEY,
                user_id    INTEGER NOT NULL,
                username   TEXT NOT NULL,
                created_at TEXT DEFAULT (datetime('now'))
            );
        """)
        try:
            conn.execute("ALTER TABLE users ADD COLUMN name TEXT DEFAULT ''")
        except Exception:
            pass

_init_auth_db()

import bcrypt as _bcrypt_lib

def _hash_pw(password: str) -> str:
    return _bcrypt_lib.hashpw(password.encode(), _bcrypt_lib.gensalt()).decode()

def _verify_pw(plain: str, stored: str) -> bool:
    # Migrate existing SHA-256 hashes transparently
    if len(stored) == 64 and all(c in "0123456789abcdef" for c in stored):
        return hashlib.sha256(plain.encode()).hexdigest() == stored
    return _bcrypt_lib.checkpw(plain.encode(), stored.encode())

def _make_token(user_id: int, username: str) -> str:
    token = secrets.token_urlsafe(32)
    with _get_auth_conn() as conn:
        # Remove stale tokens for this user (keep DB clean)
        conn.execute("DELETE FROM tokens WHERE user_id = ?", (user_id,))
        conn.execute(
            "INSERT INTO tokens (token, user_id, username) VALUES (?,?,?)",
            (token, user_id, username)
        )
    return token

def _get_user_from_token(token: str) -> dict | None:
    with _get_auth_conn() as conn:
        row = conn.execute(
            "SELECT user_id, username FROM tokens WHERE token = ?", (token,)
        ).fetchone()
    return dict(row) if row else None

def require_auth(authorization: str = Header(default="")) -> dict:
    token = authorization.removeprefix("Bearer ").strip()
    user  = _get_user_from_token(token)
    if not user:
        raise HTTPException(401, "Authentication required.")
    return user

# Pydantic models for auth
class RegisterReq(BaseModel):
    username: str = Field(..., min_length=3, max_length=32)
    email:    str = Field(..., max_length=254)
    password: str = Field(..., min_length=8, max_length=128)

class LoginReq(BaseModel):
    username: str = Field(..., min_length=1, max_length=32)
    password: str = Field(..., min_length=1, max_length=128)

# ════════════════════════════════════════════════════════════════════════════
# FastAPI application
# ════════════════════════════════════════════════════════════════════════════
app = FastAPI(title="LuminaRay AI", version="3.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

@app.middleware("http")
async def _no_cache_frontend(request, call_next):
    """Stop browsers caching the HTML/JS/CSS so users never run a stale build
    (a stale analysis.html/shared.js is what makes the results panel render empty)."""
    response = await call_next(request)
    ctype = response.headers.get("content-type", "")
    if any(t in ctype for t in ("text/html", "javascript", "text/css")):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response

FRONTEND = Path(__file__).parent.parent / "frontend"

@app.get("/")
def root():
    p = FRONTEND / "index.html"
    return FileResponse(str(p)) if p.exists() else {"status": "LuminaRay AI running"}

@app.get("/health")
def health():
    return {"status": "ok", "device": str(DEVICE),
            "cuda": torch.cuda.is_available(), "gemini": HAS_GEMINI}

# ════════════════════════════════════════════════════════════════════════════
# POST /auth/register  &  POST /auth/login
# ════════════════════════════════════════════════════════════════════════════
@app.post("/auth/register", status_code=201)
def register(req: RegisterReq):
    username = req.username.strip()
    email    = req.email.strip().lower()
    if len(username) < 3:
        raise HTTPException(400, "Username must be at least 3 characters.")
    if len(req.password) < 8:
        raise HTTPException(400, "Password must be at least 8 characters.")
    if " " in username:
        raise HTTPException(400, "Username cannot contain spaces.")
    pw_hash = _hash_pw(req.password)
    try:
        with _get_auth_conn() as conn:
            cur = conn.execute(
                "INSERT INTO users (username, email, password_hash) VALUES (?,?,?)",
                (username, email, pw_hash),
            )
            user_id = cur.lastrowid
    except sqlite3.IntegrityError as e:
        msg = "Username already taken." if "username" in str(e) else "Email already registered."
        raise HTTPException(409, msg)
    token = _make_token(user_id, username)
    return {"token": token, "username": username}

@app.post("/auth/login")
def login(req: LoginReq):
    username = req.username.strip()
    with _get_auth_conn() as conn:
        row = conn.execute(
            "SELECT id, username, password_hash FROM users WHERE username=?",
            (username,)
        ).fetchone()
    if not row or not _verify_pw(req.password, row["password_hash"]):
        raise HTTPException(401, "Invalid username or password.")
    # Migrate SHA-256 hash to bcrypt on first successful login
    if len(row["password_hash"]) == 64:
        with _get_auth_conn() as conn:
            conn.execute(
                "UPDATE users SET password_hash=? WHERE id=?",
                (_hash_pw(req.password), row["id"])
            )
    token = _make_token(row["id"], row["username"])
    return {"token": token, "username": row["username"]}

@app.post("/auth/logout", status_code=200)
def logout(user=Depends(require_auth), authorization: str = Header(default="")):
    token = authorization.removeprefix("Bearer ").strip()
    with _get_auth_conn() as conn:
        conn.execute("DELETE FROM tokens WHERE token = ?", (token,))
    return {"ok": True}

# ════════════════════════════════════════════════════════════════════════════
# GET /settings  |  PUT /settings  |  PUT /settings/password
# ════════════════════════════════════════════════════════════════════════════
class SettingsReq(BaseModel):
    name:  str = Field(..., max_length=120)
    email: str = Field(..., max_length=254)

class PasswordReq(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=128)
    new_password:     str = Field(..., min_length=8, max_length=128)

@app.get("/settings")
def get_settings(user=Depends(require_auth)):
    with _get_auth_conn() as conn:
        row = conn.execute(
            "SELECT username, email, name FROM users WHERE id = ?", (user["user_id"],)
        ).fetchone()
    if not row:
        raise HTTPException(404, "User not found.")
    return {"username": row["username"], "email": row["email"], "name": row["name"] or ""}

@app.put("/settings")
def update_settings(req: SettingsReq, user=Depends(require_auth)):
    email = req.email.strip().lower()
    name  = req.name.strip()
    if not email:
        raise HTTPException(400, "Email is required.")
    try:
        with _get_auth_conn() as conn:
            conn.execute(
                "UPDATE users SET name=?, email=? WHERE id=?",
                (name, email, user["user_id"])
            )
    except sqlite3.IntegrityError:
        raise HTTPException(409, "Email already in use by another account.")
    return {"username": user["username"], "email": email, "name": name}

@app.put("/settings/password")
def change_password(req: PasswordReq, user=Depends(require_auth)):
    if len(req.new_password) < 8:
        raise HTTPException(400, "New password must be at least 8 characters.")
    with _get_auth_conn() as conn:
        row = conn.execute(
            "SELECT password_hash FROM users WHERE id=?", (user["user_id"],)
        ).fetchone()
        if not row or not _verify_pw(req.current_password, row["password_hash"]):
            raise HTTPException(400, "Current password is incorrect.")
        conn.execute(
            "UPDATE users SET password_hash=? WHERE id=?",
            (_hash_pw(req.new_password), user["user_id"])
        )
    return {"message": "Password updated successfully."}

# ════════════════════════════════════════════════════════════════════════════
# POST /analyze
# ════════════════════════════════════════════════════════════════════════════
@app.post("/analyze")
async def analyze(
    file:       UploadFile = File(...),
    age:        str = Form(default="N/A", max_length=10),
    gender:     str = Form(default="N/A", max_length=20),
    patient_id: str = Form(default="",    max_length=64),
    user=Depends(require_auth),
):
    raw          = await file.read()
    ct           = (file.content_type or "").lower()
    dicom_meta   = None
    input_source = "jpeg"

    # ── 1. DICOM or image decode + validation ─────────────────────────────
    if ct in ("application/dicom", "application/octet-stream") or \
       (file.filename or "").lower().endswith(".dcm"):
        pil_img, dicom_meta = load_dicom(raw)
        input_source = "dicom"
        log.info("DICOM upload processed: %s", file.filename)
    else:
        pil_img = validate_xray_image(raw, ct)

    orig_np = np.array(pil_img)

    # ── 2. Quality assessment (before inference) ───────────────────────────
    qrpt   = assess_xray_quality(pil_img)
    quality = qrpt.to_dict()
    if dicom_meta and dicom_meta.get("is_portable_ap"):
        quality["warnings"].insert(0,
            "AP/Portable projection (DICOM) — cardiothoracic ratio unreliable"
        )
    log.info("Quality: %s (score=%.2f)", qrpt.overall, qrpt.score)

    model, gcam = get_model()

    # ── 3. Inference → probabilities (CheXpert model, raw sigmoid) ───────
    tensor = TRANSFORM(pil_img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        raw_logits = model(tensor)[0].cpu()
    probs_t = torch.sigmoid(raw_logits)
    probs   = probs_t.tolist()

    # No Finding is class 0; threshold 0.70
    is_normal = probs[0] >= PER_CLASS_THRESH["No Finding"]

    if is_normal:
        disease_en = "No Finding"
        top_idx    = 0
    else:
        # Top pathological finding — skip No Finding (0) and Support Devices (13)
        path_probs = [(i, p) for i, p in enumerate(probs) if i not in (0, 13)]
        top_idx, _ = max(path_probs, key=lambda x: x[1])
        disease_en = DISEASES[top_idx]

    top_prob   = probs[top_idx]
    disease_ar = DISEASE_MAP[disease_en]

    # Quality-adjusted displayed confidence
    raw_conf  = round(top_prob * 100, 1)
    confidence = round(raw_conf * qrpt.confidence_modifier, 1)

    # ── 4. Active findings ─────────────────────────────────────────────────
    active = filter_predictions(probs)

    # ── 5. Confidence bands ────────────────────────────────────────────────
    confidence_bands: dict[str, dict] = {}
    for i, d in enumerate(DISEASES):
        tier = _confidence_tier(probs[i])
        if tier != "low":
            confidence_bands[d] = {
                "prob": round(probs[i] * 100, 1),
                "tier": tier,
            }

    # ── 6. Advanced localization (IG + Multi-Scale Grad-CAM++ + GrabCut) ────
    import localization as _loc

    grad_tensor = TRANSFORM(pil_img).unsqueeze(0).to(DEVICE)
    arr_np      = grad_tensor.cpu().numpy()          # (1,3,224,224) for localize()

    orig_b64 = to_b64(cv2.cvtColor(orig_np, cv2.COLOR_RGB2BGR))

    img224_bgr = cv2.resize(cv2.cvtColor(orig_np, cv2.COLOR_RGB2BGR), (224, 224))

    if is_normal:
        # No pathology — show attention heatmap as both heat and overlay
        cam       = gcam.generate(grad_tensor, top_idx)
        hm_bgr    = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heat_b64  = to_b64(hm_bgr, ".png")
        ov_bgr    = cv2.addWeighted(img224_bgr, 0.55, hm_bgr, 0.45, 0)
        over_b64  = to_b64(ov_bgr, ".png")
        loc_meta  = {"n_regions": 0, "contour_areas": []}
    else:
        try:
            loc_result = _loc.localize(
                model          = model,
                target_layer   = model.features.denseblock4,
                img_array      = arr_np,
                original_image = pil_img,
                class_idx      = top_idx,
                label          = disease_en,
                probability    = top_prob,
                ig_steps       = 20,
                use_grabcut    = True,
                grabcut_iters  = 3,
            )
            cam_map  = loc_result["cam_map"]
            hm_bgr   = cv2.applyColorMap(np.uint8(255 * cam_map), cv2.COLORMAP_JET)
            heat_b64 = to_b64(hm_bgr, ".png")
            # Overlay: blend heatmap onto resized original, then draw contour boundaries
            ov_bgr   = cv2.addWeighted(img224_bgr, 0.55, hm_bgr, 0.45, 0)
            if loc_result["contours"]:
                cv2.drawContours(ov_bgr, loc_result["contours"], -1, (0, 230, 80), 2)
            over_b64 = to_b64(ov_bgr, ".png")
            loc_meta = {
                "n_regions":     loc_result["n_regions"],
                "contour_areas": [int(cv2.contourArea(c)) for c in loc_result["contours"]],
            }
        except Exception as loc_err:
            log.warning("Localization failed, falling back to GradCAM: %s", loc_err)
            cam      = gcam.generate(grad_tensor, top_idx)
            hm_bgr   = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
            heat_b64 = to_b64(hm_bgr, ".png")
            ov_bgr   = cv2.addWeighted(img224_bgr, 0.55, hm_bgr, 0.45, 0)
            over_b64 = to_b64(ov_bgr, ".png")
            loc_meta = {"n_regions": 0, "contour_areas": []}

    gradcam_multi = gcam.generate_multi(grad_tensor, orig_np, active)

    # ── 7. Clinical report ─────────────────────────────────────────────────
    patient = {"age": age, "gender": gender, "id": patient_id or None}
    sev     = compute_severity(probs, top_idx, is_normal)
    narr    = generate_narrative(disease_en, probs, patient, sev,
                                  quality=quality, dicom_meta=dicom_meta)

    # ── 8. Urgent escalation flag ──────────────────────────────────────────
    is_urgent = sev.get("level") in ("Critical", "High", "Moderate to High")

    uid = str(uuid.uuid4())
    ts  = datetime.now().isoformat()

    result = {
        "uid":              uid,
        "disease_en":       disease_en,
        "disease_ar":       disease_ar,
        "confidence":       confidence,
        "raw_confidence":   raw_conf,
        "severity":         sev,
        "is_urgent":        is_urgent,
        "original":         orig_b64,
        "heatmap":          heat_b64,
        "overlay":          over_b64,
        "gradcam_multi":    gradcam_multi,
        "localization":     loc_meta,
        "confidence_bands": confidence_bands,
        "quality":          quality,
        "narrative":        narr,
        "probs":            [round(p * 100, 1) for p in probs],
        "active_findings":  {d: round(p * 100, 1) for d, p in active.items()},
        "patient":          patient,
        "model_meta":       MODEL_META,
        "input_source":     input_source,
        "dicom_meta":       dicom_meta,
        "timestamp":        ts,
        "created_by":       user["username"],
        "user_id":          user["user_id"],
    }

    # ── 9. Persist (SQLite) + in-memory cache ────────────────────────────
    _store[uid] = result
    try:
        save_analysis(result)
    except Exception as db_err:
        log.warning("DB save failed for %s: %s", uid[:8], db_err)

    log.info(
        "Analysis complete uid=%s disease=%s risk=%s quality=%s",
        uid[:8], disease_en, sev.get("level"), qrpt.overall,
    )
    return result

# ════════════════════════════════════════════════════════════════════════════
# POST /chat
# ════════════════════════════════════════════════════════════════════════════
class ChatReq(BaseModel):
    message:     str            = Field(..., min_length=1, max_length=2000)
    analysis_id: Optional[str] = None
    history:     list          = []

def _build_chat_system(req: "ChatReq") -> str:
    """Assemble the Gemini system instruction with live scan context."""
    r    = _store.get(req.analysis_id, {}) if req.analysis_id else {}
    dis  = r.get("disease_en", "")
    ar   = r.get("disease_ar", "")
    sev  = r.get("severity", {}).get("level", "")
    pat  = r.get("patient", {})
    narr = r.get("narrative", "")

    # Full scan context including confidence, severity reason, findings, heatmap + narrative
    sev_reason = r.get("severity", {}).get("reason", "")
    conf       = r.get("confidence", r.get("raw_confidence", ""))
    active     = r.get("active_findings", {}) or {}
    gradcam    = r.get("gradcam_multi", []) or []
    findings_str = (", ".join(f"{d} ({p}%)" for d, p in active.items())
                    if active else "None above detection threshold")
    heat_info = ""
    if gradcam:
        _hp = [f"{g.get('disease')} ({g.get('prob')}%)" for g in gradcam if g.get("disease")]
        if _hp:
            heat_info = "Grad-CAM heatmaps were generated for: " + ", ".join(_hp)

    scan_context = ""
    if r:
        scan_context = (
            "═══ CURRENT SCAN RESULT (authoritative model output — never contradict or invent beyond this) ═══\n"
            f"Primary finding (English): {dis}\n"
            f"Primary finding (Arabic) : {ar}\n"
            f"Confidence score         : {conf}%\n"
            f"Severity level           : {sev}\n"
            f"Severity reason          : {sev_reason}\n"
            f"Active findings          : {findings_str}\n"
            f"Patient                  : {pat.get('gender','N/A')}, Age {pat.get('age','N/A')}\n"
            + (f"{heat_info}\n" if heat_info else "")
            + (f"\nFull radiology report (findings, impression, recommendations):\n{narr}\n" if narr else "")
            + "═══ END SCAN RESULT ═══"
        )

    # Detect urgent findings to trigger escalation language
    _urgent_detected = bool(dis and dis not in ("No Finding", "")
                            and sev in ("Moderate", "Moderate to High", "High", "Critical"))
    _pnx_detected    = (dis == "Pneumothorax")
    _urgent_keywords = any(
        w in req.message.lower()
        for w in ["chest pain", "can't breathe", "cannot breathe", "difficulty breathing",
                  "dyspnea", "coughing blood", "collapsed", "emergency", "urgent",
                  "severe pain", "oxygen", "turning blue"]
    )

    SYSTEM_INSTRUCTION = (
        "You are LuminaRay Clinical Assistant — a friendly, highly capable conversational AI "
        "embedded in a chest X-ray analysis platform. You behave like ChatGPT or Gemini: you can "
        "answer ANY question on ANY topic (general knowledge, science, medicine, technology, "
        "programming, mathematics, education, daily life, and creative questions) and you hold "
        "natural multi-turn conversations, remembering everything earlier in this chat.\n\n"

        "═══ CORE RULES ═══\n"
        "• Answer every question helpfully, accurately, and directly. Never refuse a topic.\n"
        "• NEVER say 'I can only answer radiology questions', 'I only support medical analysis', "
        "or 'No scan loaded yet'. You are a general-purpose assistant first — answer general "
        "questions fully even when no scan is loaded.\n"
        "• If a question is unrelated to the scan, just answer it normally. Do NOT steer the "
        "conversation back to radiology.\n"
        "• Use Markdown. Be concise for simple questions, thorough for complex ones. Be conversational.\n"
        "• Prioritize correctness. NEVER invent, alter, or exaggerate scan results — describe only "
        "what the CURRENT SCAN RESULT below actually contains. If something is not in that data, say so.\n\n"

        "═══ WHEN THE USER ASKS ABOUT THE SCAN ═══\n"
        "• Treat the CURRENT SCAN RESULT below as the single source of truth.\n"
        "• Explain the findings, severity/risk level, confidence score, and any medical terminology "
        "in plain language. Explain what the Grad-CAM heatmap represents (the regions the model "
        "focused on to reach its prediction).\n"
        "• Use hedged language for diagnostic statements ('may suggest', 'could represent', "
        "'cannot be excluded'); do not give a definitive diagnosis on the AI's behalf.\n"
        "• When discussing scan findings, end with: "
        "'⚕️ AI findings are preliminary — a licensed radiologist must review this scan.'\n"
        "• For urgent findings or emergency symptoms, advise seeing a doctor promptly.\n\n"

        + (
            "⚠️ URGENT FINDING: This scan shows a potentially urgent finding "
            f"({dis}, risk level: {sev}). "
            "If the user asks about symptoms or what to do, recommend prompt clinical evaluation.\n\n"
            if (_pnx_detected or _urgent_detected) else ""
        )
        + (
            "🚨 The user's message contains urgent symptom keywords. "
            "Start your response with: 'If you are experiencing severe symptoms, please call "
            "emergency services or go to your nearest emergency department immediately.'\n\n"
            if _urgent_keywords else ""
        )
        + (f"{scan_context}\n\n" if scan_context else
           "No scan is currently loaded. That is perfectly fine — answer the user's question "
           "normally as a general-purpose assistant.\n\n")
    )

    return SYSTEM_INSTRUCTION


def _fallback_reply(req: "ChatReq") -> str:
    """Deterministic keyword-based reply used when Gemini is unavailable."""
    r    = _store.get(req.analysis_id, {}) if req.analysis_id else {}
    dis  = r.get("disease_en", "")
    ar   = r.get("disease_ar", "")
    sev  = r.get("severity", {}).get("level", "")

    # ── Smart fallback (when Gemini unavailable) — handles ANY question ─────
    msg   = req.message.lower().strip()
    scan  = f"**{dis}** ({ar})" if dis else "the scan"
    sev_l = (sev or "mild").lower()
    is_abn = bool(dis and dis != "No Finding")

    rules = [
        (["severity","mild","moderate","what does","mean","level"],
         f"**Severity Levels — What They Mean:**\n\n"
         f"- **Normal**: No significant findings. Routine follow-up.\n"
         f"- **Mild**: Minor changes. Not urgent — monitor clinically.\n"
         f"- **Moderate**: Clinically significant. Physician evaluation recommended.\n"
         f"- **Severe**: Requires prompt medical attention.\n\n"
         f"This scan: **{sev}** severity"
         + (f" for {scan}." if is_abn else " — no abnormality detected.")
         + "\n\n_Always confirm with a licensed radiologist._"),

        (["danger","serious","urgent","bad","worry","concern","risk","safe","harm"],
         (f"The scan detected {scan} with **{sev} severity**.\n\n"
          + ("⚠️ This warrants clinical evaluation — please see a physician promptly."
             if sev_l in ("moderate", "moderate to high", "intermediate") else
             "✅ This is a low-urgency finding. Routine follow-up with your doctor is appropriate.")
          + "\n\n_AI results are decision-support only. A radiologist must confirm._")
         if is_abn else
         "✅ The scan shows **no significant abnormality**. This is a reassuring result.\n\n"
         "_Routine check-ups with your physician are always advisable._"),

        (["cancer","malign","tumor","carcinoma","benign","oncolog"],
         f"**Important clarification:** The AI detected {scan} — this is **not** a cancer diagnosis.\n\n"
         "- Most incidental chest X-ray findings are **benign**, especially in younger patients.\n"
         "- Malignancy can only be confirmed via biopsy, CT, PET scan, or specialist evaluation.\n"
         "- This is an AI screening signal only — not a diagnostic finding.\n\n"
         "_Consult a pulmonologist or oncologist if you have clinical concerns._"),

        (["next","should i","what to do","step","action","follow","recommend","advice"],
         f"**Recommended Next Steps** (based on AI finding):\n\n"
         f"1. Share this report with your treating physician.\n"
         f"2. Do not self-diagnose — AI is screening-level only.\n"
         f"3. {'Consider follow-up CT or specialist referral given this finding.' if is_abn and sev_l == 'intermediate' else 'Routine clinical follow-up is appropriate.'}\n"
         f"4. Use the **Export PDF** button to bring the full report to your appointment.\n\n"
         "_Your doctor will determine if further workup is needed._"),

        (["heatmap","grad","cam","xai","explain","highlight","color","red","attention","hot"],
         "**Grad-CAM (Gradient-weighted Class Activation Mapping)**\n\n"
         "Visualizes which regions of the X-ray drove the AI's prediction:\n\n"
         "- 🔴 **Red / warm** → highest model attention\n"
         "- 🟡 **Yellow / orange** → moderate attention\n"
         "- 🔵 **Blue / cool** → low or no attention\n\n"
         f"For this scan, the heatmap highlights where the model found evidence of **{dis or 'the finding'}**.\n"
         "_It is an explainability tool — not a clinical measurement._"),

        (["accura","reliab","trust","precision","auc","perform","train","model"],
         "**LuminaRay AI — Model Specifications:**\n\n"
         "| Property | Value |\n|---|---|\n"
         "| Architecture | DenseNet-121 |\n"
         "| Classes | 14 chest pathologies |\n"
         "| Training set | 3,818 frontal X-rays |\n"
         "| Explainability | Grad-CAM++ (features.denseblock4) |\n\n"
         "_Decision-support tool only — assists, not replaces, a radiologist._"),

        (["pdf","report","download","export","save","print"],
         "Click the **Export PDF** button in the Clinical Report panel to download a full report "
         "with X-ray images, Grad-CAM heatmap, findings, and clinical impression."),

        (["hello","hi","hey","help","salam","marhaba","start","begin"],
         "Hello! I'm **LuminaRay Clinical Assistant**.\n\n"
         "I can help you understand X-ray findings, explain medical concepts, answer radiology "
         "questions, assist with clinical reports, and also answer general questions about science, "
         "technology, programming, education, and everyday topics.\n\n"
         + (f"📋 Current scan: {scan} · Severity: {sev}\n\n" if is_abn else "")
         + "What would you like to know?"),

        (["normal","fine","clear","nothing","no finding","clean"],
         "✅ **Normal result** — no significant cardiopulmonary abnormality detected.\n\n"
         "This is a reassuring finding. Routine follow-up as clinically appropriate.\n\n"
         "_AI results are screening-level. Your physician always has the final word._"),

        (["die","death","dying","fatal","survive","prognosis","life expectancy","terminal","kill","lethal"],
         ("**About prognosis and this finding:**\n\n"
          + (f"The AI detected **{dis}** — this is a radiographic finding, not a definitive diagnosis "
             f"or a prognosis.\n\n"
             "- A chest X-ray finding alone cannot predict outcomes.\n"
             "- Prognosis depends on many factors: the patient's age, overall health, "
             "clinical symptoms, and the full clinical picture.\n"
             "- Only a physician who has examined the patient can provide a meaningful prognosis.\n\n"
             "**Please consult a doctor.** They will explain what this finding means for this specific "
             "patient and what the appropriate next steps are.\n\n"
             "_AI findings are screening-level only — never use them to make clinical decisions alone._"
             if is_abn else
             "✅ This scan shows **no significant finding**. A normal chest X-ray is a reassuring result.\n\n"
             "For any concerns about a patient's health or prognosis, please consult a physician directly.\n\n"
             "_AI results are screening-level. Always confirm with a licensed medical professional._"
             )
         )),

        (["treatment","therapy","medication","medicine","drug","cure","manage","treat"],
         (f"**Treatment information for {dis}:**\n\n"
          "Treatment depends on the confirmed clinical diagnosis, severity, and the patient's "
          "overall condition — a radiographic finding alone is not sufficient to start treatment.\n\n"
          "General steps:\n"
          "1. Confirm the finding with a physician or specialist.\n"
          "2. The doctor may order additional tests (CT scan, blood work, etc.).\n"
          "3. A treatment plan will be tailored to the specific patient.\n\n"
          "_Never start or stop treatment based on an AI report alone._"
          if is_abn else
          "✅ No significant finding on this scan. No specific treatment is indicated based on this result.\n\n"
          "Consult your physician for routine health maintenance."
         )),
    ]

    for keywords, reply in rules:
        if any(w in msg for w in keywords):
            return reply

    # ── Generic fallback for anything not matched above ───────────────────────
    # Build a context-aware response rather than an error message
    if is_abn:
        ctx = (
            f"Based on the scan, the primary finding is **{dis}** "
            f"with **{sev}** risk level.\n\n"
            "For a full explanation of what this means, next steps, or any medical question, "
            "please ask me directly — I'm here to help."
        )
    else:
        ctx = (
            "No significant finding was detected on this scan.\n\n"
            "Feel free to ask me anything about radiology, medicine, or general topics."
        )

    return (
        f"I'm **LuminaRay AI** — your assistant for radiology, medicine, science, and any topic.\n\n"
        + ctx
    )


@app.post("/chat")
async def chat(req: ChatReq, user=Depends(require_auth)):
    """Non-streaming reply (kept for compatibility / clients without SSE)."""
    if HAS_GEMINI:
        try:
            return {"reply": _call_gemini(_build_chat_system(req), req.history, req.message)}
        except Exception as e:
            log.warning("[Gemini error] %s", e)
    return {"reply": _fallback_reply(req)}


@app.post("/chat/stream")
async def chat_stream(req: ChatReq, user=Depends(require_auth)):
    """Server-Sent Events stream of incremental reply chunks.

    Frames: {"delta": "..."} for text, {"done": true} at the end,
    {"error": "..."} if generation fails before any text is sent.
    """
    sys_inst = _build_chat_system(req)

    def _sse(obj: dict) -> str:
        return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"

    def _generate():
        if HAS_GEMINI:
            try:
                streamed = False
                for chunk in _stream_gemini(sys_inst, req.history, req.message):
                    streamed = True
                    yield _sse({"delta": chunk})
                if streamed:
                    yield _sse({"done": True})
                    return
            except Exception as e:
                log.warning("[Gemini stream error] %s", e)
        # ── Fallback: stream the deterministic reply word-by-word ──
        reply = _fallback_reply(req)
        buf = ""
        for tok in re.findall(r"\S+\s*", reply):
            buf += tok
            if len(buf) >= 6:
                yield _sse({"delta": buf})
                buf = ""
                time.sleep(0.012)
        if buf:
            yield _sse({"delta": buf})
        yield _sse({"done": True})

    return StreamingResponse(
        _generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
                 "Connection": "keep-alive"},
    )

# ════════════════════════════════════════════════════════════════════════════
# ════════════════════════════════════════════════════════════════════════════
# GET /history  |  GET /history/{uid}  |  DELETE /history/{uid}  |  GET /stats
# ════════════════════════════════════════════════════════════════════════════

@app.get("/history")
def get_history(limit: int = 100, offset: int = 0, user=Depends(require_auth)):
    """Return ONLY the authenticated user's own scan history."""
    try:
        return list_analyses(user_id=user["user_id"], limit=limit, offset=offset)
    except Exception as e:
        raise HTTPException(500, detail=f"Failed to load history: {e}")


@app.get("/stats")
def get_user_stats(user=Depends(require_auth)):
    """Dashboard statistics scoped to the authenticated user only."""
    try:
        return get_stats(user_id=user["user_id"])
    except Exception as e:
        raise HTTPException(500, detail=f"Failed to load stats: {e}")


@app.get("/history/{uid}")
def get_history_item(uid: str, user=Depends(require_auth)):
    uid_int = user["user_id"]

    # Fast path: in-memory cache — still verify ownership
    cached = _store.get(uid)
    if cached is not None:
        if cached.get("user_id") != uid_int:
            raise HTTPException(403, detail="Access denied.")
        return cached

    # DB path — load_analysis enforces ownership via WHERE user_id = ?
    row = load_analysis(uid, user_id=uid_int)
    if row is None:
        # Return 403 (not 404) — don't reveal whether the scan exists at all
        raise HTTPException(403, detail="Access denied or record not found.")
    return row


@app.delete("/history/{uid}", status_code=200)
def delete_history_item(uid: str, user=Depends(require_auth)):
    uid_int = user["user_id"]

    # Ownership-checked delete — only removes the row if user_id matches
    deleted = delete_analysis(uid, user_id=uid_int)
    if deleted:
        _store.pop(uid, None)
        return {"deleted": uid}

    # Could be not found OR belong to someone else — same response either way
    raise HTTPException(403, detail="Access denied or record not found.")


# ════════════════════════════════════════════════════════════════════════════
# GET /report/{uid}  — PDF generation
# ════════════════════════════════════════════════════════════════════════════
@app.get("/report/{uid}")
def generate_pdf(uid: str, user=Depends(require_auth)):
    if not HAS_REPORTLAB:
        raise HTTPException(501, "reportlab not installed — run: pip install reportlab")

    uid_int = user["user_id"]

    # Check in-memory cache first — enforce ownership
    cached = _store.get(uid)
    if cached is not None:
        if cached.get("user_id") != uid_int:
            raise HTTPException(403, detail="Access denied.")
        r = cached
    else:
        # DB path — load_analysis enforces ownership via WHERE user_id = ?
        r = load_analysis(uid, user_id=uid_int)
        if not r:
            raise HTTPException(403, detail="Access denied or record not found.")

    pdf_path   = EXPORTS_DIR / f"LuminaRay_{uid[:8]}.pdf"
    pat        = r.get("patient", {})
    age        = pat.get("age", "N/A")
    gender     = pat.get("gender", "N/A")
    disease    = r.get("disease_en", "No Finding")
    disease_ar = r.get("disease_ar", "")
    confidence = r.get("confidence", r.get("raw_confidence", 0))
    risk       = r.get("severity", {}).get("level", "Routine")
    narrative  = r.get("narrative", "")
    probs      = [p / 100 for p in r.get("probs", [0]*14)]  # back to 0-1 range
    is_normal  = (disease == "No Finding")
    now        = datetime.now()
    report_id  = uid[:8].upper()

    # ── Color palette ───────────────────────────────────────────────────────
    C_BRAND   = colors.HexColor("#0ea5e9")
    C_DARK    = colors.HexColor("#0f172a")
    C_MED     = colors.HexColor("#334155")
    C_GRAY    = colors.HexColor("#64748b")
    C_LIGHT   = colors.HexColor("#94a3b8")
    C_BORDER  = colors.HexColor("#cbd5e1")
    C_BG_HEAD = colors.HexColor("#f8fafc")
    C_BG_ALT  = colors.HexColor("#f1f5f9")
    C_WHITE   = colors.white
    C_GREEN   = colors.HexColor("#059669")
    C_AMBER   = colors.HexColor("#d97706")
    C_BLUE    = colors.HexColor("#2563eb")

    _risk_palette = {
        "Routine":          (C_BLUE,                       "#2563eb",
                             "Routine — No Acute Cardiopulmonary Findings"),
        "Low":              (C_GREEN,                      "#059669",
                             "Low — Incidental Finding; Routine Follow-Up"),
        "Moderate":         (C_AMBER,                      "#d97706",
                             "Moderate — Specialist Review Within 1–2 Weeks"),
        "Moderate to High": (colors.HexColor("#ea580c"),   "#ea580c",
                             "Moderate to High — Prompt Review Within 24–48 Hours"),
        "High":             (colors.HexColor("#dc2626"),   "#dc2626",
                             "High — Urgent: Same-Day Physician Assessment Required"),
        "Critical":         (colors.HexColor("#7f1d1d"),   "#7f1d1d",
                             "CRITICAL — Immediately Life-Threatening: Emergency Care Now"),
    }
    risk_color, risk_hex, risk_label = _risk_palette.get(risk, _risk_palette["Low"])

    # ── Page setup ──────────────────────────────────────────────────────────
    doc = SimpleDocTemplate(
        str(pdf_path), pagesize=A4,
        topMargin=1.5*cm, bottomMargin=2.5*cm,  # extra bottom for footer
        leftMargin=2*cm,  rightMargin=2*cm,
    )
    PAGE_W = A4[0] - 4*cm   # usable width ≈ 17.1 cm

    # ── Professional page footer (page number + report ID + timestamp) ─────
    def _pdf_footer(canvas_obj, doc_obj):
        canvas_obj.saveState()
        footer_y = 1.6 * cm
        # Separator line
        canvas_obj.setStrokeColor(colors.HexColor("#e2e8f0"))
        canvas_obj.setLineWidth(0.5)
        canvas_obj.line(2*cm, footer_y + 0.35*cm, A4[0] - 2*cm, footer_y + 0.35*cm)
        # Left: branding
        canvas_obj.setFont("Helvetica", 6.5)
        canvas_obj.setFillColor(colors.HexColor("#94a3b8"))
        canvas_obj.drawString(
            2*cm, footer_y,
            f"LuminaRay AI  ·  Preliminary AI-Generated Report  ·  ID: {report_id}"
        )
        # Centre: disclaimer snippet
        canvas_obj.drawCentredString(
            A4[0] / 2, footer_y,
            "Not verified by a licensed radiologist — for decision support only"
        )
        # Right: page number
        canvas_obj.drawRightString(
            A4[0] - 2*cm, footer_y,
            f"Page {doc_obj.page}"
        )
        canvas_obj.restoreState()

    # ── Style factory ───────────────────────────────────────────────────────
    _ss = getSampleStyleSheet()
    def St(name, **kw):
        return ParagraphStyle(name, parent=_ss["Normal"], **kw)

    sTitle   = St("sTitle",   fontSize=22, fontName="Helvetica-Bold",
                  textColor=C_BRAND,  alignment=TA_CENTER, leading=26, spaceAfter=2)
    sSub     = St("sSub",     fontSize=10, fontName="Helvetica",
                  textColor=C_GRAY,   alignment=TA_CENTER, leading=14, spaceAfter=2)
    sMeta    = St("sMeta",    fontSize=8,  fontName="Helvetica",
                  textColor=C_LIGHT,  alignment=TA_CENTER, leading=11, spaceAfter=8)
    sSecHd   = St("sSecHd",  fontSize=8.5,fontName="Helvetica-Bold",
                  textColor=C_BRAND,  spaceBefore=10, spaceAfter=5, leading=12)
    sLabel   = St("sLabel",  fontSize=9,  fontName="Helvetica-Bold",
                  textColor=C_MED,    leading=13)
    sVal     = St("sVal",    fontSize=9,  fontName="Helvetica",
                  textColor=C_DARK,   leading=13)
    # Arabic value cell: Unicode Arabic font + right alignment (RTL). The text is
    # shaped + bidi-reordered by _pdf_arabic() before it reaches this style.
    sValAr   = St("sValAr",  fontSize=11, fontName=_PDF_ARABIC_FONT,
                  textColor=C_DARK,   alignment=TA_RIGHT, leading=16)
    sBody    = St("sBody",   fontSize=9,  fontName="Helvetica",
                  textColor=C_DARK,   leading=14, spaceAfter=4)
    sBullet  = St("sBullet", fontSize=8.5,fontName="Helvetica",
                  textColor=C_MED,    leading=13, leftIndent=10, spaceAfter=3)
    sSubHd   = St("sSubHd",  fontSize=8.5,fontName="Helvetica-Bold",
                  textColor=C_GRAY,   leading=12, spaceBefore=5, spaceAfter=2)
    sCaption = St("sCaption",fontSize=7.5,fontName="Helvetica",
                  textColor=C_LIGHT,  alignment=TA_CENTER, leading=10, spaceAfter=4)
    sRisk    = St("sRisk",   fontSize=11, fontName="Helvetica-Bold",
                  textColor=risk_color, leading=14, spaceAfter=3)
    sDisc    = St("sDisc",   fontSize=7.5,fontName="Helvetica",
                  textColor=C_LIGHT,  leading=11, spaceAfter=2)

    def hr(thick=0.5, clr=C_BORDER):
        return HRFlowable(width="100%", thickness=thick, color=clr,
                          spaceAfter=4, spaceBefore=2)

    def section_header(title):
        return [hr(), Paragraph(title, sSecHd)]

    # ── Helper: parse a section from narrative ──────────────────────────────
    def get_section(name):
        m = re.search(
            rf'{re.escape(name)}\s*\n[─\-]{{5,}}\n(.*?)(?=\n\s{{2,}}[A-Z][A-Z &/]+\s*\n[─\-]{{5,}}|[┌└─]{{4,}}|\Z)',
            narrative, re.DOTALL
        )
        return m.group(1).strip() if m else ""

    def section_bullets(text):
        """Convert section text into bullet Paragraphs."""
        items = []
        current_subhead = None
        for line in text.split('\n'):
            s = line.strip()
            if not s:
                continue
            # Sub-heading detection: short, no numbers, not starting with (1)
            if (len(s) < 45 and not s.startswith('(')
                    and not any(c in s for c in '.,%')
                    and s == s.title()):
                current_subhead = s
                items.append(Paragraph(s, sSubHd))
            else:
                # Clean numbered prefixes like "(1)", "(2)"
                clean = re.sub(r'^\(\d+\)\s*', '', s)
                items.append(Paragraph(f"• {clean}", sBullet))
        return items

    # ── Helper: decode base64 image ─────────────────────────────────────────
    def b64_to_img(b64str, w_cm, h_cm):
        _, raw = b64str.split(",", 1)
        return RLImage(io.BytesIO(base64.b64decode(raw)),
                       width=w_cm*cm, height=h_cm*cm)

    # ════════════════════════════════════════════════════════════════════════
    # BUILD STORY
    # ════════════════════════════════════════════════════════════════════════
    story = []

    # ── 1. Header (brand logo + wordmark) ────────────────────────────────────
    try:
        from reportlab.graphics.shapes import Drawing, Rect, Circle, Line
        _lsz = 26
        _logo = Drawing(_lsz, _lsz)
        _logo.add(Rect(0, 0, _lsz, _lsz, rx=8, ry=8,
                       fillColor=colors.HexColor("#4F5BFF"), strokeColor=None))
        _lcx, _lcy = _lsz * 0.46, _lsz * 0.46
        _logo.add(Circle(_lcx, _lcy, _lsz * 0.25, fillColor=None,
                         strokeColor=colors.white, strokeWidth=1.8))
        _logo.add(Circle(_lcx, _lcy, _lsz * 0.085, fillColor=colors.white,
                         strokeColor=None))
        for _r in [(0.60, 0.60, 0.84, 0.84), (0.68, 0.50, 0.90, 0.56),
                   (0.52, 0.68, 0.58, 0.90)]:
            _logo.add(Line(_lsz*_r[0], _lsz*_r[1], _lsz*_r[2], _lsz*_r[3],
                           strokeColor=colors.white, strokeWidth=1.6))
        _first = Table(
            [[_logo, Paragraph("LuminaRay <font color='#6D5BFF'>AI</font>", sTitle)]],
            colWidths=[1.3 * cm, PAGE_W - 1.3 * cm],   # explicit widths: nested tables cannot resolve a None/flex column
            style=TableStyle([
                ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING",  (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (0, 0), 8),
                ("RIGHTPADDING", (1, 0), (1, 0), 0),
                ("TOPPADDING",   (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING",(0, 0), (-1, -1), 0),
            ]))
    except Exception:
        _first = Paragraph("LuminaRay AI", sTitle)
    hdr_inner = [
        [_first],
        [Paragraph("Radiology Report — AI Decision Support", sSub)],
        [Paragraph(
            f"Generated: {now.strftime('%B %d, %Y')} at {now.strftime('%H:%M')}  &nbsp;|&nbsp;  "
            f"Report ID: {report_id}  &nbsp;|&nbsp;  "
            f"Status: <font color='#d97706'><b>Preliminary — Unverified</b></font>",
            sMeta
        )],
    ]
    hdr_table = Table(hdr_inner, colWidths=[PAGE_W],
        style=TableStyle([
            ("BACKGROUND",    (0,0),(-1,-1), colors.HexColor("#f0f9ff")),
            ("TOPPADDING",    (0,0),(-1,-1), 10),
            ("BOTTOMPADDING", (0,0),(-1,-1), 6),
            ("LEFTPADDING",   (0,0),(-1,-1), 0),
            ("RIGHTPADDING",  (0,0),(-1,-1), 0),
            ("BOX",           (0,0),(-1,-1), 1.5, C_BRAND),
        ]))
    story += [hdr_table, Spacer(1, 0.4*cm)]

    # ── 2. Patient & Study Information ──────────────────────────────────────
    story += section_header("PATIENT & STUDY INFORMATION")

    info_rows = [
        ("Sex",            gender),
        ("Age",            age),
        ("Date of Study",  now.strftime("%B %d, %Y")),
        ("Modality",       "Chest Radiograph (PA / AP Projection)"),
        ("AI Model",       "DenseNet-121 — 14-Class Multi-Label Classifier"),
        ("Explainability", "Grad-CAM++ on features.denseblock4 (Final Dense Block)"),
        ("Comparison",     "No prior imaging available for comparison"),
        ("Report Status",  "Preliminary — AI-Generated, Awaiting Radiologist Review"),
    ]
    info_table = Table(
        [[Paragraph(lbl, sLabel), Paragraph(val, sVal)] for lbl, val in info_rows],
        colWidths=[4.2*cm, PAGE_W - 4.2*cm],
        style=TableStyle([
            ("FONTSIZE",      (0,0),(-1,-1), 9),
            ("ROWBACKGROUNDS",(0,0),(-1,-1), [C_WHITE, C_BG_HEAD]),
            ("TOPPADDING",    (0,0),(-1,-1), 5),
            ("BOTTOMPADDING", (0,0),(-1,-1), 5),
            ("LEFTPADDING",   (0,0),(-1,-1), 8),
            ("RIGHTPADDING",  (0,0),(-1,-1), 8),
            ("GRID",          (0,0),(-1,-1), 0.4, C_BORDER),
            ("BACKGROUND",    (0,0),(0,-1), C_BG_ALT),
        ]))
    story.append(info_table)

    # ── 3. Primary Diagnosis ─────────────────────────────────────────────────
    story += section_header("PRIMARY DIAGNOSIS")

    # Arabic rendering: use registered Arabic-capable font + reshaper/bidi if available.
    # Falls back to Latin transliteration when neither font nor reshaper is installed.
    _ar_latin_fallback = {
        "Atelectasis":        "Inkhimas al-ri'ah (انخماص الرئة)",
        "Cardiomegaly":       "Tadakhkhum al-qalb (تضخم القلب)",
        "Effusion":           "Al-insibab al-janbi (الانصباب الجنبي)",
        "Infiltration":       "Irtishah ri'awi (ارتشاح رئوي)",
        "Mass":               "Kutlah ri'awiyyah (كتلة رئوية)",
        "Nodule":             "'Uqaydah ri'awiyyah (عقيدة رئوية)",
        "Pneumonia":          "Iltihab ri'awi (التهاب رئوي)",
        "Pneumothorax":       "Istirwah al-sadr (استرواح الصدر)",
        "Consolidation":      "Takathuf ri'awi (تكثف رئوي)",
        "Edema":              "Wadhimah ri'awiyyah (وذمة رئوية)",
        "Emphysema":          "Intifakh al-ri'ah (انتفاخ الرئة)",
        "Fibrosis":           "Talyuf ri'awi (تليف رئوي)",
        "Pleural Thickening": "Sama'kat ghisha' al-janb (سماكة غشاء الجنب)",
        "Hernia":             "Fatq hijabi (فتق حجابي)",
        "No Finding":         "La tujad nata'ij (لا توجد نتائج مرضية)",
    }

    if HAS_ARABIC and _PDF_ARABIC_FONT != "Helvetica":
        # Proper Arabic: shape (connect letters) + bidi reorder, render right-aligned (RTL).
        ar_cell = Paragraph(_pdf_arabic(disease_ar), sValAr)
    else:
        # Fallback only if shaping libs / Arabic font are unavailable: Latin transliteration.
        ar_cell = Paragraph(_ar_latin_fallback.get(disease, disease_ar), sVal)

    # Confidence tier label for diagnosis row
    _ctier = _confidence_tier(probs[DISEASES.index(disease)] if disease in DISEASES else 1.0)
    _ctier_labels = {
        "high":       f'<font color="#059669"><b>High confidence ({confidence}%)</b></font>',
        "moderate":   f'<font color="#d97706"><b>Moderate confidence ({confidence}%)</b></font>',
        "borderline": f'<font color="#ea580c"><b>Borderline ({confidence}%) — treat with caution</b></font>',
    }
    conf_label = _ctier_labels.get(_ctier, f"{confidence}%")

    # Build diagnosis table with proper cell objects (not plain strings for Arabic row)
    diag_data = [
        [Paragraph("Finding",        sLabel), Paragraph(f"<b>{disease}</b>", sVal)],
        [Paragraph("Arabic Name",    sLabel), ar_cell],
        [Paragraph("Confidence",     sLabel), Paragraph(conf_label, sVal)],
        [Paragraph("Risk Level",     sLabel),
         Paragraph(f'<font color="{risk_hex}"><b>{risk_label}</b></font>', sVal)],
    ]
    diag_table = Table(
        diag_data,
        colWidths=[4.2*cm, PAGE_W - 4.2*cm],
        style=TableStyle([
            ("FONTSIZE",      (0,0),(-1,-1), 9),
            ("ROWBACKGROUNDS",(0,0),(-1,-1), [C_WHITE, C_BG_HEAD, C_WHITE, C_BG_HEAD]),
            ("TOPPADDING",    (0,0),(-1,-1), 6),
            ("BOTTOMPADDING", (0,0),(-1,-1), 6),
            ("LEFTPADDING",   (0,0),(-1,-1), 8),
            ("RIGHTPADDING",  (0,0),(-1,-1), 8),
            ("GRID",          (0,0),(-1,-1), 0.4, C_BORDER),
            ("BACKGROUND",    (0,0),(0,-1), C_BG_ALT),
        ]))
    story.append(diag_table)

    # ── 4. Imaging (three-panel: original / heatmap / overlay) ──────────────
    story += section_header("IMAGING")
    try:
        gap   = 0.4 * cm
        img_w = (PAGE_W - 2 * gap) / 3

        orig  = b64_to_img(r["original"],                          img_w / cm, img_w / cm)
        heat  = b64_to_img(r["heatmap"],                           img_w / cm, img_w / cm)
        over  = b64_to_img(r.get("overlay") or r["heatmap"],       img_w / cm, img_w / cm)

        img_tbl = Table(
            [[orig, Spacer(gap, 1), heat, Spacer(gap, 1), over]],
            colWidths=[img_w, gap, img_w, gap, img_w],
            style=TableStyle([
                ("ALIGN",         (0,0),(-1,-1), "CENTER"),
                ("VALIGN",        (0,0),(-1,-1), "MIDDLE"),
                ("TOPPADDING",    (0,0),(-1,-1), 4),
                ("BOTTOMPADDING", (0,0),(-1,-1), 4),
                ("LEFTPADDING",   (0,0),(-1,-1), 0),
                ("RIGHTPADDING",  (0,0),(-1,-1), 0),
                ("BOX",           (0,0),(0,0), 0.5, C_BORDER),
                ("BOX",           (2,0),(2,0), 0.5, C_BORDER),
                ("BOX",           (4,0),(4,0), 0.5, C_BORDER),
            ]))
        cap_tbl = Table(
            [[Paragraph("Original Chest X-Ray", sCaption),
              "",
              Paragraph("Grad-CAM Attention Heatmap", sCaption),
              "",
              Paragraph("Localization Overlay", sCaption)]],
            colWidths=[img_w, gap, img_w, gap, img_w],
            style=TableStyle([
                # default cell padding (6pt) exceeds the narrow gap columns → negative
                # availWidth at build time; force 0 like img_tbl above.
                ("ALIGN",         (0,0),(-1,-1), "CENTER"),
                ("VALIGN",        (0,0),(-1,-1), "TOP"),
                ("TOPPADDING",    (0,0),(-1,-1), 2),
                ("BOTTOMPADDING", (0,0),(-1,-1), 0),
                ("LEFTPADDING",   (0,0),(-1,-1), 0),
                ("RIGHTPADDING",  (0,0),(-1,-1), 0),
            ]))

        story += [img_tbl, cap_tbl, Spacer(1, 0.2*cm)]
    except Exception as e:
        print(f"[PDF image error] {e}")
        story.append(Paragraph("Images unavailable.", sBody))

    # ── 5. Findings ──────────────────────────────────────────────────────────
    story += section_header("FINDINGS")
    if is_normal:
        story.append(Paragraph(
            "The chest radiograph appears within normal limits. No focal consolidation, "
            "pleural effusion, pneumothorax, or significant cardiomediastinal abnormality "
            "is identified on this study.", sBody))
    else:
        findings_text = get_section("FINDINGS")
        if findings_text:
            story += section_bullets(findings_text)
        else:
            story.append(Paragraph("See full narrative report below.", sBody))

    # ── 6. Impression ────────────────────────────────────────────────────────
    story += section_header("IMPRESSION")
    imp_text = get_section("IMPRESSION")
    if imp_text:
        for line in imp_text.split('\n'):
            s = line.strip().lstrip('•').strip()
            if s:
                story.append(Paragraph(f"• {s}", sBullet))
    else:
        if is_normal:
            story.append(Paragraph(
                "• No acute cardiopulmonary abnormality is identified on this AI-assisted study.", sBullet))
            story.append(Paragraph(
                "• A normal result does not exclude pathology — clinical correlation is essential.", sBullet))
        else:
            story.append(Paragraph(
                f"• Radiographic features raise the possibility of {disease}. "
                "Clinical correlation and radiologist review are recommended.", sBullet))

    # ── 7. Risk Level ────────────────────────────────────────────────────────
    story += section_header("RISK LEVEL")
    story.append(Paragraph(risk_label, sRisk))
    risk_reason = r.get("severity", {}).get("reason", "")
    if risk_reason:
        story.append(Paragraph(risk_reason, sBody))

    # ── 8. Recommendations ───────────────────────────────────────────────────
    story += section_header("RECOMMENDATIONS")
    rec_text = get_section("RECOMMENDATIONS")
    if rec_text:
        for sent in re.split(r'(?<=[.!?])\s+', rec_text.replace('\n', ' ')):
            sent = sent.strip()
            if sent:
                story.append(Paragraph(f"• {sent}", sBullet))
    else:
        story.append(Paragraph(
            "• No immediate radiological follow-up required unless clinically indicated.\n"
            "• Routine clinical review as per the treating physician's judgement.", sBullet))

    # ── 9. Disclaimer ────────────────────────────────────────────────────────
    story += [Spacer(1, 0.3*cm), hr(thick=1, clr=C_BRAND), Spacer(1, 0.15*cm)]
    story.append(Paragraph("DISCLAIMER", sSecHd))
    disc_lines = [
        "This report has been generated by an AI decision-support system and has NOT been "
        "reviewed or verified by a licensed radiologist or physician.",
        "A normal or negative result does NOT exclude pathology. Plain chest radiography has "
        "known sensitivity and specificity limitations.",
        "This report must not be used as the sole basis for any clinical decision.",
        "All findings require confirmation by a qualified medical professional.",
        "Do not use this result to defer or delay appropriate medical care.",
        "In case of clinical urgency, seek immediate physician evaluation.",
        "LuminaRay AI is a research-grade decision-support tool intended to assist — "
        "not replace — the clinical judgement of a licensed radiologist.",
    ]
    for line in disc_lines:
        story.append(Paragraph(f"• {line}", sDisc))

    # ── Build (with page footer on every page) ───────────────────────────────
    log.info("[PDF] build start uid=%s user=%s finding=%s flowables=%d",
             uid[:8], uid_int, disease, len(story))
    try:
        doc.build(story, onFirstPage=_pdf_footer, onLaterPages=_pdf_footer)
    except Exception as exc:
        log.exception("[PDF] generation FAILED uid=%s: %s", uid[:8], exc)
        raise HTTPException(
            status_code=500,
            detail=f"PDF generation failed: {type(exc).__name__}: {exc}",
        )

    size = pdf_path.stat().st_size if pdf_path.exists() else 0
    log.info("[PDF] build success uid=%s size=%d bytes path=%s", uid[:8], size, pdf_path.name)
    if size == 0:
        raise HTTPException(500, detail="PDF generation produced an empty file.")

    safe_name = re.sub(r'[^A-Za-z0-9_]', '_', disease)
    return FileResponse(
        str(pdf_path), media_type="application/pdf",
        filename=f"LuminaRay_{safe_name}_{report_id}.pdf"
    )

# Mount frontend static files at root AFTER all API routes so API routes take priority
if FRONTEND.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND), html=True), name="frontend")

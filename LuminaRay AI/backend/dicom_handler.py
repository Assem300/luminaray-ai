"""
LuminaRay AI — DICOM Support Module

Converts DICOM (.dcm) files to PIL RGB images suitable for model inference.
Handles the full range of chest X-ray DICOM characteristics:
  - MONOCHROME1 photometric inversion (bone = dark, must be flipped)
  - 8-bit, 12-bit, and 16-bit pixel representations
  - VOI LUT windowing (window centre + width tags)
  - Auto-normalisation fallback when windowing tags are absent
  - Compressed transfer syntaxes (best-effort via pydicom pixel handler)
"""

import io
import logging
from typing import Optional

import numpy as np
from fastapi import HTTPException
from PIL import Image

log = logging.getLogger(__name__)

# Human-readable view labels
_VIEW_LABELS = {
    "PA":  "Posterior-Anterior (PA)",
    "AP":  "Anterior-Posterior (AP) — Portable / Supine",
    "LAT": "Lateral",
    "LL":  "Left Lateral",
    "RL":  "Right Lateral",
}

# AP views are typically portable/ICU — lower quality expected
_AP_VIEWS = {"AP", "SUPINE", "SITTING", "PORTABLE"}


def load_dicom(raw_bytes: bytes) -> tuple[Image.Image, dict]:
    """
    Parse raw DICOM bytes → (PIL RGB Image, metadata dict).

    Raises HTTPException(501) if pydicom is not installed.
    Raises HTTPException(400) on invalid or unreadable DICOM data.
    """
    try:
        import pydicom
    except ImportError:
        raise HTTPException(
            501,
            detail=(
                "pydicom is not installed. "
                "Run: pip install pydicom  (and optionally: pip install pylibjpeg)"
            ),
        )

    # ── Parse DICOM ───────────────────────────────────────────────────────────
    try:
        ds = pydicom.dcmread(io.BytesIO(raw_bytes), force=True)
    except Exception as exc:
        raise HTTPException(400, detail=f"Cannot read DICOM file: {exc}")

    # ── Extract pixel array ───────────────────────────────────────────────────
    try:
        arr = ds.pixel_array.astype(np.float32)
    except Exception as exc:
        raise HTTPException(
            400,
            detail=(
                f"Cannot decode DICOM pixel data: {exc}. "
                "Install pylibjpeg for JPEG-compressed DICOM support: "
                "pip install pylibjpeg pylibjpeg-libjpeg"
            ),
        )

    # ── Photometric interpretation (MONOCHROME1 = inverted) ──────────────────
    pi = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).strip().upper()
    if pi == "MONOCHROME1":
        arr = arr.max() - arr  # flip so that bone = white (standard radiograph appearance)
        log.debug("[DICOM] MONOCHROME1 inversion applied")

    # ── VOI LUT windowing ─────────────────────────────────────────────────────
    wc = getattr(ds, "WindowCenter", None)
    ww = getattr(ds, "WindowWidth", None)

    if wc is not None and ww is not None:
        # Tags may be multi-valued sequences; take first value
        wc = float(wc[0] if hasattr(wc, "__iter__") and not isinstance(wc, str) else wc)
        ww = float(ww[0] if hasattr(ww, "__iter__") and not isinstance(ww, str) else ww)
        lo = wc - ww / 2.0
        hi = wc + ww / 2.0
        arr = np.clip(arr, lo, hi)
        arr = (arr - lo) / max(ww, 1.0) * 255.0
        log.debug("[DICOM] VOI windowing applied: WC=%.0f WW=%.0f", wc, ww)
    else:
        mn, mx = arr.min(), arr.max()
        if mx > mn:
            arr = (arr - mn) / (mx - mn) * 255.0
        log.debug("[DICOM] Auto-normalisation applied (no window tags)")

    arr = np.clip(arr, 0, 255).astype(np.uint8)

    # ── Convert to PIL RGB ────────────────────────────────────────────────────
    if arr.ndim == 2:
        pil = Image.fromarray(arr, mode="L").convert("RGB")
    elif arr.ndim == 3 and arr.shape[2] in (1, 3, 4):
        pil = Image.fromarray(arr).convert("RGB")
    else:
        raise HTTPException(
            400, detail=f"Unsupported DICOM pixel array shape: {arr.shape}"
        )

    # ── Metadata extraction ───────────────────────────────────────────────────
    def _tag(attr: str, default: str = "") -> str:
        val = getattr(ds, attr, default)
        if val is None:
            return default
        if hasattr(val, "__iter__") and not isinstance(val, str):
            try:
                val = val[0]
            except (IndexError, TypeError):
                return default
        return str(val).strip()

    view_raw  = _tag("ViewPosition", "").upper()
    view_label = _VIEW_LABELS.get(view_raw, view_raw or "Unknown")
    is_ap     = any(v in view_raw for v in _AP_VIEWS)

    meta = {
        "modality":       _tag("Modality", "CR"),
        "view_position":  view_label,
        "view_raw":       view_raw,
        "is_portable_ap": is_ap,
        "study_date":     _tag("StudyDate", ""),
        "series_desc":    _tag("SeriesDescription", ""),
        "manufacturer":   _tag("Manufacturer", ""),
        "rows":           int(getattr(ds, "Rows", 0)),
        "cols":           int(getattr(ds, "Columns", 0)),
        "bits_allocated": int(getattr(ds, "BitsAllocated", 8)),
        "photometric":    pi,
        "has_windowing":  wc is not None,
    }

    if is_ap:
        log.info("[DICOM] AP/portable view detected — quality may be limited")

    log.info(
        "[DICOM] Loaded %d×%d px | %s | view=%s | %s",
        meta["rows"], meta["cols"],
        meta["modality"], view_raw or "?",
        meta["photometric"],
    )
    return pil, meta


def dicom_quality_note(meta: dict) -> Optional[str]:
    """Return a quality note string for AP/portable views, or None for PA."""
    if meta.get("is_portable_ap"):
        return (
            "AP/Portable projection detected (DICOM tag). Portable AP radiographs have "
            "inherently lower diagnostic quality than standard PA projections — "
            "cardiothoracic ratio and mediastinal width cannot be reliably assessed."
        )
    return None

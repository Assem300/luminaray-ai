"""
LuminaRay AI — X-Ray Quality Assessment Module

OpenCV-based heuristic pipeline that evaluates chest radiograph quality before
model inference. Poor-quality images receive quality warnings in the report and
a confidence_modifier that scales displayed confidence downward.

Heuristics applied:
  1. Resolution gate         — pixel dimensions
  2. Exposure assessment     — mean brightness + dynamic range
  3. Sharpness / blur        — Laplacian variance
  4. Rotation                — bilateral lung-field symmetry
  5. Inspiratory effort      — fraction of lung-dark rows

Returns QualityReport with per-dimension grades and an overall quality score.
"""

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

log = logging.getLogger(__name__)


@dataclass
class QualityReport:
    exposure:             str   = "Unknown"
    rotation:             str   = "Unknown"
    inspiration:          str   = "Unknown"
    sharpness:            str   = "Unknown"
    resolution:           str   = "Unknown"
    overall:              str   = "Unknown"
    score:                float = 1.0   # 0.0 (worst) → 1.0 (best)
    confidence_modifier:  float = 1.0   # applied to displayed confidence
    warnings:             list  = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "exposure":            self.exposure,
            "rotation":            self.rotation,
            "inspiration":         self.inspiration,
            "sharpness":           self.sharpness,
            "resolution":          self.resolution,
            "overall":             self.overall,
            "score":               self.score,
            "confidence_modifier": self.confidence_modifier,
            "warnings":            self.warnings,
        }


def assess_xray_quality(pil_img: Image.Image) -> QualityReport:
    """
    Assess chest X-ray quality using OpenCV heuristics.

    Designed for standard PA/AP chest radiographs. All thresholds are
    empirically tuned for 8-bit JPEG/PNG inputs and fail gracefully for
    unusual inputs. Execution time: < 50 ms on CPU for a 512×512 image.
    """
    rpt = QualityReport()
    penalties = 0.0

    gray = np.array(pil_img.convert("L"), dtype=np.float32)
    h, w = gray.shape

    # ── 1. Resolution ──────────────────────────────────────────────────────
    min_dim = min(h, w)
    if min_dim < 224:
        rpt.resolution = "Very low (< 224 px)"
        rpt.warnings.append("Image resolution is below model input size — findings are unreliable")
        penalties += 0.40
    elif min_dim < 512:
        rpt.resolution = "Low (< 512 px)"
        rpt.warnings.append("Low resolution — subtle findings may be missed")
        penalties += 0.15
    elif min_dim < 1024:
        rpt.resolution = "Standard"
    else:
        rpt.resolution = "High"

    # ── 2. Exposure ────────────────────────────────────────────────────────
    mean_v = float(gray.mean())
    p5     = float(np.percentile(gray, 5))
    p95    = float(np.percentile(gray, 95))
    dyn    = p95 - p5

    if mean_v < 35:
        rpt.exposure = "Severely underexposed"
        rpt.warnings.append("Severely underexposed — pulmonary markings may be invisible")
        penalties += 0.40
    elif mean_v < 70:
        rpt.exposure = "Underexposed"
        rpt.warnings.append("Underexposed — dark areas may conceal pathology")
        penalties += 0.22
    elif mean_v > 220:
        rpt.exposure = "Overexposed (washout)"
        rpt.warnings.append("Overexposed — bright washout may obscure pulmonary detail")
        penalties += 0.22
    elif mean_v > 190:
        rpt.exposure = "Slightly overexposed"
        rpt.warnings.append("Slightly overexposed — fine pulmonary detail may be reduced")
        penalties += 0.08
    elif dyn < 30:
        rpt.exposure = "Low contrast"
        rpt.warnings.append("Low contrast — may reduce AI detection sensitivity")
        penalties += 0.12
    else:
        rpt.exposure = "Acceptable"

    # ── 3. Sharpness (Laplacian variance) ──────────────────────────────────
    # Downsample to 512×512 for consistent measurement across resolutions
    work = cv2.resize(gray.astype(np.uint8), (512, 512))
    lap_var = float(cv2.Laplacian(work, cv2.CV_64F).var())

    if lap_var < 30:
        rpt.sharpness = "Blurred (motion artifact likely)"
        rpt.warnings.append("Motion blur detected — edge sharpness compromised")
        penalties += 0.28
    elif lap_var < 100:
        rpt.sharpness = "Slightly blurred"
        rpt.warnings.append("Slightly reduced sharpness — subtle nodules may be missed")
        penalties += 0.10
    elif lap_var < 400:
        rpt.sharpness = "Acceptable"
    else:
        rpt.sharpness = "Sharp"

    # ── 4. Rotation (bilateral symmetry of mid-lung zone) ──────────────────
    # Crop centre third vertically (where lung fields are most symmetric in PA)
    t = h // 3
    zone = gray[t: 2 * t, :]
    half = w // 2
    left  = zone[:, :half].mean(axis=1)
    right = zone[:, half:].mean(axis=1)[::-1]
    n     = min(len(left), len(right))
    asym  = float(np.abs(left[:n] - right[:n]).mean())

    if asym > 32:
        rpt.rotation = "Moderate to severe"
        rpt.warnings.append(
            "Significant rotation detected — cardiac silhouette and mediastinal width "
            "measurements are unreliable"
        )
        penalties += 0.25
    elif asym > 15:
        rpt.rotation = "Mild"
        rpt.warnings.append("Mild rotation — minor effect on mediastinal assessment")
        penalties += 0.08
    else:
        rpt.rotation = "Minimal / None detected"

    # ── 5. Inspiratory effort (lung-dark row fraction) ──────────────────────
    # Chest X-rays show lung fields as relatively dark regions
    thresh     = float(np.percentile(gray, 55))
    dark_mask  = (gray < thresh).astype(np.uint8)
    row_counts = dark_mask.sum(axis=1)
    lung_frac  = float((row_counts > w * 0.08).sum()) / h

    if lung_frac < 0.30:
        rpt.inspiration = "Poor (inadequate — lung bases not visible)"
        rpt.warnings.append(
            "Poor inspiratory effort — lung bases likely excluded; "
            "lower-zone pathology (effusion, consolidation) may be missed"
        )
        penalties += 0.25
    elif lung_frac < 0.45:
        rpt.inspiration = "Slightly reduced"
        rpt.warnings.append("Slightly reduced inspiration — lower zones may be partially obscured")
        penalties += 0.08
    else:
        rpt.inspiration = "Adequate"

    # ── Overall score + grade ──────────────────────────────────────────────
    rpt.score = round(max(0.0, 1.0 - penalties), 2)
    # Confidence modifier: poor quality reduces displayed confidence by up to 40%
    rpt.confidence_modifier = round(0.60 + 0.40 * rpt.score, 3)

    if rpt.score >= 0.80:
        rpt.overall = "Diagnostic"
    elif rpt.score >= 0.60:
        rpt.overall = "Diagnostic but limited"
    elif rpt.score >= 0.40:
        rpt.overall = "Suboptimal — interpret with caution"
    else:
        rpt.overall = "Non-diagnostic — repeat study recommended"
        rpt.warnings.append(
            "Overall image quality is insufficient for reliable AI-assisted interpretation. "
            "A repeat radiograph with optimal technique is strongly recommended."
        )

    log.debug(
        "[Quality] score=%.2f overall=%r lap=%.0f asym=%.1f lung=%.2f",
        rpt.score, rpt.overall, lap_var, asym, lung_frac,
    )
    return rpt

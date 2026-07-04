"""
LuminaRay AI — Temperature Scaling Calibration

Post-hoc probability calibration. Raw sigmoid outputs from DenseNet-121 are
systematically overconfident. Temperature scaling divides logits by a learned
per-class temperature T before applying sigmoid:
    calibrated_prob = sigmoid(logit / T)
T > 1 → compresses probabilities toward 0.5  (reduces overconfidence)
T = 1 → identity (no change)
T < 1 → sharpens probabilities (use when model is underconfident)

Calibration is learned on a held-out validation set using L-BFGS. If no
calibration checkpoint exists, a conservative default of T=1.5 is used.
"""

import logging
from pathlib import Path

import torch
import torch.nn as nn

log = logging.getLogger(__name__)

# Path relative to backend/ — adjust if checkpoint location differs
CALIB_PATH = Path(__file__).parent / "../../training/checkpoints/calibration.pth"


class TemperatureScaler(nn.Module):
    """Per-class temperature scaling module."""

    def __init__(self, num_classes: int = 14):
        super().__init__()
        # T=1.5 is a conservative default: mild probability compression
        self.temperature = nn.Parameter(
            torch.ones(num_classes) * 1.5, requires_grad=False
        )

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        T = self.temperature.clamp(min=0.05, max=10.0)
        return torch.sigmoid(logits / T)

    def calibrate(
        self,
        logits: torch.Tensor,   # [N, C] raw model logits on validation set
        labels: torch.Tensor,   # [N, C] binary multi-label ground truth
        lr: float = 0.01,
        max_iter: int = 200,
    ) -> "TemperatureScaler":
        """Fit temperature parameters on precomputed logits + labels via L-BFGS."""
        from torch.optim import LBFGS

        logits = logits.detach().float()
        labels = labels.detach().float()
        criterion = nn.BCEWithLogitsLoss()

        self.temperature.requires_grad_(True)
        optimizer = LBFGS([self.temperature], lr=lr, max_iter=max_iter)

        def closure():
            optimizer.zero_grad()
            T = self.temperature.clamp(min=0.05, max=10.0)
            loss = criterion(logits / T, labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        self.temperature.requires_grad_(False)
        log.info(
            "[Calibration] Optimised T min=%.3f max=%.3f mean=%.3f",
            self.temperature.min().item(),
            self.temperature.max().item(),
            self.temperature.mean().item(),
        )
        return self

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"temperature": self.temperature.data}, str(path))
        log.info("[Calibration] Saved → %s", path)

    @classmethod
    def load(cls, path: Path, num_classes: int = 14) -> "TemperatureScaler":
        inst = cls(num_classes)
        path = Path(path)
        if path.exists():
            try:
                state = torch.load(str(path), map_location="cpu", weights_only=True)
                inst.temperature.data = state["temperature"]
                log.info(
                    "[Calibration] Loaded from %s  mean_T=%.3f",
                    path, inst.temperature.mean().item()
                )
            except Exception as exc:
                log.warning("[Calibration] Load failed (%s) — using T=1.5 default", exc)
        else:
            log.warning("[Calibration] %s not found — using T=1.5 default", path)
        return inst


# ── Singleton ─────────────────────────────────────────────────────────────────
_scaler: TemperatureScaler | None = None


def get_scaler() -> TemperatureScaler:
    global _scaler
    if _scaler is None:
        _scaler = TemperatureScaler.load(CALIB_PATH)
        _scaler.eval()
    return _scaler


def calibrate_logits(logits: torch.Tensor) -> torch.Tensor:
    """Apply temperature scaling to a 1-D logit tensor → calibrated probabilities."""
    scaler = get_scaler()
    with torch.no_grad():
        return scaler(logits.unsqueeze(0))[0].cpu()


def calibration_version() -> str:
    """Return a version string for model provenance tracking."""
    if CALIB_PATH.exists():
        mtime = CALIB_PATH.stat().st_mtime
        import datetime
        dt = datetime.datetime.fromtimestamp(mtime).strftime("%Y%m%d")
        return f"TempScale-v1-{dt}"
    return "TempScale-v1-default"

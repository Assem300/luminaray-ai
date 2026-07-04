"""
model.py
--------
DenseNet-121 modified for 14-class multi-label chest X-ray classification.

Architecture notes
------------------
* Backbone  : torchvision DenseNet-121 pretrained on ImageNet.
* Head      : Global Average Pooling → Dropout → Linear(1024, 14).
* Activation: None here — BCEWithLogitsLoss expects raw logits.
              Call torch.sigmoid(logits) at inference time.
* Grad-CAM  : The final convolutional feature map is produced by
              `model.features.norm5` (Batch Norm after the last dense block).
              Hook this layer to extract activations & gradients.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

NUM_CLASSES = 14


class ChestXRayModel(nn.Module):
    """
    DenseNet-121 backbone with a custom multi-label classification head.

    Grad-CAM compatible: hook `self.features.norm5` for the final
    spatial feature map (7×7 at 224×224 input).
    """

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.5,
                 pretrained: bool = True):
        super().__init__()

        # ------------------------------------------------------------------
        # Load backbone
        # ------------------------------------------------------------------
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        densenet = models.densenet121(weights=weights)

        # Feature extractor — everything before the original classifier
        self.features = densenet.features   # ends with norm5 (BN layer)

        # ------------------------------------------------------------------
        # Custom head
        # ------------------------------------------------------------------
        in_features = densenet.classifier.in_features   # 1024 for DenseNet-121
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

        # ------------------------------------------------------------------
        # Fix inplace ReLU in DenseNet to avoid Grad-CAM backward conflicts.
        # DenseNet uses inplace=True throughout its dense blocks; that is
        # fine for normal training, but breaks when backward hooks are
        # registered on norm5 (the output is a view and gets modified).
        # We replace all inplace ReLUs with out-of-place equivalents.
        # ------------------------------------------------------------------
        self._disable_inplace_relu()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _disable_inplace_relu(self):
        """Replace every inplace ReLU in the backbone with out-of-place."""
        for module in self.features.modules():
            if isinstance(module, nn.ReLU) and module.inplace:
                module.inplace = False

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) — normalised image tensor.
        Returns:
            logits: (B, num_classes) — raw scores (apply sigmoid for probs).
        """
        feat = self.features(x)              # (B, 1024, 7, 7) at 224×224
        feat = F.relu(feat)                  # out-of-place — Grad-CAM safe
        feat = F.adaptive_avg_pool2d(feat, (1, 1))  # Global Average Pooling
        feat = torch.flatten(feat, 1)        # (B, 1024)
        logits = self.classifier(feat)       # (B, 14)
        return logits

    # ------------------------------------------------------------------
    # Convenience: probabilities at inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Returns sigmoid probabilities. Switches to eval mode automatically."""
        self.eval()
        logits = self(x)
        return torch.sigmoid(logits)

    # ------------------------------------------------------------------
    # Grad-CAM hook reference
    # ------------------------------------------------------------------

    def gradcam_target_layer(self) -> nn.Module:
        """
        Returns the layer to attach Grad-CAM hooks to.
        Use this at inference to keep the pipeline consistent.

            model.features.norm5  →  output shape (B, 1024, 7, 7)
        """
        return self.features.norm5


def build_model(num_classes: int = NUM_CLASSES,
                dropout: float = 0.5,
                pretrained: bool = True) -> ChestXRayModel:
    """Factory function — preferred entry point."""
    model = ChestXRayModel(num_classes=num_classes,
                           dropout=dropout,
                           pretrained=pretrained)
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = build_model(pretrained=False)
    dummy = torch.randn(2, 3, 224, 224)
    out   = model(dummy)
    print("Output shape   :", out.shape)            # (2, 14)
    print("Trainable params:", f"{count_parameters(model):,}")
    print("Grad-CAM layer :", model.gradcam_target_layer())

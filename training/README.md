# LuminaRay — Training Pipeline

Trains a DenseNet-121 for 14-class multi-label chest X-ray classification
on the Indiana University dataset.

## Files

| File | Purpose |
|------|---------|
| `data_loader.py` | Dataset loading, MeSH→label mapping, augmentations, DataLoaders |
| `model.py` | DenseNet-121 backbone + classification head, Grad-CAM compatible |
| `train.py` | Training loop, early stopping, checkpointing, metrics |

## Dataset layout

```
data/
    indiana_projections.csv
    indiana_reports.csv
    images/images_normalized/*.png
```

## How to run

```cmd
cd training

:: activate the backend venv (already has torch + deps)
..\LuminaRay-Web\backend\venv\Scripts\activate

:: or install fresh
pip install -r requirements.txt

:: start training (defaults: 30 epochs, lr=1e-4, batch=16)
python train.py

:: custom options
python train.py --epochs 50 --lr 3e-4 --batch-size 32
python train.py --freeze-backbone          :: head-only fast baseline
python train.py --no-pretrained            :: train from scratch
```

## Outputs

```
checkpoints/
    best_model.pth      <- load this for inference / Grad-CAM
    latest_model.pth    <- last epoch
    label_map.json      <- {0: "Atelectasis", 1: "Cardiomegaly", ...}
    training_log.csv    <- epoch, loss, AUC, mAP, accuracy
```

## Load for inference

```python
import torch
from model import build_model

model = build_model(pretrained=False)
ckpt  = torch.load("checkpoints/best_model.pth", map_location="cpu")
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# Grad-CAM target layer
target_layer = model.gradcam_target_layer()   # features.norm5
```

## 14 Disease Labels

```
0  Atelectasis        7  Pneumothorax
1  Cardiomegaly       8  Consolidation
2  Effusion           9  Edema
3  Infiltration      10  Emphysema
4  Mass              11  Fibrosis
5  Nodule            12  Pleural Thickening
6  Pneumonia         13  Hernia
```

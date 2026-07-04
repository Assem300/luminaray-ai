# LuminaRay AI — Medical Imaging Platform

DenseNet-121 + Grad-CAM XAI for chest X-ray analysis.

## Quick Start

### 1. Create & activate environment
```bash
cd "LuminaRay AI"
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

> First run will download DenseNet-121 ImageNet weights (~30 MB). GPU optional.

### 3. (Optional) Add Gemini API key for smarter chatbot
```bash
# Windows
set GEMINI_API_KEY=your_key_here
# Mac/Linux
export GEMINI_API_KEY=your_key_here
```

### 4. Start the backend
```bash
cd backend
python main.py
# API runs at http://127.0.0.1:8000
# Docs at  http://127.0.0.1:8000/docs
```

### 5. Open the frontend
Open `frontend/index.html` directly in your browser (double-click).

---

## Architecture

```
LuminaRay AI/
├── backend/
│   └── main.py          ← FastAPI: inference, Grad-CAM, chat, PDF
├── frontend/
│   └── index.html       ← Single-file Tailwind UI (glassmorphism)
├── models/              ← (place fine-tuned .pth weights here)
├── exports/             ← Generated PDF reports
└── requirements.txt
```

## Features
| Feature | Details |
|---|---|
| Model | DenseNet-121 (ImageNet pretrained, pluggable fine-tuned weights) |
| XAI | Grad-CAM on `denseblock4` → heatmap overlay |
| Diseases | 14 CheXNet labels |
| Chatbot | Rule-based fallback; Gemini 1.5 Flash if API key set |
| PDF | ReportLab-generated clinical reports |
| Multimodal | Text symptom encoder fused with image features |

## Loading Fine-tuned Weights (optional)

Place your `.pth` checkpoint in `models/` and add to `main.py`:

```python
_model.load_state_dict(torch.load("../models/your_weights.pth", map_location=DEVICE))
```

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | /health | Server status |
| POST | /analyze | Upload X-ray → full analysis |
| POST | /chat | Chat with AI about findings |
| POST | /export-pdf | Download PDF report |

# TERRA — Offroad Terrain Segmentation System

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0%2B-000000.svg)](https://flask.palletsprojects.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> Pixel-wise classification of off-road terrain images using a **DeepLabV3+ (MobileNetV2)** model served via a **Flask REST API** with an interactive **single-file frontend**.

---

## Table of Contents

1. [Overview](#overview)
2. [Terrain Classes](#terrain-classes)
3. [Project Structure](#project-structure)
4. [Architecture](#architecture)
5. [Quick Start](#quick-start)
6. [Configuration](#configuration)
7. [API Reference](#api-reference)
8. [Frontend Guide](#frontend-guide)
9. [Training Your Own Model](#training-your-own-model)
10. [Docker Deployment](#docker-deployment)
11. [Testing](#testing)
12. [Performance](#performance)
13. [Troubleshooting](#troubleshooting)
14. [Contributing](#contributing)

---

## Overview

TERRA is an end-to-end deep learning system for classifying every pixel in an offroad image into one of five terrain categories. The system is production-ready, featuring:

- **Real model inference** via a DeepLabV3+ architecture (segmentation-models-pytorch)
- **Flask REST API** with structured error handling, CORS, and configurable settings
- **Interactive frontend** — no framework dependencies, works by opening `index.html`
- **Demo fallback** — the frontend automatically switches to client-side simulation when the API is offline
- **Full test suite** covering HTTP contracts, error cases, and service unit tests
- **Docker Compose** for one-command deployment

---

## Terrain Classes

| ID | Name       | Colour     | Hex       | Description                     |
|----|------------|------------|-----------|----------------------------------|
| 0  | Background | ⬛ Black   | `#000000` | Unlabelled or void regions       |
| 1  | Grass      | 🟩 Green   | `#228b22` | Grass, lawn, short ground cover  |
| 2  | Path       | 🟤 Tan     | `#d2b48c` | Trails, dirt roads, gravel paths |
| 3  | Rock       | ⬜ Grey    | `#808080` | Rock faces, boulders, scree      |
| 4  | Sky        | 🔵 Sky     | `#87ceeb` | Open sky                         |

---

## Project Structure

```
offroad-terrain-segmentation/
│
├── backend/
│   ├── app.py                    # Application factory (Flask)
│   ├── __init__.py
│   ├── routes/
│   │   ├── __init__.py
│   │   └── segmentation.py       # All /api/* endpoints
│   ├── services/
│   │   ├── __init__.py
│   │   └── segmenter.py          # TerrainSegmenter inference class
│   ├── utils/
│   │   ├── __init__.py
│   │   └── image.py              # Image loading / encoding helpers
│   └── middleware/
│       ├── __init__.py
│       └── error_handlers.py     # Centralised HTTP error responses
│
├── config/
│   ├── __init__.py
│   └── settings.py               # Environment-based configuration singleton
│
├── frontend/
│   └── index.html                # Self-contained interactive visualizer
│
├── models/
│   └── weights/
│       └── offroad_best_model_fast.pth
│
├── tests/
│   ├── test_api.py               # HTTP integration tests (no GPU required)
│   └── test_segmenter.py         # TerrainSegmenter unit tests
│
├── scripts/
│   ├── run_dev.sh                # Start development server
│   └── test_api.py               # Live API smoke test script
│
├── docs/
│   └── api_documentation.md      # Extended API docs
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Architecture

### Model — DeepLabV3+ (MobileNetV2 encoder)

```
Input RGB image (any size)
         │
         ▼
   Resize to 512 × 512
   ImageNet normalise
         │
         ▼
  MobileNetV2 encoder          ← lightweight, mobile-friendly backbone
  (pretrained feature extractor)
         │
         ▼
  ASPP (Atrous Spatial Pyramid Pooling)
  captures multi-scale context
         │
         ▼
  DeepLabV3+ decoder
  with skip connections
         │
         ▼
  5-channel logits (512 × 512)
         │ argmax
         ▼
  Class-index mask → resize back to original resolution
```

### Backend — Flask (Application Factory Pattern)

```
HTTP Request
     │
     ▼
 CORS middleware
     │
     ▼
 Blueprint: /api/*
   ├── GET  /health
   ├── GET  /classes
   ├── POST /segment        ← main inference endpoint
   ├── POST /segment/batch
   └── POST /segment/csv
     │
     ▼
 TerrainSegmenter.predict()
     │
     ▼
 JSON response  (mask_b64, overlay_b64, statistics, latency_ms)
```

### Design Principles

- **Application factory** — `create_app()` makes the app testable and importable
- **Singleton settings** — all config read once from environment at startup
- **Blueprint separation** — routes, services, utils are independently testable
- **Typed signatures** — every public function has type hints
- **Structured logging** — `logging` instead of bare `print` statements
- **Explicit error types** — `ModelLoadError`, `SegmentationError`, `InvalidImageError`

---

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/your-org/offroad-terrain-segmentation
cd offroad-terrain-segmentation
pip install -r requirements.txt
```

### 2. Start the API

```bash
./scripts/run_dev.sh
# API running at http://localhost:5000
```

Or directly:

```bash
PYTHONPATH=. python -m backend.app
```

### 3. Open the frontend

```bash
open frontend/index.html
# Works in any modern browser — no build step required
```

Upload a terrain image and click **RUN SEGMENTATION**.

> **No API available?**  The frontend automatically detects when the API is
> offline and falls back to a client-side demonstration segmentation.

---

## Configuration

All settings are controlled via **environment variables**.  No code changes
are needed between environments.

| Variable          | Default                                      | Description                              |
|-------------------|----------------------------------------------|------------------------------------------|
| `MODEL_PATH`      | `models/weights/offroad_best_model_fast.pth` | Path to the `.pth` checkpoint            |
| `DEVICE`          | `auto`                                       | `cuda`, `cpu`, or `auto`                 |
| `HOST`            | `0.0.0.0`                                    | Server bind address                      |
| `PORT`            | `5000`                                       | Server port                              |
| `FLASK_DEBUG`     | `0`                                          | `1` to enable debug mode                 |
| `SECRET_KEY`      | `dev-secret-change-in-prod`                  | Flask secret — **always set in prod**    |
| `ALLOWED_ORIGINS` | `*`                                          | CORS origin whitelist (comma-separated)  |
| `MAX_UPLOAD_MB`   | `32`                                         | Maximum upload file size                 |
| `LOG_LEVEL`       | `INFO`                                       | `DEBUG`, `INFO`, `WARNING`, `ERROR`      |

Example production environment:

```bash
export SECRET_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
export DEVICE=cuda
export ALLOWED_ORIGINS="https://yourapp.com"
export LOG_LEVEL=WARNING
python -m backend.app
```

---

## API Reference

**Base URL:** `http://localhost:5000`

All error responses follow a consistent schema:

```json
{ "error": "<message>", "status": <http_code> }
```

---

### `GET /api/health`

Liveness and readiness probe.

**Response `200`:**

```json
{
  "status":       "ok",
  "model_loaded": true,
  "device":       "cuda",
  "num_classes":  5,
  "input_size":   [512, 512]
}
```

**Response `503`** — model failed to load at startup.

---

### `GET /api/classes`

Returns metadata for all terrain classes.

**Response `200`:**

```json
{
  "classes": [
    { "id": 0, "name": "Background", "color": "#000000" },
    { "id": 1, "name": "Grass",      "color": "#228b22" },
    { "id": 2, "name": "Path",       "color": "#d2b48c" },
    { "id": 3, "name": "Rock",       "color": "#808080" },
    { "id": 4, "name": "Sky",        "color": "#87ceeb" }
  ]
}
```

---

### `POST /api/segment`

Segment a single image.

**Request — multipart/form-data:**

```
file=<image file>
```

**Request — application/json:**

```json
{ "image_b64": "data:image/png;base64,..." }
```

**Query parameters:**

| Param   | Type    | Default | Description                    |
|---------|---------|---------|--------------------------------|
| `alpha` | `float` | `0.5`   | Overlay opacity (`0.0` – `1.0`) |

**Response `200`:**

```json
{
  "success":       true,
  "mask_b64":      "data:image/png;base64,...",
  "overlay_b64":   "data:image/png;base64,...",
  "statistics": [
    {
      "class_id":     1,
      "class_name":   "Grass",
      "color_hex":    "#228b22",
      "pixel_count":  184320,
      "coverage_pct": 60.0
    }
  ],
  "latency_ms":    48.3,
  "image_shape":   { "height": 480, "width": 640 }
}
```

**Error responses:**

| Code | Cause                              |
|------|------------------------------------|
| `400` | No file, unsupported extension, corrupt image |
| `413` | File exceeds `MAX_UPLOAD_MB`       |
| `500` | Model inference error              |

---

### `POST /api/segment/batch`

Segment multiple images in one request.

**Request — multipart/form-data:**

```
files=<image1>
files=<image2>
...
```

**Request — application/json:**

```json
{ "images_b64": ["data:image/png;base64,...", ...] }
```

**Response `200`:**

```json
{
  "success": true,
  "count":   2,
  "results": [
    { "mask_b64": "...", "overlay_b64": "...", "statistics": [...], "latency_ms": 50.1, "image_shape": {...} },
    { "mask_b64": "...", "overlay_b64": "...", "statistics": [...], "latency_ms": 48.7, "image_shape": {...} }
  ]
}
```

---

### `POST /api/segment/csv`

Segment an image and download per-pixel classifications as a CSV file.

Images are automatically downsampled to a maximum of **320 × 240** pixels
before export to keep file sizes manageable.

**Request:** same as `/api/segment`

**Response:** `text/csv` file download

```csv
row,col,class_id,class_name,color_hex
0,0,4,Sky,#87ceeb
0,1,4,Sky,#87ceeb
...
```

---

## Frontend Guide

The frontend (`frontend/index.html`) is a zero-dependency single HTML file.

| Feature              | How to use                                      |
|----------------------|-------------------------------------------------|
| Upload image         | Drag-and-drop onto the upload zone, or click it |
| Run segmentation     | Click **RUN SEGMENTATION**                      |
| View modes           | Toggle **Overlay / Mask / Original / Split**    |
| Split view divider   | Click or drag the divider in Split mode         |
| Overlay opacity      | Drag the **Overlay opacity** slider             |
| Pixel inspection     | Hover over the image — class shown in toolbar   |
| Download mask        | Click **DOWNLOAD MASK**                         |
| Export CSV           | Click **EXPORT PIXEL CSV**                      |

**Connecting to a different API host:**

Add a script tag before the closing `</body>`:

```html
<script>window.API_BASE = "http://your-server:5000";</script>
```

---

## Training Your Own Model

To train on a custom dataset with different classes or more categories:

### Dataset format

```
data/
├── images/          # RGB images (any size)
│   ├── 0001.jpg
│   └── ...
└── masks/           # Single-channel PNGs, pixel value = class index
    ├── 0001.png
    └── ...
```

### Training script (example)

```python
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

# 1. Define model
model = smp.DeepLabV3Plus(
    encoder_name="mobilenet_v2",
    encoder_weights="imagenet",    # pretrained ImageNet weights
    in_channels=3,
    classes=5,
)

# 2. Loss
criterion = nn.CrossEntropyLoss(ignore_index=255)

# 3. Optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

# 4. Train loop (simplified)
for epoch in range(50):
    for images, masks in DataLoader(train_dataset, batch_size=8, shuffle=True):
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

# 5. Save checkpoint
torch.save(model.state_dict(), "models/weights/offroad_best_model_fast.pth")
```

### Updating class definitions

Edit `backend/services/segmenter.py` and update the `CLASS_METADATA` dict
and `num_classes` in `_load_model()`, then update the matching `CLASSES`
array at the top of `frontend/index.html`.

---

## Docker Deployment

### Start with Docker Compose

```bash
docker compose up --build
# API:      http://localhost:5000
# Frontend: http://localhost:8080
```

### GPU support (NVIDIA)

Add to the `api` service in `docker-compose.yml`:

```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: all
          capabilities: [gpu]
```

### Production checklist

- [ ] Set a strong `SECRET_KEY` environment variable
- [ ] Restrict `ALLOWED_ORIGINS` to your domain
- [ ] Use gunicorn (already set as default `CMD` in Dockerfile)
- [ ] Mount model weights as a read-only volume
- [ ] Run behind a reverse proxy (nginx) with TLS
- [ ] Set `FLASK_DEBUG=0`

---

## Testing

### Run all tests

```bash
pytest tests/ -v
```

### Run with coverage report

```bash
pytest tests/ --cov=backend --cov-report=term-missing
```

### Run live API smoke tests (server must be running)

```bash
python scripts/test_api.py --url http://localhost:5000 --image path/to/image.jpg
```

### Test structure

| File                       | What it covers                                         |
|----------------------------|-------------------------------------------------------|
| `tests/test_api.py`        | HTTP status codes, response schemas, error handling, CORS |
| `tests/test_segmenter.py`  | `predict()`, `build_color_mask()`, `compute_statistics()` |

All tests use **mock models** — no GPU, no weights file needed to run them.

---

## Performance

| Resolution | Device             | Inference time |
|------------|--------------------|---------------|
| 640 × 480  | RTX 3090 (CUDA)    | ~48 ms        |
| 640 × 480  | Apple M2 (CPU)     | ~130 ms       |
| 640 × 480  | Intel i7 (CPU)     | ~420 ms       |
| 320 × 240  | Any CPU            | ~90 ms        |

*Inference time = forward pass only, measured on 512 × 512 model input.*

**Memory footprint:**

| Resource | Usage                   |
|----------|-------------------------|
| Model size (disk)  | ~14 MB          |
| GPU VRAM (640×480) | ~600 MB         |
| System RAM         | ~500 MB         |

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'segmentation_models_pytorch'`

```bash
pip install segmentation-models-pytorch
```

### `ModelLoadError: State-dict mismatch`

The checkpoint was saved from a model with a different architecture or number
of classes.  Ensure `num_classes=5` and `encoder_name="mobilenet_v2"` match
your training configuration.

### `CUDA out of memory`

Either switch to CPU (`DEVICE=cpu`) or resize the input image before upload:

```python
from PIL import Image
img = Image.open("large.jpg")
img.thumbnail((640, 480))
img.save("resized.jpg")
```

### Frontend shows "API OFFLINE"

1. Check the server is running: `curl http://localhost:5000/api/health`
2. Check `ALLOWED_ORIGINS` includes the origin serving `index.html`
3. Open browser DevTools → Network tab and look for CORS errors

### `Failed to fetch` in browser console

CORS is blocked.  Set `ALLOWED_ORIGINS=*` for development, or add your exact
origin for production.

---

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feat/my-feature`
3. Write tests for new functionality
4. Run the test suite: `pytest tests/ -v`
5. Open a pull request with a clear description

Please follow the existing code style — type hints on all public functions,
`logging` instead of `print`, and docstrings on all public classes/methods.

---

## License

MIT — see [LICENSE](LICENSE) for details.

# Crop Detection (YOLOv8) + App Integration (API)

This repo is a starter kit to:
- Train a **crop detection** model (bounding boxes) with **YOLOv8**
- Run inference via a **FastAPI** server your app can call
- Export to **ONNX / TFLite** if you want on-device inference later

## What “crop detection” means here
- **Object detection**: detect crops (or crop diseases/weeds) with bounding boxes + class labels.
- If you instead need **segmentation** (pixel masks), this scaffold can be adapted to YOLO-seg.

## 1) Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

## 2) Prepare your dataset (YOLO format)

You need images + labels in YOLO format:

```
datasets/
  crops/
    images/
      train/
      val/
    labels/
      train/
      val/
    dataset.yaml
```

Each label file is a `.txt` with one line per object:

```
<class_id> <x_center> <y_center> <width> <height>
```

All coordinates are **normalized** to \[0..1\] relative to image width/height.

### dataset.yaml example

```yaml
path: datasets/crops
train: images/train
val: images/val
names:
  0: crop
  1: weed
```

### Labeling tools
- Roboflow (export “YOLOv8”)
- LabelImg (save YOLO format)

## 3) Train

```bash
python3 scripts/train_yolo.py --data datasets/crops/dataset.yaml --epochs 50 --img 640
```

After training, YOLO saves weights under `runs/detect/train*/weights/best.pt`.

## 4) Run inference on an image

```bash
python3 scripts/predict_image.py --model runs/detect/train/weights/best.pt --image path/to/image.jpg
```

## 5) Start the API (for app integration)

```bash
export MODEL_PATH="runs/detect/train/weights/best.pt"
python3 -m uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### API endpoints
- `GET /health` → `{ "ok": true }`
- `POST /predict` (multipart form with `file`) → JSON detections

Example:

```bash
curl -F "file=@path/to/image.jpg" http://localhost:8000/predict
```

## 6) Integrate into your app

### Option A: Call the API from your app (fastest)
- Mobile app uploads a photo to `/predict`
- API returns bounding boxes + labels + confidence
- App draws boxes on the image

Examples:
- Android (Kotlin): `integration/android_kotlin_example.md`
- Web (JS fetch): `integration/javascript_fetch_example.md`

### Option B: Run on-device (later)
Export:

```bash
python3 scripts/export_model.py --model runs/detect/train/weights/best.pt --format onnx
```

If you want TFLite, we can add a clean mobile export pipeline and a sample Android integration.

## Notes
- This repo does not include a dataset. You must provide images + labels.
- If your goal is “detect crop area in field” (one big region), segmentation may be a better fit.

import io
import os
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from ultralytics import YOLO

app = FastAPI(title="Crop Detection API", version="0.1.0")

_model: YOLO | None = None


def _get_model() -> YOLO:
    global _model
    if _model is None:
        model_path = os.getenv("MODEL_PATH", "models/best.pt")
        try:
            _model = YOLO(model_path)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load MODEL_PATH='{model_path}'. "
                "Train a model or set MODEL_PATH to a valid .pt file."
            ) from e
    return _model


@app.get("/health")
def health() -> dict[str, bool]:
    return {"ok": True}


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload an image file.")

    image_bytes = await file.read()
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    try:
        model = _get_model()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    results = model.predict(img, verbose=False)
    if not results:
        return {"detections": [], "image": {"width": img.width, "height": img.height}}

    r0 = results[0]
    names = getattr(r0, "names", {}) or {}
    boxes = getattr(r0, "boxes", None)
    if boxes is None:
        return {"detections": [], "image": {"width": img.width, "height": img.height}}

    xyxy = boxes.xyxy.tolist()
    conf = boxes.conf.tolist()
    cls = boxes.cls.tolist()

    detections: list[dict[str, Any]] = []
    for (x1, y1, x2, y2), c, k in zip(xyxy, conf, cls):
        class_id = int(k)
        detections.append(
            {
                "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                "confidence": float(c),
                "class_id": class_id,
                "class_name": names.get(class_id, str(class_id)),
            }
        )

    return {"detections": detections, "image": {"width": img.width, "height": img.height}}


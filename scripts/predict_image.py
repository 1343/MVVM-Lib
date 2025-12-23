import argparse
import json

from PIL import Image
from ultralytics import YOLO


def main() -> None:
    p = argparse.ArgumentParser(description="Run YOLOv8 inference on a single image.")
    p.add_argument("--model", required=True, help="Path to .pt weights.")
    p.add_argument("--image", required=True, help="Path to input image.")
    p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    args = p.parse_args()

    model = YOLO(args.model)
    img = Image.open(args.image).convert("RGB")
    results = model.predict(img, conf=args.conf, verbose=False)
    r0 = results[0]

    names = getattr(r0, "names", {}) or {}
    boxes = r0.boxes

    out = []
    for (x1, y1, x2, y2), c, k in zip(
        boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()
    ):
        class_id = int(k)
        out.append(
            {
                "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                "confidence": float(c),
                "class_id": class_id,
                "class_name": names.get(class_id, str(class_id)),
            }
        )

    print(json.dumps({"detections": out, "image": {"width": img.width, "height": img.height}}, indent=2))


if __name__ == "__main__":
    main()


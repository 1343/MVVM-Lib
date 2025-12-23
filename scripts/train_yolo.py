import argparse

from ultralytics import YOLO


def main() -> None:
    p = argparse.ArgumentParser(description="Train YOLOv8 for crop detection.")
    p.add_argument("--data", required=True, help="Path to dataset.yaml (YOLO format).")
    p.add_argument("--model", default="yolov8n.pt", help="Base model or path to .pt.")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--img", type=int, default=640, help="Image size.")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default=None, help="e.g. '0' for GPU, 'cpu' for CPU.")
    p.add_argument("--project", default="runs/detect", help="Training output folder.")
    p.add_argument("--name", default="train", help="Run name.")
    args = p.parse_args()

    m = YOLO(args.model)
    m.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.img,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()


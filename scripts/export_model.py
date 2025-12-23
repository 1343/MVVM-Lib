import argparse

from ultralytics import YOLO


def main() -> None:
    p = argparse.ArgumentParser(description="Export YOLOv8 model (ONNX/TorchScript/etc).")
    p.add_argument("--model", required=True, help="Path to .pt weights.")
    p.add_argument(
        "--format",
        default="onnx",
        help="Export format (e.g. onnx, torchscript, openvino, engine).",
    )
    p.add_argument("--img", type=int, default=640, help="Export image size.")
    args = p.parse_args()

    model = YOLO(args.model)
    model.export(format=args.format, imgsz=args.img)


if __name__ == "__main__":
    main()


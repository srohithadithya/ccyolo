import argparse

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune a YOLO detector on a labeled conveyor dataset."
    )
    parser.add_argument("--data", required=True, help="Path to a YOLO dataset YAML file.")
    parser.add_argument("--model", default="yolo11n.pt", help="Pretrained starting weights.")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="", help="For example: cpu, 0, or 0,1.")
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        device=args.device or None,
        project="runs/linewatch",
        name="parcel-detector",
    )


if __name__ == "__main__":
    main()
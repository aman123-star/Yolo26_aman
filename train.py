"""
Fine-tune YOLO26-Nano (Classification) for eyewear detection and export to TensorRT.
Optimized for 15GB RAM (cache='ram') and 4 CPU cores (workers=4).
"""

import argparse
import os
from pathlib import Path

from ultralytics import YOLO

BASE_MODEL = "yolo26n-cls.pt"
DEFAULT_DATA = "dataset"
DEFAULT_EPOCHS = 50
DEFAULT_IMGSZ = 224
WORKERS = 4
CACHE = "ram"


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune YOLO26-Nano classification and export to TensorRT")
    p.add_argument("--data", type=str, default=DEFAULT_DATA, help="Path to classification dataset (train/val with class dirs)")
    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Training epochs")
    p.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ, help="Input image size (default 224 for cls)")
    p.add_argument("--batch", type=int, default=32, help="Batch size")
    p.add_argument("--device", type=str, default="0", help="GPU device (e.g. 0 or cpu)")
    p.add_argument("--project", type=str, default="runs/classify", help="Project dir for saves")
    p.add_argument("--name", type=str, default="eyewear", help="Run name")
    p.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    p.add_argument("--no-export", action="store_true", help="Skip TensorRT export after training")
    p.add_argument("--weights", type=str, default=None, help="Start from this weights file (default: yolo26n-cls.pt)")
    return p.parse_args()


def main():
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset path not found: {data_path}. "
            "Expected structure: dataset/train/<class_name>/*.jpg and dataset/val/<class_name>/*.jpg"
        )

    weights = args.weights or BASE_MODEL
    model = YOLO(weights, task="classify")

    print(f"Training on {data_path} with cache={CACHE}, workers={WORKERS}, device={args.device}")

    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        resume=args.resume,
        cache=CACHE,
        workers=WORKERS,
    )

    save_dir = getattr(results, "save_dir", None) or str(Path(args.project) / args.name)
    best_pt = Path(save_dir) / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = Path(save_dir) / "best.pt"
    if not best_pt.exists():
        print("No best.pt found; skipping export.")
        return

    if args.no_export:
        print(f"Training done. Best weights: {best_pt}")
        return

    print("Exporting best model to TensorRT (FP16)...")
    export_model = YOLO(str(best_pt), task="classify")
    export_path = export_model.export(
        format="engine",
        half=True,
        imgsz=args.imgsz,
        device=args.device if args.device != "cpu" else "0",
        verbose=True,
    )
    print(f"Exported TensorRT engine: {export_path}")

    # Optional: copy engine to project root for app.py default
    dest = Path("yolo26n-cls.engine")
    if export_path != str(dest) and os.path.isfile(export_path):
        import shutil
        shutil.copy(export_path, dest)
        print(f"Copied to {dest.absolute()}")


if __name__ == "__main__":
    main()

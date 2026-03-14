"""
Split a classification dataset into train/ and val/ by moving a fraction of
images from each class folder. Use when you already have dataset/train/eyewear
and dataset/train/no_eyewear and want to create dataset/val/.
"""

import argparse
import random
import shutil
from pathlib import Path

# Class names expected (must match download_dataset.py)
CLASS_EYEWEAR = "eyewear"
CLASS_NO_EYEWEAR = "no_eyewear"
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


def split_train_val(
    data_root: Path,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> None:
    train_dir = data_root / "train"
    val_dir = data_root / "val"
    if not train_dir.exists():
        raise FileNotFoundError(f"Train directory not found: {train_dir}")

    random.seed(seed)
    for class_name in (CLASS_EYEWEAR, CLASS_NO_EYEWEAR):
        src = train_dir / class_name
        if not src.exists():
            print(f"  [skip] {src} not found")
            continue
        dst = val_dir / class_name
        dst.mkdir(parents=True, exist_ok=True)
        images = [f for f in src.iterdir() if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS]
        n_val = max(1, int(len(images) * val_ratio)) if val_ratio > 0 and images else 0
        if n_val == 0:
            continue
        to_val = random.sample(images, min(n_val, len(images)))
        for f in to_val:
            shutil.move(str(f), str(dst / f.name))
        print(f"  Moved {len(to_val)} images from train/{class_name} to val/{class_name}")


def main():
    parser = argparse.ArgumentParser(description="Split dataset train/ into train/ and val/.")
    parser.add_argument("--data", type=str, default="dataset", help="Dataset root path")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Fraction for validation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    split_train_val(Path(args.data), val_ratio=args.val_ratio, seed=args.seed)
    print("Done.")


if __name__ == "__main__":
    main()

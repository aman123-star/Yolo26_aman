"""
Download eyewear images from a CSV and prepare dataset for fine-tuning.

CSV must have header with column: customer_uploaded_image
Each row value is a list of image URLs (e.g. "[url1, url2]" or "url1, url2").
All these URLs are treated as eyewear. Optionally add 2-3 no_eyewear images via
--no-eyewear-urls or --no-eyewear-dir.

Creates: <output_dir>/train/eyewear/, <output_dir>/train/no_eyewear/,
         <output_dir>/val/eyewear/, <output_dir>/val/no_eyewear/
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path
from urllib.parse import urlparse

import requests

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

# Column name expected in CSV
CSV_COLUMN = "customer_uploaded_image"
# Class names for binary classification
CLASS_EYEWEAR = "eyewear"
CLASS_NO_EYEWEAR = "no_eyewear"
# Default train/val split
DEFAULT_VAL_RATIO = 0.2
REQUEST_TIMEOUT = 30
REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; LenskartEyewearDataset/1.0)",
}


def _clean_url(u: str) -> str:
    """Strip whitespace and trailing list brackets that can break requests (e.g. ...View] -> ...View)."""
    u = u.strip()
    while u.endswith("]") or u.endswith(")"):
        u = u[:-1].strip()
    while u.startswith("[") or u.startswith("("):
        u = u[1:].strip()
    return u


def parse_url_list(cell: str) -> list[str]:
    """Parse a cell that may contain a list of URLs: '[url1, url2]' or 'url1, url2'."""
    if not cell or not str(cell).strip():
        return []
    s = str(cell).strip()
    # Try Python literal list first
    if s.startswith("["):
        try:
            import ast
            out = ast.literal_eval(s)
            return [_clean_url(str(u)) for u in out if u and str(u).strip().startswith("http")]
        except Exception:
            pass
    # Fallback: split by comma (works if URLs don't contain commas)
    return [_clean_url(u) for u in s.split(",") if u.strip().startswith("http")]


def collect_eyewear_urls_from_csv(csv_path: str) -> list[str]:
    """Read CSV and return flat list of all eyewear image URLs."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    if HAS_PANDAS:
        df = pd.read_csv(path)
        if CSV_COLUMN not in df.columns:
            raise ValueError(
                f"CSV must have column '{CSV_COLUMN}'. Found: {list(df.columns)}"
            )
        all_urls = []
        for cell in df[CSV_COLUMN].dropna().astype(str):
            all_urls.extend(parse_url_list(cell))
    else:
        import csv as csv_module
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            reader = csv_module.DictReader(f)
            if not reader.fieldnames or CSV_COLUMN not in reader.fieldnames:
                raise ValueError(
                    f"CSV must have column '{CSV_COLUMN}'. Found: {reader.fieldnames}"
                )
            all_urls = []
            for row in reader:
                all_urls.extend(parse_url_list(row.get(CSV_COLUMN, "")))

    # Deduplicate while preserving order
    seen = set()
    unique = []
    for u in all_urls:
        if u not in seen:
            seen.add(u)
            unique.append(u)
    return unique


def url_to_filename(url: str, index: int, content_type: str | None = None) -> str:
    """Generate a safe filename from URL. Use content_type when URL has no extension."""
    parsed = urlparse(url)
    name = (parsed.path or "").strip("/") or "image"
    ext = Path(name).suffix.lower()
    if ext not in (".jpg", ".jpeg", ".png", ".webp"):
        if content_type:
            ct = content_type.split(";")[0].strip().lower()
            if "jpeg" in ct or "jpg" in ct:
                ext = ".jpg"
            elif "png" in ct:
                ext = ".png"
            elif "webp" in ct:
                ext = ".webp"
        ext = ext or ".jpg"
    if ext == ".jpeg":
        ext = ".jpg"
    h = hashlib.md5(url.encode()).hexdigest()[:12]
    return f"{index:05d}_{h}{ext}"


def download_image(url: str, dest_path: Path) -> bool:
    """Download image from URL to dest_path. Returns True on success. Uses Content-Type if URL has no extension."""
    try:
        r = requests.get(url, headers=REQUEST_HEADERS, timeout=REQUEST_TIMEOUT)
        r.raise_for_status()
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(dest_path, "wb") as f:
            f.write(r.content)
        return True
    except Exception as e:
        print(f"  [skip] {url[:60]}... -> {e}")
        return False


def download_all(urls: list[str], out_dir: Path, class_name: str) -> int:
    """Download all URLs into out_dir/class_name/. Keeps successful downloads; skips failures. Returns count of successes."""
    class_dir = out_dir / class_name
    class_dir.mkdir(parents=True, exist_ok=True)
    ok = 0
    for i, url in enumerate(urls):
        # Resolve extension from URL; will use .jpg default or Content-Type if we need to re-name
        fname = url_to_filename(url, i)
        path = class_dir / fname
        if path.exists():
            ok += 1
            continue
        try:
            r = requests.get(url, headers=REQUEST_HEADERS, timeout=REQUEST_TIMEOUT)
            r.raise_for_status()
            content_type = r.headers.get("Content-Type")
            fname = url_to_filename(url, i, content_type=content_type)
            path = class_dir / fname
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "wb") as f:
                f.write(r.content)
            ok += 1
        except Exception as e:
            print(f"  [skip] {url[:70]}... -> {e}")
    return ok


def copy_no_eyewear_dir(src_dir: str, out_dir: Path) -> int:
    """Copy images from src_dir to out_dir/no_eyewear/. Returns count copied."""
    src = Path(src_dir)
    if not src.is_dir():
        return 0
    class_dir = out_dir / CLASS_NO_EYEWEAR
    class_dir.mkdir(parents=True, exist_ok=True)
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    count = 0
    for f in src.iterdir():
        if f.suffix.lower() in exts and f.is_file():
            dest = class_dir / f.name
            if dest != f.resolve():
                shutil.copy2(f, dest)
                count += 1
    return count


def split_train_val(
    data_root: Path,
    val_ratio: float = DEFAULT_VAL_RATIO,
    seed: int = 42,
) -> None:
    """
    Split data_root/train/<class>/ into train/ and val/ by moving a fraction to val/.
    Expects data_root/train/eyewear and data_root/train/no_eyewear to exist.
    """
    import random
    random.seed(seed)
    train_dir = data_root / "train"
    val_dir = data_root / "val"
    if not train_dir.exists():
        return
    for class_name in (CLASS_EYEWEAR, CLASS_NO_EYEWEAR):
        src = train_dir / class_name
        if not src.exists():
            continue
        dst = val_dir / class_name
        dst.mkdir(parents=True, exist_ok=True)
        images = list(src.glob("*.*"))
        images = [f for f in images if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]
        n_val = max(1, int(len(images) * val_ratio)) if val_ratio > 0 else 0
        if n_val == 0:
            continue
        to_val = random.sample(images, min(n_val, len(images)))
        for f in to_val:
            shutil.move(str(f), str(dst / f.name))


def main():
    parser = argparse.ArgumentParser(
        description="Download eyewear images from CSV and prepare dataset for fine-tuning."
    )
    parser.add_argument(
        "csv",
        type=str,
        help="Path to CSV with column 'customer_uploaded_image' (each row = list of image URLs)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="dataset",
        help="Output dataset root (default: dataset). Creates train/eyewear, train/no_eyewear, val/...",
    )
    parser.add_argument(
        "--no-eyewear-urls",
        type=str,
        default=None,
        help="Comma-separated URLs of 2-3 non-eyewear images to download",
    )
    parser.add_argument(
        "--no-eyewear-dir",
        type=str,
        default=None,
        help="Path to folder containing 2-3 non-eyewear images (copied into dataset)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=DEFAULT_VAL_RATIO,
        help=f"Fraction of data to use for validation (default: {DEFAULT_VAL_RATIO})",
    )
    parser.add_argument(
        "--no-split",
        action="store_true",
        help="Do not create val split; keep all in train/ (you can split manually)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    train_dir = output_dir / "train"

    # 1) Collect eyewear URLs from CSV
    print("Reading CSV...")
    urls = collect_eyewear_urls_from_csv(args.csv)
    print(f"Found {len(urls)} unique eyewear image URLs.")

    # 2) Download eyewear images
    print("Downloading eyewear images...")
    n_eyewear = download_all(urls, train_dir, CLASS_EYEWEAR)
    print(f"Downloaded {n_eyewear} eyewear images to {train_dir / CLASS_EYEWEAR}")

    # 3) No-eyewear: from URLs or from directory
    if args.no_eyewear_urls:
        no_urls = [u.strip() for u in args.no_eyewear_urls.split(",") if u.strip()]
        n_no = download_all(no_urls, train_dir, CLASS_NO_EYEWEAR)
        print(f"Downloaded {n_no} no_eyewear images from URLs to {train_dir / CLASS_NO_EYEWEAR}")
    if args.no_eyewear_dir:
        n_no = copy_no_eyewear_dir(args.no_eyewear_dir, train_dir)
        print(f"Copied {n_no} no_eyewear images from {args.no_eyewear_dir} to {train_dir / CLASS_NO_EYEWEAR}")

    if not (train_dir / CLASS_NO_EYEWEAR).exists() or not list((train_dir / CLASS_NO_EYEWEAR).iterdir()):
        print("Warning: no_eyewear folder is empty. Add 2-3 non-eyewear images via --no-eyewear-urls or --no-eyewear-dir.")

    # 4) Train/val split
    if not args.no_split:
        print("Splitting train/val...")
        split_train_val(output_dir, val_ratio=args.val_ratio)
        print(f"Dataset ready under {output_dir} (train/ and val/).")
    else:
        print(f"Dataset ready under {output_dir} (train/ only).")

    print("\nNext step: run training with:")
    print(f"  python train.py --data {output_dir} [--epochs 50 --device 0]")


if __name__ == "__main__":
    main()

"""
Download non-eyewear images from Open Images V7 into dataset/train/no_eyewear/
for use as the negative class when fine-tuning the eyewear classifier.

Uses annotations from https://storage.googleapis.com/openimages/web/download_v7.html:
- Class descriptions (boxable) to find eyewear MIDs (Sunglasses, Eyeglasses).
- Human image labels (validation) to get image IDs that do NOT have eyewear labels.
- Official S3 bucket open-images-dataset to download images (via boto3).

Requires: pip install boto3 tqdm
"""

from __future__ import annotations

import argparse
import csv
import io
import re
import tempfile
from pathlib import Path

import requests

# Open Images V7 URLs (from https://storage.googleapis.com/openimages/web/download_v7.html)
OIDV7_CLASS_DESCRIPTIONS_BOXABLE = "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv"
OIDV7_VAL_HUMAN_IMAGELABELS = "https://storage.googleapis.com/openimages/v7/oidv7-val-annotations-human-imagelabels.csv"
REQUEST_TIMEOUT = 60
REQUEST_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; OpenImagesDownload/1.0)"}

# Fallback MIDs if class descriptions CSV is unavailable (Open Images boxable classes)
EYEWEAR_MIDS_FALLBACK = {"/m/017ftjc", "/m/02tsc9"}  # Sunglasses, Eyeglasses

CLASS_NO_EYEWEAR = "no_eyewear"
SPLIT = "validation"


def _next_start_index(out_class: Path, prefix: str = "no_eyewear") -> int:
    """Return next available file index so we don't overwrite existing."""
    if not out_class.exists():
        return 0
    max_idx = -1
    pat = re.compile(rf"{re.escape(prefix)}_(\d+)\.jpg")
    for f in out_class.iterdir():
        if not f.is_file():
            continue
        m = pat.match(f.name)
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


def get_eyewear_mids(session: requests.Session) -> set[str]:
    """Fetch class descriptions and return MIDs whose description matches eyewear."""
    try:
        r = session.get(
            OIDV7_CLASS_DESCRIPTIONS_BOXABLE,
            headers=REQUEST_HEADERS,
            timeout=REQUEST_TIMEOUT,
        )
        r.raise_for_status()
        text = r.text
    except Exception as e:
        print(f"  [warn] Could not fetch class descriptions: {e}. Using fallback MIDs.")
        return EYEWEAR_MIDS_FALLBACK

    mids = set()
    for line in csv.reader(text.strip().split("\n")):
        if len(line) < 2:
            continue
        mid, desc = line[0].strip(), (line[1] or "").lower()
        if any(
            x in desc
            for x in ("sunglass", "eyeglass", "spectacle", "goggles", "glasses ")
        ):
            mids.add(mid)
    if mids:
        print(f"  Eyewear MIDs from class descriptions: {mids}")
    else:
        mids = EYEWEAR_MIDS_FALLBACK
        print(f"  Using fallback eyewear MIDs: {mids}")
    return mids


def fetch_val_image_labels(session: requests.Session) -> list[tuple[str, str, str]]:
    """Fetch validation human image labels CSV (ImageID, Source, LabelName, Confidence)."""
    r = session.get(
        OIDV7_VAL_HUMAN_IMAGELABELS,
        headers=REQUEST_HEADERS,
        timeout=REQUEST_TIMEOUT,
    )
    r.raise_for_status()
    r.encoding = "utf-8"
    reader = csv.reader(io.StringIO(r.text))
    header = next(reader, None)
    if not header or "ImageID" not in header:
        raise ValueError("Unexpected validation image labels format")
    return [(row[0], row[2], row[3]) for row in reader if len(row) >= 4]


def collect_non_eyewear_ids(
    session: requests.Session, eyewear_mids: set[str], limit: int
) -> list[str]:
    """Collect validation image IDs that do not have any eyewear label (Confidence=1)."""
    rows = fetch_val_image_labels(session)
    all_ids = set()
    eyewear_ids = set()
    for image_id, label_name, conf in rows:
        all_ids.add(image_id)
        if conf == "1" and label_name in eyewear_mids:
            eyewear_ids.add(image_id)
    non_eyewear = sorted(all_ids - eyewear_ids)
    print(f"  Validation: {len(all_ids)} images, {len(eyewear_ids)} with eyewear, {len(non_eyewear)} non-eyewear")
    return non_eyewear[:limit]


def write_image_list(ids: list[str], path: Path) -> None:
    """Write list file for official downloader: one line per split/image_id."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for iid in ids:
            f.write(f"{SPLIT}/{iid}\n")


def download_from_s3(image_list_path: Path, download_folder: Path) -> int:
    """Use boto3 to download images from Open Images S3 bucket (official downloader logic)."""
    try:
        import boto3
        import botocore
    except ImportError:
        raise ImportError("Install boto3: pip install boto3") from None

    bucket = boto3.resource(
        "s3",
        config=botocore.config.Config(signature_version=botocore.UNSIGNED),
    ).Bucket("open-images-dataset")

    lines = []
    with open(image_list_path) as f:
        for line in f:
            line = line.strip().replace(".jpg", "")
            if not line:
                continue
            m = re.match(r"(train|test|validation|challenge2018)/([a-fA-F0-9]+)", line)
            if m:
                lines.append(m.groups())

    download_folder.mkdir(parents=True, exist_ok=True)
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda x, **kw: x

    ok = 0
    for split, image_id in tqdm(lines, desc="Downloading from Open Images"):
        out_path = download_folder / f"{image_id}.jpg"
        if out_path.exists():
            ok += 1
            continue
        try:
            bucket.download_file(f"{split}/{image_id}.jpg", str(out_path))
            ok += 1
        except Exception as e:
            print(f"  [skip] {split}/{image_id}: {e}")
    return ok


def main():
    parser = argparse.ArgumentParser(
        description="Download non-eyewear images from Open Images V7 into no_eyewear/."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="dataset/train",
        help="Directory to create no_eyewear/ in (default: dataset/train)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=500,
        help="Max number of non-eyewear images to download (default: 500)",
    )
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    out_class = output_dir / CLASS_NO_EYEWEAR
    out_class.mkdir(parents=True, exist_ok=True)
    start_idx = _next_start_index(out_class)

    session = requests.Session()
    eyewear_mids = get_eyewear_mids(session)
    ids = collect_non_eyewear_ids(session, eyewear_mids, limit=args.count)
    if not ids:
        print("No non-eyewear validation image IDs found.")
        return

    import shutil
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        list_path = tmpdir / "openimages_non_eyewear.txt"
        download_folder = tmpdir / "images"
        write_image_list(ids, list_path)
        n_downloaded = download_from_s3(list_path, download_folder)
        # Copy into output no_eyewear/ with consistent naming before temp dir is removed
        for i, p in enumerate(sorted(download_folder.glob("*.jpg"))):
            dest = out_class / f"no_eyewear_{start_idx + i:05d}.jpg"
            if not dest.exists():
                shutil.copy2(p, dest)
    saved = len(list(out_class.glob("no_eyewear_*.jpg"))) - start_idx
    if saved < 0:
        saved = n_downloaded
    print(f"Done. Saved {saved} non-eyewear images to {out_class}.")


if __name__ == "__main__":
    main()

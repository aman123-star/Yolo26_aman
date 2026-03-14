"""
Download generic (non-eyewear) images into dataset/train/no_eyewear/
for use as the negative class when fine-tuning the eyewear classifier.

Uses Picsum Photos (https://picsum.photos) - free, no API key required.
- Default / --count N: sequential IDs (quick, some 404s).
- --diverse: fetch image IDs from Picsum list API (many categories: nature,
  people, objects, etc.) then download; use for 500+ balanced, varied images.
"""

import argparse
import re
import time
from pathlib import Path

import requests

REQUEST_TIMEOUT = 15
REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; LenskartDataset/1.0)",
}
CLASS_NO_EYEWEAR = "no_eyewear"
# Picsum list API: 30 per page default, max limit ~100
PICSUM_LIST_URL = "https://picsum.photos/v2/list"
LIST_PAGE_LIMIT = 100


def _next_start_index(out_class: Path) -> int:
    """Return next available file index so we don't overwrite existing."""
    if not out_class.exists():
        return 0
    max_idx = -1
    for f in out_class.iterdir():
        if not f.is_file():
            continue
        m = re.match(r"no_eyewear_(\d+)\.jpg", f.name)
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


def fetch_list_ids(want: int) -> list[int]:
    """Fetch image IDs from Picsum list API (diverse categories)."""
    ids = []
    page = 1
    while len(ids) < want:
        try:
            r = requests.get(
                PICSUM_LIST_URL,
                params={"page": page, "limit": LIST_PAGE_LIMIT},
                headers=REQUEST_HEADERS,
                timeout=REQUEST_TIMEOUT,
            )
            r.raise_for_status()
            data = r.json()
            if not data:
                break
            for item in data:
                if isinstance(item, dict) and "id" in item:
                    ids.append(int(item["id"]))
                elif isinstance(item, (int, float)):
                    ids.append(int(item))
            if len(ids) >= want:
                break
            page += 1
            time.sleep(0.2)
        except Exception as e:
            print(f"  [list] page {page} -> {e}")
            break
    return ids[:want]


def download_no_eyewear(
    output_dir: Path,
    count: int = 110,
    size: int = 400,
    use_list: bool = False,
) -> int:
    """Download `count` images into output_dir/no_eyewear/. Returns number newly saved."""
    out_class = output_dir / CLASS_NO_EYEWEAR
    out_class.mkdir(parents=True, exist_ok=True)
    start_idx = _next_start_index(out_class)

    if use_list:
        ids = fetch_list_ids(count)
        print(f"  Fetched {len(ids)} IDs from list API (diverse categories).")
    else:
        ids = [i % 1085 for i in range(count)]

    saved = 0
    for i, img_id in enumerate(ids):
        path = out_class / f"no_eyewear_{start_idx + i:05d}.jpg"
        if path.exists():
            saved += 1
            continue
        url = f"https://picsum.photos/id/{img_id}/{size}/{size}"
        try:
            r = requests.get(url, headers=REQUEST_HEADERS, timeout=REQUEST_TIMEOUT)
            r.raise_for_status()
            with open(path, "wb") as f:
                f.write(r.content)
            saved += 1
        except Exception as e:
            print(f"  [skip] id={img_id} -> {e}")
        time.sleep(0.12)
    return saved


def main():
    parser = argparse.ArgumentParser(
        description="Download non-eyewear images (negative class) for fine-tuning."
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
        help="Number of images to download (default: 500 for balancing ~1000 eyewear)",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=400,
        help="Image width/height (default: 400)",
    )
    parser.add_argument(
        "--diverse",
        action="store_true",
        help="Use list API for diverse categories (recommended for 500+ images)",
    )
    parser.add_argument(
        "--sequential",
        action="store_true",
        help="Use sequential IDs instead of list API (faster, less variety)",
    )
    args = parser.parse_args()
    use_list = args.diverse or (args.count >= 400 and not args.sequential)
    output_dir = Path(args.output_dir)
    print(f"Downloading {args.count} non-eyewear images to {output_dir / CLASS_NO_EYEWEAR} (diverse={use_list}) ...")
    n = download_no_eyewear(output_dir, count=args.count, size=args.size, use_list=use_list)
    print(f"Done. Saved {n} new images (total in dir: check folder).")


if __name__ == "__main__":
    main()

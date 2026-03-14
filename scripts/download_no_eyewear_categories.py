"""
Generate diverse non-eyewear images: documents, screenshots/IDE, signatures, text.
Saves to dataset/train/no_eyewear/ so the classifier learns to reject these.
Uses PIL to create synthetic images (no network required).
"""

import argparse
import re
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    raise SystemExit("Install Pillow: pip install Pillow")

CLASS_NO_EYEWEAR = "no_eyewear"
SIZE = 400


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


def _next_start_index(out_class: Path) -> int:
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


def _draw_text_centered(draw, text: str, y: int, fill: tuple, font) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    w = bbox[2] - bbox[0]
    x = (SIZE - w) // 2
    draw.text((x, y), text, font=font, fill=fill)


def _make_image(bg_hex: str, fg_hex: str, texts: list[str], seed: int) -> Image.Image:
    img = Image.new("RGB", (SIZE, SIZE), _hex_to_rgb(bg_hex))
    draw = ImageDraw.Draw(img)
    fill = _hex_to_rgb(fg_hex)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 32)
    except Exception:
        font = ImageFont.load_default()
    for i, t in enumerate(texts[:4]):
        _draw_text_centered(draw, t, 80 + i * 70, fill, font)
    return img


def generate_documents(out_dir: Path, n: int, start: int) -> int:
    """Document-like: light backgrounds, text labels."""
    colors = [
        ("f5f5dc", "333333"), ("fff8dc", "333333"), ("faf0e6", "333333"),
        ("e6e6fa", "333333"), ("fffacd", "333333"), ("f0fff0", "333333"),
    ]
    texts_list = [
        ["Document", "Page 1"], ["Form", "Field"], ["Report", "Section"],
        ["Letter", "Date"], ["Contract", "Clause"], ["PDF", "Page"],
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        path = out_dir / f"no_eyewear_{start + i:05d}.jpg"
        if path.exists():
            continue
        c1, c2 = colors[i % len(colors)]
        _make_image(c1, c2, texts_list[i % len(texts_list)], i).save(path, "JPEG", quality=85)
    return n


def generate_screenshots(out_dir: Path, n: int, start: int) -> int:
    """IDE/screenshot-like: dark or light UI-style backgrounds."""
    pairs = [
        ("1e1e1e", "d4d4d4"), ("2d2d30", "cccccc"), ("252526", "9cdcfe"),
        ("0e0e10", "abb2bf"), ("1a1a2e", "eaeaea"), ("16213e", "e0e0e0"),
        ("2c3e50", "ecf0f1"), ("0f3460", "eeeeee"),
    ]
    texts_list = [
        ["IDE", "Editor"], ["Code", "Line 1"], ["Screen", "Window"],
        ["UI", "App"], ["Terminal", ">$"], ["Debug", "Breakpoint"],
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        path = out_dir / f"no_eyewear_{start + n + i:05d}.jpg"
        if path.exists():
            continue
        c1, c2 = pairs[i % len(pairs)]
        _make_image(c1, c2, texts_list[i % len(texts_list)], i + 1000).save(path, "JPEG", quality=85)
    return n


def generate_signatures(out_dir: Path, n: int, start: int) -> int:
    """Signature-like: white/cream background, short text."""
    colors = [("ffffff", "222222"), ("fafafa", "111111"), ("f0f0f0", "333333"), ("fffef7", "2c2c2c")]
    texts_list = [["Signature"], ["Sign here"], ["Name"], ["Initials"], ["Approval"]]
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        path = out_dir / f"no_eyewear_{start + 2 * n + i:05d}.jpg"
        if path.exists():
            continue
        c1, c2 = colors[i % len(colors)]
        _make_image(c1, c2, texts_list[i % len(texts_list)], i + 2000).save(path, "JPEG", quality=85)
    return n


def main():
    parser = argparse.ArgumentParser(description="Generate document/screenshot/signature no_eyewear images.")
    parser.add_argument("--output-dir", type=str, default="dataset/train", help="Parent dir for no_eyewear/")
    parser.add_argument("--per-category", type=int, default=80, help="Images per category (default 80)")
    args = parser.parse_args()
    out_class = Path(args.output_dir) / CLASS_NO_EYEWEAR
    n = args.per_category
    start = _next_start_index(out_class)

    print("Generating document-style images...")
    generate_documents(out_class, n, start)
    print(f"  Saved {n} document-style images.")

    print("Generating screenshot/IDE-style images...")
    generate_screenshots(out_class, n, start)
    print(f"  Saved {n} screenshot/IDE-style images.")

    print("Generating signature-style images...")
    generate_signatures(out_class, n, start)
    print(f"  Saved {n} signature-style images.")

    print(f"Total new no_eyewear in {out_class}: {3 * n} (plus existing).")
    print("Next: re-run split_train_val.py then train.py --data dataset --epochs 20")


if __name__ == "__main__":
    main()

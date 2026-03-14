# Fine-tuning eyewear classifier from customer image URLs

This guide uses a CSV of customer-uploaded eyewear image URLs to build a dataset and fine-tune the YOLO26-Nano classifier.

## 1. CSV format

- **Required column:** `customer_uploaded_image`
- **Each row:** a list of image URLs (eyewear, multiple angles per customer).
- Example row values:
  - `"[https://static-fus-images.lenskart.com/825632629--b7a37e6a0cea825632629_Left_View, https://static-fus-images.lenskart.com/825632629--45373cb5e71c825632629_Front_View]"`
  - or `https://example.com/img1.jpg, https://example.com/img2.jpg`

All URLs in the CSV are treated as **eyewear** (positive class). For the **no_eyewear** (negative) class you can add a few manually or download 500+ diverse images to balance ~1000+ eyewear (see below).

### Add document / screenshot / signature no_eyewear (recommended)

To reduce false positives on IDE screenshots, signatures, and documents, generate synthetic no_eyewear images and retrain:

```bash
python scripts/download_no_eyewear_categories.py --output-dir dataset/train --per-category 80
python scripts/split_train_val.py --data dataset --val-ratio 0.2
python train.py --data dataset --epochs 20 --weights runs/classify/runs/classify/eyewear/weights/best.pt --no-export
```

New run is saved as `runs/classify/runs/classify/eyewear2/`. Use that model in the app:

`MODEL_PATH=runs/classify/runs/classify/eyewear2/weights/best.pt python app.py`

### Download 500+ diverse non-eyewear images (to balance ~1000 eyewear)

```bash
# 500 images from diverse categories (list API) — recommended
python scripts/download_no_eyewear.py --output-dir dataset/train --count 500 --diverse

# Or default 500 with auto-diverse when count >= 400
python scripts/download_no_eyewear.py --output-dir dataset/train --count 500
```

Images are saved under `dataset/train/no_eyewear/`. Existing files are kept; new ones use the next index. Use `--sequential` for faster, less varied IDs instead of the list API.

### Download non-eyewear from Open Images V7

To use **Open Images V7** ([download page](https://storage.googleapis.com/openimages/web/download_v7.html)) as a source of non-eyewear images (diverse real-world photos: nature, animals, objects, etc.):

```bash
# Install Open Images download deps (boto3, tqdm)
pip install boto3 tqdm

# Download up to 500 validation images that have no eyewear label (Sunglasses/Eyeglasses)
python scripts/download_no_eyewear_openimages.py --output-dir dataset/train --count 500
```

The script fetches V7 class descriptions and human image labels from Google Cloud Storage, finds validation image IDs that do **not** have Sunglasses/Eyeglasses labels, then downloads those images from the official Open Images S3 bucket (`open-images-dataset`) into `dataset/train/no_eyewear/` with the same naming as other no_eyewear scripts. Afterward, run `split_train_val.py` and retrain as usual.

## 2. Prepare dataset (download + split)

From the project root:

```bash
# Activate venv
source .venv/bin/activate   # or: .venv\Scripts\activate on Windows

# Install extra deps for scripts (if not already)
pip install pandas requests

# Run download script
python scripts/download_dataset.py path/to/your.csv \
  --output-dir dataset \
  --no-eyewear-urls "https://example.com/not_glasses1.jpg,https://example.com/not_glasses2.jpg"

# Or use a folder with 2–3 non-eyewear images instead of URLs:
python scripts/download_dataset.py path/to/your.csv \
  --output-dir dataset \
  --no-eyewear-dir path/to/folder_with_2_or_3_images
```

Options:

- `--output-dir` — dataset root (default: `dataset`). Creates `dataset/train/eyewear`, `dataset/train/no_eyewear`, and after split `dataset/val/eyewear`, `dataset/val/no_eyewear`.
- `--no-eyewear-urls` — comma-separated URLs of 2–3 non-eyewear images.
- `--no-eyewear-dir` — path to a folder containing 2–3 non-eyewear images (copied into the dataset).
- `--val-ratio 0.2` — fraction of data used for validation (default 0.2).
- `--no-split` — do not create `val/`; keep everything in `train/` (e.g. for manual split later).

## 3. (Optional) Split only

If you already have `dataset/train/eyewear` and `dataset/train/no_eyewear` and only want to create `val/`:

```bash
python scripts/split_train_val.py --data dataset --val-ratio 0.2
```

## 4. Train (fine-tune)

```bash
python train.py --data dataset --epochs 50 --device 0
```

- Use `--device cpu` if you have no GPU.
- Best weights: `runs/classify/eyewear/weights/best.pt` (or path printed at the end).
- Optional: copy the best model for the app:  
  `cp runs/classify/eyewear/weights/best.pt yolo26n-cls.pt`

## 5. Use the fine-tuned model in the API

Point the app at your trained weights:

```bash
MODEL_PATH=yolo26n-cls.pt python app.py
# or
uvicorn app:app --host 0.0.0.0 --port 8000
```

Ensure `yolo26n-cls.pt` is the path to your `best.pt` (or set `MODEL_PATH` to that path). The app will use class names from the model; if you trained with `eyewear` and `no_eyewear`, the existing logic will treat `eyewear` as the positive class.

## File layout after download

```
dataset/
  train/
    eyewear/     # images from CSV URLs
    no_eyewear/  # from --no-eyewear-urls or --no-eyewear-dir
  val/
    eyewear/     # 20% of eyewear (if split)
    no_eyewear/  # 20% of no_eyewear (if split)
```

## Reducing overfitting

If the model approves non-eyewear (e.g. nature, dogs) with very high confidence:

1. **API overconfidence cap (already in place)**  
   The app only auto-approves when confidence is in `(0.90, 0.99]`. Predictions with confidence &gt; 0.99 (e.g. 1.0) return `"status": "review"`. Adjust with `OVERCONFIDENCE_CAP=0.98` if needed.

2. **Train with fewer epochs**  
   Use 10–15 epochs instead of 20–50 so the model doesn’t overfit. Check `runs/classify/.../results.csv`; if val loss rises after an epoch, use that run’s `best.pt` from an earlier epoch (copy it before it’s overwritten) or retrain with fewer epochs.

3. **More diverse no_eyewear**  
   Add plenty of nature, animals, and everyday scenes to `no_eyewear` (e.g. via `download_no_eyewear.py --count 500 --diverse`) so the model sees a wide range of negatives.

4. **Optional: add dropout**  
   Retrain with `--dropout 0.2` to reduce overconfidence (see `train.py --help`).

## Retraining with overfitting/underfitting care

When you have enough no_eyewear images and want a robust model:

- **Early stopping** — Use `--patience 12` so training stops if validation accuracy/loss does not improve for 12 epochs (avoids overfitting).
- **Dropout** — Use `--dropout 0.2` so the model does not over-rely on specific features.
- **Augmentation** — Use `--augment` so the trainer uses stronger data augmentation (helps generalization).
- **Epochs** — Set a higher max (e.g. `--epochs 40`); early stopping will end earlier if the model has converged.

Example (fresh retrain with regularization):

```bash
python train.py --data dataset --epochs 40 --patience 12 --dropout 0.2 --augment \
  --weights runs/classify/runs/classify/eyewear2/weights/best.pt \
  --name eyewear3 --device cpu --no-export
```

Then point the app at the new best weights:  
`MODEL_PATH=runs/classify/runs/classify/eyewear3/weights/best.pt`

**Underfitting:** If val accuracy stays low (&lt; ~90%) and train loss is still decreasing at the end, increase `--epochs` or lower `--patience` so the model can train longer.

## Troubleshooting

- **CSV column not found** — Ensure the header has exactly `customer_uploaded_image`.
- **Empty or few no_eyewear** — Add at least 2–3 non-eyewear images via `--no-eyewear-urls` or `--no-eyewear-dir` so the classifier has a negative class.
- **Download failures** — Some URLs may be inaccessible (auth, 404). Check script output for `[skip]` lines; fix or remove bad URLs and re-run.

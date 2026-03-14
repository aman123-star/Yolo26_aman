"""
FastAPI application for Lenskart warranty validation.
Eyewear detection using YOLO26-Nano (Classification) with TensorRT inference.
Target: sub-50ms latency on NVIDIA T4.

If the model predicts non-eyewear images as eyewear with high confidence, the model
is likely overfit: it has learned to output high softmax for the eyewear class on
many inputs. Check logs for "Model probabilities" and "Model top-1" to see raw
outputs; retrain with more regularization (dropout, early stopping) or more
diverse no_eyewear data.
"""

import logging
import os
import time
from contextlib import asynccontextmanager

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile

# Logging: probabilities and classes from model, plus request/response
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s %(message)s")
log = logging.getLogger("eyewear")

# Lazy model load on first request
_model = None
DEVICE = os.getenv("DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = os.getenv("MODEL_PATH", "runs/classify/runs/classify/eyewear6/weights/best.pt")
EYEWEAR_CLASS_INDEX = int(os.getenv("EYEWEAR_CLASS_INDEX", "1"))
CONFIDENCE_THRESHOLD = 0.90
# Overconfident predictions (e.g. 1.0) are often wrong on OOD (nature, dogs); force "review"
OVERCONFIDENCE_CAP = float(os.getenv("OVERCONFIDENCE_CAP", "0.99"))


def get_model():
    """Load model once (TensorRT .engine preferred, fallback to .pt)."""
    global _model
    if _model is not None:
        return _model
    from ultralytics import YOLO

    log.info("Loading model: MODEL_PATH=%s, DEVICE=%s", MODEL_PATH, DEVICE)
    path_engine = MODEL_PATH
    path_pt = path_engine.replace(".engine", ".pt") if path_engine.endswith(".engine") else path_engine
    if path_engine.endswith(".engine") and os.path.isfile(path_engine):
        _model = YOLO(path_engine, task="classify")
        log.info("Loaded engine: %s", path_engine)
    elif os.path.isfile(path_pt):
        _model = YOLO(path_pt, task="classify")
        log.info("Loaded weights: %s", path_pt)
    else:
        _model = YOLO("yolo26n-cls.pt", task="classify")
        log.warning("MODEL_PATH not found, using pretrained fallback: yolo26n-cls.pt")
    names = getattr(_model, "names", None)
    if names is not None:
        log.info("Model class names: %s", names)
    return _model


def decode_image(file_bytes: bytes) -> np.ndarray:
    """Decode upload to numpy BGR. Prefer cv2; fallback to PIL for e.g. .jpeg / iPhone images."""
    buf = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is not None:
        log.debug("decode_image: decoded with cv2 shape %s", getattr(img, "shape", None))
        return img
    # Fallback: PIL (handles more JPEG/HEIC variants and filenames like .jpeg)
    try:
        from PIL import Image
        import io
        pil_img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        log.info("decode_image: decoded with PIL shape %s", img.shape)
        return img
    except Exception as e:
        log.warning("decode_image: cv2 and PIL failed: %s", e)
        raise ValueError("Invalid image: could not decode") from e


# Class name patterns that count as "eyewear" (case-insensitive)
EYEWEAR_NAME_PATTERNS = (
    "eyewear", "glasses", "sunglasses", "sunglass", "spectacles", "goggles", "eyeglasses",
)
# ImageNet-1k indices for eyewear (PyTorch/Ultralytics order: 836=sunglass, 837=sunglasses)
# No "eyeglasses" or "goggles" in standard ImageNet-1k; use max over these for best angle coverage
IMAGENET_EYEWEAR_INDICES = (836, 837)


def _name_matches_eyewear(name) -> bool:
    """True only if the class name is an eyewear class. Explicitly exclude no_eyewear (substring 'eyewear' would otherwise match)."""
    if not name:
        return False
    s = str(name).lower().strip()
    if s == "no_eyewear" or "no_eyewear" in s:
        return False
    return any(p in s for p in EYEWEAR_NAME_PATTERNS)


def _eyewear_confidence(probs_data, names, probs_obj=None, _log_ctx=None) -> float:
    """Resolve eyewear class from model names or top-1 prediction; fallback to fixed index."""
    n = len(probs_data)
    if n == 0:
        if _log_ctx:
            _log_ctx.append("branch=empty")
        return 0.0
    # 1) If model's top-1 prediction is an eyewear class, use that confidence
    if probs_obj is not None and names is not None:
        top1_idx = getattr(probs_obj, "top1", None)
        if top1_idx is not None and top1_idx in names:
            top1_name = names.get(top1_idx) if isinstance(names, dict) else (names[top1_idx] if top1_idx < len(names) else None)
            if _name_matches_eyewear(top1_name):
                conf = getattr(probs_obj, "top1conf", None)
                if conf is not None:
                    if _log_ctx:
                        _log_ctx.append(f"branch=top1_eyewear top1_idx={top1_idx} top1_name={top1_name!r} top1conf={conf:.4f}")
                    return float(conf)
                if _log_ctx:
                    _log_ctx.append(f"branch=top1_eyewear top1_idx={top1_idx} top1_name={top1_name!r} prob={float(probs_data[top1_idx]):.4f}")
                return float(probs_data[top1_idx])
    # 2) Any class whose name matches eyewear -> max of those probs
    if names is not None:
        eyewear_indices = [
            idx for idx, name in names.items()
            if _name_matches_eyewear(name)
        ]
        if eyewear_indices:
            conf = float(max(probs_data[i] for i in eyewear_indices))
            if _log_ctx:
                _log_ctx.append(f"branch=names_match eyewear_indices={eyewear_indices} confidence={conf:.4f}")
            return conf
    # 3) ImageNet pretrained (1000 classes): use max over all known eyewear class indices
    if n == 1000:
        valid = [i for i in IMAGENET_EYEWEAR_INDICES if i < n]
        if valid:
            conf = float(max(probs_data[i] for i in valid))
            if _log_ctx:
                _log_ctx.append(f"branch=imagenet_indices valid={valid} confidence={conf:.4f}")
            return conf
    # 4) Custom binary model: fixed index (e.g. 1 = eyewear)
    idx = min(EYEWEAR_CLASS_INDEX, n - 1)
    conf = float(probs_data[idx])
    if _log_ctx:
        _log_ctx.append(f"branch=fixed_index idx={idx} EYEWEAR_CLASS_INDEX={EYEWEAR_CLASS_INDEX} confidence={conf:.4f}")
    return conf


def predict_eyewear(image: np.ndarray) -> tuple[bool, float, float]:
    """
    Run classification inference. Returns (is_eyewear, confidence, inference_time_ms).
    """
    model = get_model()
    t0 = time.perf_counter()
    results = list(model.predict(image, device=DEVICE, stream=True, verbose=False))
    inference_time_ms = (time.perf_counter() - t0) * 1000.0

    if not results:
        log.warning("predict_eyewear: no results from model")
        return False, 0.0, inference_time_ms

    result = results[0]
    probs = result.probs
    if probs is None:
        log.warning("predict_eyewear: result.probs is None")
        return False, 0.0, inference_time_ms

    probs_data = probs.data
    names = getattr(result, "names", None) or getattr(model, "names", None)
    if isinstance(names, (list, tuple)):
        names = dict(enumerate(names))

    # Log all classes and probabilities
    probs_list = [float(p) for p in probs_data]
    log.info("Model classes: %s", names)
    log.info("Model probabilities (index -> prob): %s", dict(zip(range(len(probs_list)), [round(p, 4) for p in probs_list])))
    top1_idx = getattr(probs, "top1", None)
    top1_conf = getattr(probs, "top1conf", None)
    top1_name = names.get(top1_idx, "?") if top1_idx is not None and names else "?"
    log.info("Model top-1: idx=%s name=%r prob=%s", top1_idx, top1_name, top1_conf)

    log_ctx = []
    confidence = _eyewear_confidence(probs_data, names, probs_obj=probs, _log_ctx=log_ctx)
    log.info("Eyewear confidence: %s -> confidence=%.4f", " ".join(log_ctx), confidence)

    is_eyewear = confidence > 0.5
    log.info("Decision: is_eyewear=%s (confidence %.4f > 0.5), inference_time_ms=%.2f", is_eyewear, confidence, inference_time_ms)
    return is_eyewear, confidence, inference_time_ms


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Preload model at startup so first request is fast."""
    log.info("Lifespan: loading model at startup")
    get_model()
    log.info("Lifespan: model ready")
    yield
    global _model
    _model = None
    log.info("Lifespan: model cleared")


app = FastAPI(
    title="Eyewear Detection API",
    description="Lenskart warranty validation — identify if image contains eyewear",
    lifespan=lifespan,
)


@app.get("/health")
async def health():
    log.debug("GET /health")
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    POST /predict: upload an image; returns is_eyewear, confidence, status, inference_time_ms.
    status is "approved" when confidence is in (0.90, 0.99]; above 0.99 is "review" to avoid overconfident false approvals.
    """
    log.info("Request: filename=%r content_type=%s", file.filename, file.content_type)
    # Accept any file (including no-extension or generic content_type); validate by decoding.
    try:
        raw = await file.read()
    except Exception as e:
        log.warning("Failed to read file: %s", e)
        raise HTTPException(400, f"Failed to read file: {e}") from e

    if not raw:
        raise HTTPException(400, "Empty file")

    log.info("Decoding image: size=%d bytes", len(raw))
    try:
        image = decode_image(raw)
    except ValueError as e:
        log.warning("Decode failed: %s", e)
        raise HTTPException(400, str(e)) from e

    try:
        is_eyewear, confidence, inference_time_ms = predict_eyewear(image)
    except Exception as e:
        log.exception("Inference failed: %s", e)
        raise HTTPException(500, f"Inference failed: {e}") from e

    # Approve only when confidence is in a plausible range; cap avoids overconfident false approvals
    if confidence > CONFIDENCE_THRESHOLD and confidence <= OVERCONFIDENCE_CAP:
        status = "approved"
    else:
        status = "review"

    out = {
        "is_eyewear": is_eyewear,
        "confidence": round(confidence, 4),
        "status": status,
        "inference_time_ms": round(inference_time_ms, 2),
    }
    log.info("Response: %s", out)
    return out


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        workers=1,
    )

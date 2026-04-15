# services/blur_gate.py
import logging
import numpy as np
from PIL import Image
from scipy.ndimage import convolve

from core.config import settings

log = logging.getLogger("verify.blur_gate")


def laplacian_variance(pil: Image.Image) -> float:
    gray = np.array(pil.convert("L"), dtype=np.float32)
    kernel = np.array([[0, 1, 0],
                       [1, -4, 1],
                       [0, 1, 0]], dtype=np.float32)
    lap = convolve(gray, kernel)
    return float(np.var(lap))


def check_blur(pil: Image.Image) -> dict:
    thr = float(settings.BLUR_THRESHOLD)
    score = laplacian_variance(pil)
    accepted = score >= thr
    if accepted:
        reason = f"Image is sharp (blur score {score:.1f} ≥ {thr})"
    else:
        reason = (
            f"Image is too blurry (blur score {score:.1f} < {thr}). "
            f"Please upload a clearer photo — ensure good lighting, "
            f"hold the camera steady, and avoid zooming in too much."
        )
    log.info(f"Blur gate: score={score:.1f} accepted={accepted}")
    return {
        "accepted":  accepted,
        "score":     round(score, 2),
        "threshold": thr,
        "reason":    reason,
    }

# backend/services/forensics.py
# Image forensics — blur, screenshot, edge tamper, compression artifact detection

import logging
import numpy as np
from PIL import Image

from core.config import settings
from models.schemas import ForensicsFlags

log = logging.getLogger("verify.forensics")


def _pil_to_gray(pil: Image.Image) -> np.ndarray:
    return np.array(pil.convert("L"), dtype=np.float32)


def _pil_to_rgb(pil: Image.Image) -> np.ndarray:
    return np.array(pil.convert("RGB"), dtype=np.float32)


# ── 1. Blur detection (Laplacian variance) ────────────────────────────────────
def check_blur(gray: np.ndarray) -> float:
    """Returns Laplacian variance. Low = blurry."""
    kernel = np.array([[0, 1, 0],
                       [1, -4, 1],
                       [0, 1, 0]], dtype=np.float32)
    from scipy.ndimage import convolve
    laplacian = convolve(gray, kernel)
    return float(np.var(laplacian))


# ── 2. Screenshot detection (pixel uniformity) ────────────────────────────────
def check_screenshot(rgb: np.ndarray) -> float:
    """
    Returns uniformity ratio 0–1.
    Screenshots have many flat/identical pixel regions.
    High value = likely screenshot.
    """
    h, w = rgb.shape[:2]
    total = h * w

    # Count pixels that are identical to their right/bottom neighbour
    h_same = np.sum(np.all(rgb[:, :-1] == rgb[:, 1:], axis=2))
    v_same = np.sum(np.all(rgb[:-1, :] == rgb[1:, :], axis=2))

    uniformity = (h_same + v_same) / (2 * total)
    return float(uniformity)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _status_bar_band_signal(rgb: np.ndarray, band_px: int = 40) -> bool:
    h, _w = rgb.shape[:2]
    if h < max(20, band_px):
        return False
    band = rgb[:band_px, :, :]
    # Uniform solid-color top strip is common in screenshots with status bar.
    per_channel_std = np.std(band.reshape(-1, 3), axis=0)
    return bool(float(np.max(per_channel_std)) < 2.5)


def _metadata_screenshot_signal(pil: Image.Image) -> bool:
    try:
        exif = pil.getexif()
    except Exception:
        exif = {}
    has_camera_exif = bool(exif and len(exif) > 0)
    # png/web-exported screenshots often carry ICC/sRGB profile entries.
    has_srgb_profile = bool(pil.info.get("icc_profile") or pil.info.get("srgb"))
    return (not has_camera_exif) and has_srgb_profile


# ── 3. Edge tamper detection (border pixel variance) ──────────────────────────
def check_edge_tamper(gray: np.ndarray) -> float:
    """
    Returns border variance.
    Cut-paste tampering often leaves unnaturally uniform edges.
    Low variance = suspicious.
    """
    border_width = max(4, int(min(gray.shape) * 0.02))
    top    = gray[:border_width, :]
    bottom = gray[-border_width:, :]
    left   = gray[:, :border_width]
    right  = gray[:, -border_width:]

    border = np.concatenate([
        top.flatten(), bottom.flatten(),
        left.flatten(), right.flatten()
    ])
    return float(np.var(border))


# ── 4. Compression artifact detection (DCT block noise) ───────────────────────
def check_compression(gray: np.ndarray) -> float:
    """
    Returns block boundary noise score.
    WhatsApp/social media forwarded images have heavy 8x8 JPEG block artifacts.
    High score = heavy compression.
    """
    # Measure difference at 8-pixel block boundaries vs interior.
    # Previous implementation used nested Python loops (very slow on large images).
    h, w = gray.shape
    if w < 9:
        return 0.0
    diff = np.abs(gray[:, 1:] - gray[:, :-1])  # shape: (h, w-1)
    # Loop logic:
    #   boundary_diffs when x%8==7  => diff col indices 7,15,23,...
    #   interior_diffs when x%8==3  => diff col indices 3,11,19,...
    boundary = diff[:, 7::8]
    interior = diff[:, 3::8]
    if interior.size == 0 or boundary.size == 0:
        return 0.0

    b_mean = float(boundary.mean())
    i_mean = float(interior.mean())
    if i_mean == 0.0:
        return 0.0
    return float(b_mean / (i_mean + 1e-6))


# ── Main forensics runner ─────────────────────────────────────────────────────
def run_forensics(pil: Image.Image) -> ForensicsFlags:
    """Run all forensics checks on a PIL image and return ForensicsFlags."""
    log.info(f"Running forensics on {pil.size[0]}x{pil.size[1]} image")

    gray = _pil_to_gray(pil)
    rgb  = _pil_to_rgb(pil)

    blur_score    = check_blur(gray)
    uniformity    = check_screenshot(rgb)
    edge_variance = check_edge_tamper(gray)
    dct_noise     = check_compression(gray)
    h, w = rgb.shape[:2]
    pow2_dims = _is_power_of_two(h) or _is_power_of_two(w)
    meta_sig = _metadata_screenshot_signal(pil)
    top_band_sig = _status_bar_band_signal(rgb, band_px=min(40, max(20, h // 20)))

    is_blurry     = blur_score    < settings.BLUR_THRESHOLD
    screenshot_votes = 0
    if uniformity > settings.SCREENSHOT_UNIFORMITY:
        screenshot_votes += 1
    if pow2_dims:
        screenshot_votes += 1
    if meta_sig:
        screenshot_votes += 1
    if top_band_sig:
        screenshot_votes += 1
    # Keep screenshot as soft signal; require >=2 indicators to reduce false positives.
    is_screenshot = screenshot_votes >= 2
    is_tampered   = edge_variance < settings.EDGE_TAMPER_THRESHOLD
    is_compressed = dct_noise     > settings.COMPRESSION_THRESHOLD

    flags = ForensicsFlags(
        is_blurry     = is_blurry,
        is_screenshot = is_screenshot,
        is_tampered   = is_tampered,
        is_compressed = is_compressed,
        blur_score    = round(blur_score, 2),
        uniformity    = round(uniformity, 4),
        edge_variance = round(edge_variance, 2),
        dct_noise     = round(dct_noise, 4),
    )

    log.info(
        f"Forensics: blur={blur_score:.1f}({'FAIL' if is_blurry else 'ok'}) "
        f"screenshot={uniformity:.3f}/votes={screenshot_votes}({'FAIL' if is_screenshot else 'ok'}) "
        f"edge={edge_variance:.1f}({'FAIL' if is_tampered else 'ok'}) "
        f"dct={dct_noise:.3f}({'FAIL' if is_compressed else 'ok'})"
    )

    return flags

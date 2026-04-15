# backend/services/advanced_forensics.py
# Advanced OpenCV-based image manipulation detection
# Techniques: ELA, clone detection, noise analysis, FFT, EXIF

import io, struct, logging
import cv2
import numpy as np
from PIL import Image
import re
from typing import Optional, List, Tuple

from core.config import settings
from models.schemas import TextBlock

log = logging.getLogger("verify.adv_forensics")


# ═══════════════════════════════════════════════════════════════════════════════
# 1. ERROR LEVEL ANALYSIS (ELA)
# ═══════════════════════════════════════════════════════════════════════════════
def ela_analysis(pil: Image.Image, quality: int = 90) -> dict:
    """
    Re-compress image at known quality, diff against original.
    Edited regions show HIGH error (they were already compressed to lower quality).
    Unedited regions show UNIFORM, LOW error.
    Spliced/pasted regions stand out as bright spots.
    """
    orig_arr = np.array(pil.convert("RGB"), dtype=np.float32)

    buf = io.BytesIO()
    pil.convert("RGB").save(buf, "JPEG", quality=quality)
    buf.seek(0)
    recomp_arr = np.array(Image.open(buf).convert("RGB"), dtype=np.float32)

    ela = np.abs(orig_arr - recomp_arr)

    mean_ela  = float(ela.mean())
    max_ela   = float(ela.max())
    std_ela   = float(ela.std())

    # Regions with ELA > 2x mean are suspicious
    suspicious_mask  = ela.mean(axis=2) > (mean_ela * 2.5)
    suspicious_ratio = float(suspicious_mask.mean())

    # High spatial variance in ELA = inconsistent compression = edited
    ela_gray      = ela.mean(axis=2)
    block_vars    = []
    bsize         = 32
    h, w          = ela_gray.shape
    for y in range(0, h - bsize, bsize):
        for x in range(0, w - bsize, bsize):
            block_vars.append(float(np.var(ela_gray[y:y+bsize, x:x+bsize])))

    spatial_inconsistency = float(np.std(block_vars) / (np.mean(block_vars) + 1e-6)) if block_vars else 0.0

    is_suspicious = (suspicious_ratio > 0.12) or (spatial_inconsistency > 2.5)

    log.debug(f"ELA: mean={mean_ela:.2f} suspicious_ratio={suspicious_ratio:.3f} spatial_incons={spatial_inconsistency:.3f}")
    return {
        "ela_mean":              round(mean_ela, 3),
        "ela_max":               round(max_ela, 3),
        "ela_std":               round(std_ela, 3),
        "suspicious_region_pct": round(suspicious_ratio * 100, 2),
        "spatial_inconsistency": round(spatial_inconsistency, 3),
        "is_suspicious":         is_suspicious,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 2. CLONE / COPY-PASTE DETECTION
# ═══════════════════════════════════════════════════════════════════════════════
def clone_detection(gray: np.ndarray, block_size: int = 16) -> dict:
    """
    Detect duplicated image blocks (copy-paste forgery).
    Uses DCT-based block hashing — identical DCT patterns = cloned regions.
    """
    h, w    = gray.shape
    blocks  = {}
    matches = 0
    total   = 0
    match_pairs: List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]] = []

    stride = block_size // 2
    for y in range(0, h - block_size, stride):
        for x in range(0, w - block_size, stride):
            block = gray[y:y+block_size, x:x+block_size].astype(np.float32)
            if block.shape != (block_size, block_size):
                continue
            dct = cv2.dct(block)
            # Use top-left 4x4 DCT coefficients as perceptual hash
            coeff = dct[:4, :4].flatten()
            key   = tuple((coeff > 0).astype(int))
            if key in blocks:
                prev_x, prev_y = blocks[key]
                dist = ((x - prev_x)**2 + (y - prev_y)**2) ** 0.5
                # Require stronger distance to avoid repeated-print texture false positives.
                if dist > block_size * 3:
                    matches += 1
                    if len(match_pairs) < 256:
                        match_pairs.append(
                            ((x, y, x + block_size, y + block_size),
                             (prev_x, prev_y, prev_x + block_size, prev_y + block_size))
                        )
            blocks[key] = (x, y)
            total += 1

    clone_ratio = matches / max(total, 1)
    is_suspicious = clone_ratio > 0.12 and matches >= 25

    log.debug(f"Clone: matches={matches} total={total} ratio={clone_ratio:.3f}")
    return {
        "clone_ratio":    round(clone_ratio, 4),
        "clone_matches":  matches,
        "is_suspicious":  is_suspicious,
        "match_pairs":    match_pairs,
    }


def _is_critical_text(text: str) -> bool:
    t = (text or "").strip().lower()
    if not t:
        return False
    if re.search(r"(name|dob|date\s*of\s*birth|yob|gender|sex)", t, re.I):
        return True
    if re.search(r"\b\d{4}\s*\d{4}\s*\d{4}\b", re.sub(r"[-\s]", "", t)):
        return True
    if re.search(r"\b[A-Z]{5}\d{4}[A-Z]\b", t.upper()):
        return True
    if re.search(r"\b\d{2}[\/\-\.]\d{2}[\/\-\.]\d{4}\b", t):
        return True
    return False


def _rect_overlap(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = (ax2 - ax1) * (ay2 - ay1)
    bb = (bx2 - bx1) * (by2 - by1)
    return inter / max(aa + bb - inter, 1e-6)


def detect_font_inconsistency(ocr_blocks: List[TextBlock]) -> dict:
    if not ocr_blocks:
        return {"font_inconsistent": False, "suspicious_lines": 0}
    blocks_sorted = sorted(ocr_blocks, key=lambda b: (b.page, b.y, b.x))
    heights = sorted(max(float(b.h), 1.0) for b in blocks_sorted)
    med_h = heights[len(heights) // 2]
    tol = max(8.0, med_h * 0.35)

    lines: List[List[TextBlock]] = []
    cur: List[TextBlock] = []
    last_cy: Optional[float] = None
    for b in blocks_sorted:
        cy = float(b.y) + float(b.h) / 2.0
        if last_cy is None or abs(cy - last_cy) <= tol:
            cur.append(b)
            last_cy = sum(float(bb.y) + float(bb.h) / 2.0 for bb in cur) / len(cur)
        else:
            lines.append(cur)
            cur = [b]
            last_cy = cy
    if cur:
        lines.append(cur)

    suspicious_critical = 0
    for ln in lines:
        if len(ln) < 2:
            continue
        hs = np.array([max(float(b.h), 1.0) for b in ln], dtype=np.float32)
        ratio = float(np.std(hs) / (np.mean(hs) + 1e-6))
        if ratio <= settings.FONT_INCONSISTENCY_THRESHOLD:
            continue
        joined = " ".join((b.text or "").strip() for b in ln).strip()
        if _is_critical_text(joined):
            suspicious_critical += 1

    return {
        "font_inconsistent": suspicious_critical >= 2,
        "suspicious_lines": suspicious_critical,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 3. NOISE INCONSISTENCY (SPLICING DETECTION)
# ═══════════════════════════════════════════════════════════════════════════════
def noise_inconsistency(rgb: np.ndarray) -> dict:
    """
    Different image sources (camera, scanner, screenshot, CG) have different
    noise signatures. Pasting a region from another source creates a noise discontinuity.
    """
    gray    = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    noise   = gray - blurred

    bsize     = 32
    h, w      = noise.shape
    variances = []
    for y in range(0, h - bsize, bsize):
        for x in range(0, w - bsize, bsize):
            variances.append(float(np.var(noise[y:y+bsize, x:x+bsize])))

    if not variances:
        return {"inconsistency_score": 0.0, "is_suspicious": False}

    var_mean  = float(np.mean(variances))
    var_std   = float(np.std(variances))
    score     = var_std / (var_mean + 1e-6)
    is_suspicious = score > 3.0

    log.debug(f"Noise: var_mean={var_mean:.3f} var_std={var_std:.3f} score={score:.3f}")
    return {
        "noise_var_mean":      round(var_mean, 4),
        "noise_var_std":       round(var_std, 4),
        "inconsistency_score": round(score, 4),
        "is_suspicious":       is_suspicious,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 4. FREQUENCY DOMAIN ANALYSIS (FFT)
# ═══════════════════════════════════════════════════════════════════════════════
def fft_analysis(gray: np.ndarray) -> dict:
    """
    Detect periodic patterns in frequency domain.
    CG images, screenshots, and heavily processed images show unnatural frequency distributions.
    Natural photos have smooth 1/f power spectrum.
    """
    f       = np.fft.fft2(gray)
    fshift  = np.fft.fftshift(f)
    mag     = np.log1p(np.abs(fshift))

    h, w    = mag.shape
    cy, cx  = h // 2, w // 2
    r_inner = min(h, w) // 8

    # Inner region (low frequencies)
    y_i, x_i = np.ogrid[:h, :w]
    dist = np.sqrt((y_i - cy)**2 + (x_i - cx)**2)
    inner_mask = dist < r_inner
    outer_mask = dist > r_inner

    inner_mean = float(mag[inner_mask].mean())
    outer_mean = float(mag[outer_mask].mean()) if outer_mask.sum() > 0 else 0.0
    ratio      = inner_mean / (outer_mean + 1e-6)

    # Detect periodic spikes (copy-paste / CG artifacts)
    mag_norm = ((mag - mag.min()) / (np.ptp(mag) + 1e-6) * 255).astype(np.uint8)
    _, thresh = cv2.threshold(mag_norm, 230, 255, cv2.THRESH_BINARY)
    spike_count = int(cv2.countNonZero(thresh))
    spike_ratio = spike_count / (h * w)

    is_suspicious = spike_ratio > 0.002  # more than 0.2% spike pixels

    log.debug(f"FFT: inner={inner_mean:.3f} outer={outer_mean:.3f} ratio={ratio:.3f} spikes={spike_ratio:.4f}")
    return {
        "fft_inner_energy":  round(inner_mean, 3),
        "fft_outer_energy":  round(outer_mean, 3),
        "fft_ratio":         round(ratio, 3),
        "fft_spike_ratio":   round(spike_ratio, 5),
        "is_suspicious":     is_suspicious,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 5. EXIF / METADATA CHECK
# ═══════════════════════════════════════════════════════════════════════════════
def exif_check(img_bytes: bytes) -> dict:
    """
    Check for editing software signatures in JPEG EXIF data.
    No external library needed — pure byte parsing.
    """
    result = {
        "format":          "unknown",
        "has_exif":        False,
        "edit_software":   None,
        "is_suspicious":   False,
        "flags":           [],
    }

    if img_bytes[:2] == b"\xff\xd8":
        result["format"] = "JPEG"
        i = 2
        while i < len(img_bytes) - 4:
            if img_bytes[i] != 0xff:
                break
            marker = img_bytes[i:i+2]
            if marker == b"\xff\xe1":  # APP1 = EXIF
                length   = struct.unpack(">H", img_bytes[i+2:i+4])[0]
                app1     = img_bytes[i+4:i+4+length-2]
                if app1[:6] == b"Exif\x00\x00":
                    result["has_exif"] = True
                    # Check for editing software
                    suspicious_sw = [
                        (b"Adobe Photoshop", "Adobe Photoshop"),
                        (b"GIMP",            "GIMP"),
                        (b"Snapseed",        "Snapseed"),
                        (b"PicsArt",         "PicsArt"),
                        (b"Lightroom",       "Adobe Lightroom"),
                        (b"Luminar",         "Luminar"),
                        (b"Affinity",        "Affinity Photo"),
                        (b"Paint.NET",       "Paint.NET"),
                    ]
                    for sig, name in suspicious_sw:
                        if sig in app1:
                            result["edit_software"] = name
                            result["is_suspicious"] = True
                            result["flags"].append(f"Edited with {name}")
                            break
                    # Check for missing creation timestamp (edited images often lose it)
                    if b"DateTimeOriginal" not in app1 and b"DateTime\x00" not in app1:
                        result["flags"].append("No original timestamp in EXIF")
                break
            elif marker in (b"\xff\xd9", b"\xff\xda"):
                break
            else:
                if i + 3 < len(img_bytes):
                    try:
                        length = struct.unpack(">H", img_bytes[i+2:i+4])[0]
                        i += 2 + length
                    except Exception:
                        break
                else:
                    break

    elif img_bytes[:4] == b"\x89PNG":
        result["format"] = "PNG"
        # PNG with editing chunks
        if b"Adobe" in img_bytes[:1024] or b"GIMP" in img_bytes[:1024]:
            result["is_suspicious"] = True
            result["flags"].append("Editing software signature in PNG metadata")

    return result


# ═══════════════════════════════════════════════════════════════════════════════
# MASTER RUNNER
# ═══════════════════════════════════════════════════════════════════════════════
def run_advanced_forensics(
    pil: Image.Image,
    img_bytes: Optional[bytes] = None,
    ocr_blocks: Optional[List[TextBlock]] = None,
) -> dict:
    """Run all advanced forensic checks. Returns combined result dict."""
    rgb  = np.array(pil.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    log.info(f"Advanced forensics on {pil.size[0]}x{pil.size[1]} image")

    ela    = ela_analysis(pil)
    clone  = clone_detection(gray)
    noise  = noise_inconsistency(rgb)
    fft    = fft_analysis(gray)
    exif   = exif_check(img_bytes or b"") if img_bytes else {"format": "unknown", "has_exif": False, "flags": []}
    font_check = detect_font_inconsistency(ocr_blocks or [])

    critical_boxes: List[Tuple[float, float, float, float]] = []
    for b in (ocr_blocks or []):
        if _is_critical_text(b.text):
            critical_boxes.append((float(b.x), float(b.y), float(b.x + b.w), float(b.y + b.h)))

    clone_overlap_critical = False
    for box_a, box_b in clone.get("match_pairs", []):
        if clone_overlap_critical:
            break
        ra = tuple(float(v) for v in box_a)
        rb = tuple(float(v) for v in box_b)
        for cb in critical_boxes:
            if _rect_overlap(ra, cb) > 0.05 or _rect_overlap(rb, cb) > 0.05:
                clone_overlap_critical = True
                break

    # Aggregate suspicion flags
    manipulation_flags = []
    if ela["is_suspicious"]:
        manipulation_flags.append(
            f"ELA: suspicious region {ela['suspicious_region_pct']:.1f}% of image "
            f"(spatial inconsistency {ela['spatial_inconsistency']:.2f})"
        )
    if clone["is_suspicious"]:
        manipulation_flags.append(
            f"Clone detection: {clone['clone_ratio']*100:.1f}% duplicate blocks detected"
        )
    if clone_overlap_critical:
        manipulation_flags.append("Clone regions overlap critical text fields")
    if noise["is_suspicious"]:
        manipulation_flags.append(
            f"Noise inconsistency: score {noise['inconsistency_score']:.2f} "
            f"(spliced regions suspected)"
        )
    if fft["is_suspicious"]:
        manipulation_flags.append(
            f"FFT: periodic spike pattern detected "
            f"({fft['fft_spike_ratio']*100:.2f}% spike pixels)"
        )
    for flag in exif.get("flags", []):
        manipulation_flags.append(f"EXIF: {flag}")

    manipulation_score = min(100, len(manipulation_flags) * 25)
    # Harden only when critical overlap exists; otherwise keep as softer manipulation warning.
    is_manipulated = clone_overlap_critical and len(manipulation_flags) >= 2

    log.info(f"Advanced forensics: {len(manipulation_flags)} signals, score={manipulation_score}, manipulated={is_manipulated}")

    return {
        "ela":                 ela,
        "clone":               clone,
        "noise":               noise,
        "fft":                 fft,
        "exif":                exif,
        "font_inconsistent":   font_check.get("font_inconsistent", False),
        "font_suspicious_lines": font_check.get("suspicious_lines", 0),
        "clone_overlaps_critical_field": clone_overlap_critical,
        "manipulation_flags":  manipulation_flags,
        "manipulation_score":  manipulation_score,
        "is_manipulated":      is_manipulated,
    }

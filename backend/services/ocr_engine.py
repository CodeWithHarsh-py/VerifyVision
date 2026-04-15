# backend/services/ocr_engine.py
# Advanced OCR engine with ID-document-specific preprocessing

import io, os, time, logging, math, json
from pathlib import Path
from typing import List, Optional, Callable, Tuple, Dict, Any

import cv2
import numpy as np
from PIL import Image

from core.config import settings
from models.schemas import TextBlock, PageResult, FileResult
from services.cleaner import parse_paddle_result, process_blocks, simple_clean

log = logging.getLogger("ocr.engine")

os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ["FLAGS_use_mkldnn"] = "0"

_engines: dict = {}


def _dbg_log(location: str, message: str, data: Dict[str, Any], hypothesis_id: str, run_id: str = "pre-fix") -> None:
    log_path = Path(__file__).resolve().parents[2] / "debug-d67cb8.log"
    payload = {
        "sessionId": "d67cb8",
        "runId": run_id,
        "hypothesisId": hypothesis_id,
        "location": location,
        "message": message,
        "data": data,
        "timestamp": int(time.time() * 1000),
    }
    try:
        with open(log_path, "a", encoding="utf-8") as fp:
            fp.write(json.dumps(payload, ensure_ascii=True) + "\n")
    except Exception:
        pass


def get_engine(lang: str):
    if lang not in _engines:
        log.info(f"Initialising PaddleOCR (lang={lang})")
        from paddleocr import PaddleOCR
        _engines[lang] = PaddleOCR(
            use_angle_cls=True,
            lang=lang,
            use_gpu=settings.OCR_USE_GPU,
            show_log=False,
            enable_mkldnn=False,
            det_db_thresh=0.3,          # lower = detect more text regions
            det_db_box_thresh=0.5,
            det_db_unclip_ratio=2.0,    # larger = bigger bounding boxes
            rec_batch_num=6,
        )
        log.info("PaddleOCR ready")
    return _engines[lang]


# ── PDF → PIL ────────────────────────────────────────────────────────────────
def pdf_to_images(data: bytes, dpi: int = 300) -> List[Image.Image]:
    try:
        from pdf2image import convert_from_bytes
        imgs = convert_from_bytes(data, dpi=dpi)
        log.info(f"PDF: {len(imgs)} page(s) at {dpi} DPI")
        return imgs
    except ImportError:
        raise RuntimeError("pdf2image not installed")
    except Exception as e:
        raise RuntimeError(f"PDF conversion failed: {e}") from e


# ══════════════════════════════════════════════════════════════════════════════
# ADVANCED PREPROCESSING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def _to_bgr(pil: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)


def _to_3ch(gray: np.ndarray) -> np.ndarray:
    if gray.ndim == 2:
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return gray


# ── 1. Perspective correction ─────────────────────────────────────────────────
def _perspective_correct(img: np.ndarray) -> np.ndarray:
    """
    Detect document edges and dewarp.
    Handles phone photos taken at an angle.
    """
    h, w = img.shape[:2]
    gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged   = cv2.Canny(blurred, 30, 120)

    # Dilate edges to close gaps
    kernel = np.ones((3, 3), np.uint8)
    edged  = cv2.dilate(edged, kernel, iterations=1)

    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img

    # Need contour that covers >25% of image area
    min_area = h * w * 0.25
    doc_contour = None
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(c) < min_area:
            break
        peri   = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            doc_contour = approx
            break

    if doc_contour is None:
        return img

    pts = doc_contour.reshape(4, 2).astype(np.float32)

    # Order corners: TL, TR, BR, BL
    rect = np.zeros((4, 2), dtype=np.float32)
    s        = pts.sum(axis=1)
    rect[0]  = pts[np.argmin(s)]
    rect[2]  = pts[np.argmax(s)]
    diff     = np.diff(pts, axis=1)
    rect[1]  = pts[np.argmin(diff)]
    rect[3]  = pts[np.argmax(diff)]

    w_out = int(max(
        np.linalg.norm(rect[0] - rect[1]),
        np.linalg.norm(rect[2] - rect[3])
    ))
    h_out = int(max(
        np.linalg.norm(rect[0] - rect[3]),
        np.linalg.norm(rect[1] - rect[2])
    ))

    if w_out < 200 or h_out < 100:
        return img

    dst = np.array([[0, 0], [w_out-1, 0], [w_out-1, h_out-1], [0, h_out-1]],
                   dtype=np.float32)
    M       = cv2.getPerspectiveTransform(rect, dst)
    warped  = cv2.warpPerspective(img, M, (w_out, h_out))
    log.debug(f"Perspective corrected: {w}x{h} → {w_out}x{h_out}")
    return warped


# ── 2. Upscale ────────────────────────────────────────────────────────────────
def _upscale(img: np.ndarray, target_w: int = 2560) -> np.ndarray:
    h, w = img.shape[:2]
    if w >= target_w:
        return img
    scale = target_w / w
    out   = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    log.debug(f"Upscaled {w}→{out.shape[1]}px ({scale:.1f}x)")
    return out


# ── 3. Shadow / uneven-lighting removal ───────────────────────────────────────
def _remove_shadow(gray: np.ndarray) -> np.ndarray:
    """
    Divide by morphological dilation (background estimate).
    Removes shadows from phone flash, finger shade, etc.
    """
    kernel  = np.ones((51, 51), np.uint8)
    dilated = cv2.dilate(gray, kernel)
    norm    = cv2.divide(gray, dilated, scale=255)
    return norm


# ── 4. Deskew ─────────────────────────────────────────────────────────────────
def _deskew(gray: np.ndarray) -> np.ndarray:
    try:
        h, w = gray.shape

        # Ensure uint8 for Hough/Canny
        g8 = gray
        if g8.dtype != np.uint8:
            g8 = np.clip(g8, 0, 255).astype(np.uint8)

        blur = cv2.GaussianBlur(g8, (3, 3), 0)
        _, bw = cv2.threshold(blur, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        edges = cv2.Canny(bw, 50, 150, apertureSize=3)

        min_line_len = max(30, int(min(h, w) * 0.20))
        lines = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180,
            threshold=max(40, int(min(h, w) * 0.05)),
            minLineLength=min_line_len,
            maxLineGap=15,
        )
        if lines is None or len(lines) < 10:
            return gray

        angles: List[float] = []
        for x1, y1, x2, y2 in lines[:, 0, :]:
            dx = float(x2 - x1)
            dy = float(y2 - y1)
            if abs(dx) < 1.0:
                continue
            ang = math.degrees(math.atan2(dy, dx))
            # Keep near-horizontal text-line candidates
            if abs(ang) <= 45.0:
                angles.append(ang)

        if len(angles) < 5:
            return gray

        dominant_angle = float(np.median(angles))
        rotation = -dominant_angle

        if abs(rotation) <= 0.5 or abs(rotation) > 20:
            return gray

        M = cv2.getRotationMatrix2D((w // 2, h // 2), rotation, 1.0)
        out = cv2.warpAffine(
            gray, M, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        log.debug(f"Deskewed {rotation:.2f}°")
        return out
    except Exception as e:
        log.warning(f"Deskew skipped: {e}")
        return gray


# ── 5. CLAHE ──────────────────────────────────────────────────────────────────
def _clahe(gray: np.ndarray, clip: float = 2.0) -> np.ndarray:
    c = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    return c.apply(gray)


# ── 6. Unsharp mask ───────────────────────────────────────────────────────────
def _unsharp(gray: np.ndarray, sigma: float = 3.0, strength: float = 1.8) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (0, 0), sigma)
    return np.clip(cv2.addWeighted(gray, strength, blurred, -(strength - 1), 0),
                   0, 255).astype(np.uint8)


# ── 7. Denoise ────────────────────────────────────────────────────────────────
def _denoise(gray: np.ndarray) -> np.ndarray:
    return cv2.fastNlMeansDenoising(gray, None, h=8,
                                    templateWindowSize=7, searchWindowSize=21)


# ── 8. Adaptive threshold ─────────────────────────────────────────────────────
def _adaptive_thresh(gray: np.ndarray) -> np.ndarray:
    return cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 10
    )


# ── 9. Otsu binarize ─────────────────────────────────────────────────────────
def _otsu(gray: np.ndarray) -> np.ndarray:
    _, out = cv2.threshold(gray, 0, 255,
                           cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return out


def _bilateral(gray: np.ndarray) -> np.ndarray:
    g8 = gray
    if g8.dtype != np.uint8:
        g8 = np.clip(g8, 0, 255).astype(np.uint8)
    return cv2.bilateralFilter(g8, d=9, sigmaColor=75, sigmaSpace=75)


def _contrast_stretch(gray: np.ndarray) -> np.ndarray:
    g8 = gray
    if g8.dtype != np.uint8:
        g8 = np.clip(g8, 0, 255).astype(np.uint8)
    g = g8.astype(np.float32)
    mn = float(np.min(g))
    mx = float(np.max(g))
    if mx - mn < 1.0:
        return g8
    out = (g - mn) / (mx - mn) * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def _variant_maps(img: np.ndarray) -> dict:
    """Shared preprocessing from perspective-corrected BGR image."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    shadow = _remove_shadow(gray)
    deskewed = _deskew(shadow)
    clahe_img  = _clahe(deskewed, clip=2.0)
    clahe_hi   = _clahe(deskewed, clip=3.5)
    sharp      = _unsharp(clahe_img, sigma=3.0, strength=1.8)
    sharp_hi   = _unsharp(deskewed, sigma=2.0, strength=2.2)
    denoised   = _denoise(clahe_img)
    adaptive   = _adaptive_thresh(denoised)
    otsu_img   = _otsu(denoised)
    inv        = cv2.bitwise_not(denoised)
    inv_clahe  = _clahe(cv2.bitwise_not(deskewed), clip=2.5)
    inv_sharp  = _unsharp(inv_clahe, sigma=2.0, strength=1.8)
    bilateral  = _bilateral(clahe_img)
    contrast_stretch = _contrast_stretch(denoised)
    color_clahe = img.copy()
    lab = cv2.cvtColor(color_clahe, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    color_clahe = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    return {
        "color_clahe": color_clahe,
        "sharp":       _to_3ch(sharp),
        "sharp_hi":    _to_3ch(sharp_hi),
        "denoised":    _to_3ch(denoised),
        "clahe":       _to_3ch(clahe_img),
        "clahe_hi":    _to_3ch(clahe_hi),
        "adaptive":    _to_3ch(adaptive),
        "bilateral":   _to_3ch(bilateral),
        "contrast_stretch": _to_3ch(contrast_stretch),
        "otsu":        _to_3ch(otsu_img),
        "shadow_norm": _to_3ch(shadow),
        "inv_sharp":   _to_3ch(inv_sharp),
        "inverted":    _to_3ch(inv),
    }


VARIANT_ORDER_FULL: List[str] = [
    "color_clahe",
    "sharp", "sharp_hi",
    "denoised",
    "clahe", "clahe_hi",
    "bilateral",
    "adaptive",
    "contrast_stretch",
    "otsu",
    "shadow_norm",
    "inv_sharp",
    "inverted",
]

VARIANT_ORDER_FAST: List[str] = [
    "clahe",
    "bilateral",
    "denoised",
    "adaptive",
    "contrast_stretch",
    "sharp",
    "sharp_hi",
]

DOC_TYPE_VARIANT_MAP: Dict[str, List[str]] = {
    # Priorities are applied only after first pass (raw + clahe).
    "aadhaar": ["bilateral", "clahe_hi", "denoised", "sharp_hi"],
    "pan": ["adaptive", "contrast_stretch", "denoised", "sharp"],
    "driving_licence": ["clahe_hi", "sharp_hi", "sharp", "denoised"],
    "electricity_bill": ["denoised", "adaptive", "otsu", "shadow_norm"],
    # Phase 4 doc types — included as string keys so phase 1 compiles now.
    "marksheet_10": ["sharp_hi", "sharp", "otsu", "shadow_norm"],
    "marksheet_12": ["sharp_hi", "sharp", "otsu", "shadow_norm"],
    "bank_passbook": ["adaptive", "denoised", "otsu", "shadow_norm"],
}


def build_variants(pil: Image.Image, target_w: Optional[int] = None, fast: bool = False) -> List[tuple]:
    """
    Returns list of (name, bgr_array) preprocessing variants.
    If fast=True, a small subset is returned first for latency.
    """
    img = _to_bgr(pil)
    try:
        img = _perspective_correct(img)
    except Exception as e:
        log.warning(f"Perspective correction skipped: {e}")

    tw = target_w if target_w is not None else settings.OCR_MAX_TARGET_WIDTH
    tw = min(tw, settings.OCR_MAX_TARGET_WIDTH)
    img = _upscale(img, target_w=tw)

    vm = _variant_maps(img)
    keys = VARIANT_ORDER_FAST if fast else VARIANT_ORDER_FULL
    variant_list = [(k, vm[k]) for k in keys if k in vm]
    if settings.OCR_RAW_VARIANT_FIRST:
        raw = np.array(img, dtype=np.uint8)
        variant_list = [("raw", raw)] + variant_list
    return variant_list


# ══════════════════════════════════════════════════════════════════════════════
# OCR RUNNER
# ══════════════════════════════════════════════════════════════════════════════

def _run_variant_batch(
    engine,
    variants: List[Tuple[str, np.ndarray]],
    page_num: int,
    img_w_orig: float,
    target_w_used: int,
    log_emit,
) -> Tuple[float, List[TextBlock], str, List[TextBlock], List[TextBlock]]:
    def _rect_iou(a: TextBlock, b: TextBlock) -> float:
        ax1, ay1, ax2, ay2 = a.x, a.y, a.x + a.w, a.y + a.h
        bx1, by1, bx2, by2 = b.x, b.y, b.x + b.w, b.y + b.h
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0.0:
            return 0.0
        ua = (ax2 - ax1) * (ay2 - ay1)
        ub = (bx2 - bx1) * (by2 - by1)
        denom = ua + ub - inter
        if denom <= 0.0:
            return 0.0
        return float(inter / denom)

    def _merge_blocks_confidence(
        existing: List[TextBlock],
        incoming: List[TextBlock],
        *,
        iou_thr: float = 0.20,
        skip_add_if_iou: float = 0.10,
    ) -> List[TextBlock]:
        if not incoming:
            return existing
        merged = existing
        for inc in incoming:
            best_iou = 0.0
            best_idx = None
            for idx, ex in enumerate(merged):
                iou = _rect_iou(inc, ex)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_idx is not None and best_iou >= iou_thr:
                if inc.confidence > merged[best_idx].confidence:
                    merged[best_idx] = inc
            else:
                if best_idx is not None and best_iou >= skip_add_if_iou:
                    continue
                merged.append(inc)
        return merged

    def _ocr_variant_no_log(arr: np.ndarray) -> Tuple[float, List[TextBlock]]:
        result = engine.ocr(arr, cls=True)
        if not result or result[0] is None or len(result[0]) == 0:
            return -1.0, []
        blocks = parse_paddle_result(result, page=page_num)
        if not blocks:
            return -1.0, []
        avg = sum(b.confidence for b in blocks) / len(blocks)
        return float(avg), blocks

    variant_dict: Dict[str, np.ndarray] = {n: a for n, a in variants}

    parallel_keys: List[str] = []
    if "raw" in variant_dict:
        parallel_keys.append("raw")
    if "clahe" in variant_dict:
        parallel_keys.append("clahe")
    parallel_keys = parallel_keys[:2]

    all_parallel: Dict[str, Dict[str, Any]] = {}
    raw_snap: List[TextBlock] = []

    best_conf = -1.0
    best_blocks: List[TextBlock] = []
    best_name = ""

    # ── 1) First-pass (raw + clahe) ─────────────────────────────────────────
    if len(parallel_keys) == 2:
        results: List[Tuple[str, float, List[TextBlock], List[TextBlock]]] = []
        # PaddleOCR predictor usage is not thread-safe in this process;
        # running variants in parallel causes intermittent tensor/runtime errors.
        for k in parallel_keys:
            arr = variant_dict[k]
            try:
                avg, blocks = _ocr_variant_no_log(arr)
                raw_copy = [b.model_copy(deep=True) for b in blocks] if k == "raw" else []
                results.append((k, avg, blocks, raw_copy))
            except Exception as e:
                _dbg_log(
                    location="ocr_engine.py:_run_variant_batch",
                    message="First-pass OCR variant failed",
                    data={"error": str(e), "variant": k, "page_num": page_num},
                    hypothesis_id="H4",
                )
                log_emit(f"First-pass OCR [{k}] failed: {e}", "warn")

        for name, avg, blocks, raw_copy in results:
            if not blocks:
                continue
            if name == "raw":
                raw_snap = raw_copy
            log_emit(f"  [{name}] → {len(blocks)} blocks  conf={avg*100:.1f}%", "ok")
            all_parallel[name] = {"avg": float(avg), "blocks": blocks}
            if avg > best_conf:
                best_conf = float(avg)
                best_blocks = blocks
                best_name = name

    else:
        for name in parallel_keys:
            arr = variant_dict[name]
            log_emit(f"  Trying [{name}]...", "dim")
            try:
                avg, blocks = _ocr_variant_no_log(arr)
                if not blocks:
                    log_emit(f"  [{name}] → no text", "warn")
                    continue
                if name == "raw":
                    raw_snap = [b.model_copy(deep=True) for b in blocks]
                log_emit(f"  [{name}] → {len(blocks)} blocks  conf={avg*100:.1f}%", "ok")
                all_parallel[name] = {"avg": float(avg), "blocks": blocks}
                if avg > best_conf:
                    best_conf = float(avg)
                    best_blocks = blocks
                    best_name = name
            except Exception as e:
                log_emit(f"  [{name}] error: {e}", "warn")

    # Confidence-weighted merge across parallel results
    merged_blocks: List[TextBlock] = []
    for info in all_parallel.values():
        merged_blocks = _merge_blocks_confidence(merged_blocks, info.get("blocks") or [])

    # ── 2) Smart variant selection after first-pass OCR ────────────────────
    doc_type_key: Optional[str] = None
    if merged_blocks:
        try:
            initial_text = simple_clean("\n".join(b.text for b in merged_blocks))
            from services.extractor import detect_doc_type
            dt = detect_doc_type(initial_text)
            doc_type_key = dt.value if hasattr(dt, "value") else str(dt)
        except Exception as e:
            log_emit(f"Doc type detection failed: {e}", "warn")
            doc_type_key = None

    tried = set(parallel_keys)
    remaining_keys: List[str] = []
    if doc_type_key == "unknown" or doc_type_key is None:
        remaining_keys = [k for k in VARIANT_ORDER_FULL if k not in tried and k in variant_dict]
    else:
        priority = DOC_TYPE_VARIANT_MAP.get(doc_type_key, [])
        remaining_keys = [k for k in priority if k not in tried and k in variant_dict]
        remaining_keys.extend(
            k for k in VARIANT_ORDER_FULL
            if k not in tried and k not in priority and k in variant_dict
        )

    # ── 3) Only run remaining variants if both parallel conf are low ───────
    run_remaining = True
    if settings.FAST_OCR and all_parallel:
        parallel_confs = [info["avg"] for info in all_parallel.values() if "avg" in info]
        if parallel_confs:
            run_remaining = all(c < settings.OCR_EARLY_EXIT_CONF for c in parallel_confs)

    if run_remaining and remaining_keys:
        for name in remaining_keys:
            arr = variant_dict[name]
            log_emit(f"  Trying [{name}]...", "dim")
            try:
                avg, blocks = _ocr_variant_no_log(arr)
                if not blocks:
                    log_emit(f"  [{name}] → no text", "warn")
                    continue
                log_emit(f"  [{name}] → {len(blocks)} blocks  conf={avg*100:.1f}%", "ok")
                merged_blocks = _merge_blocks_confidence(merged_blocks, blocks)
                if avg > best_conf:
                    best_conf = float(avg)
                    best_blocks = blocks
                    best_name = name
                if settings.FAST_OCR and avg >= settings.OCR_EARLY_EXIT_CONF:
                    log_emit(f"  Early exit — conf ≥ {settings.OCR_EARLY_EXIT_CONF:.0%}", "ok")
                    break
            except Exception as e:
                log_emit(f"  [{name}] error: {e}", "warn")

    # ── 4) Scale blocks to original width/height space ───────────────────────
    scale = img_w_orig / target_w_used if img_w_orig < target_w_used else 1.0
    for b in merged_blocks:
        b.x *= scale
        b.y *= scale
        b.w *= scale
        b.h *= scale
    for b in raw_snap:
        b.x *= scale
        b.y *= scale
        b.w *= scale
        b.h *= scale

    return best_conf, best_blocks, best_name, raw_snap, merged_blocks


def ocr_page(
    pil:      Image.Image,
    lang:     str,
    page_num: int = 0,
    emit:     Optional[Callable] = None,
) -> PageResult:

    def log_emit(msg: str, level: str = "info"):
        getattr(log, {"ok":"info","warn":"warning","err":"error","dim":"debug"}.get(level,"info"))(msg)
        if emit:
            emit(msg, level)

    engine = get_engine(lang)
    img_w = float(pil.size[0])
    target_w = settings.OCR_TARGET_WIDTH if settings.FAST_OCR else settings.OCR_MAX_TARGET_WIDTH

    log_emit(
        f"Page {page_num+1}: {pil.size[0]}x{pil.size[1]}px — "
        f"{'fast' if settings.FAST_OCR else 'quality'} tier (target_w={target_w})",
        "info",
    )

    best_conf: float = -1.0
    best_blocks: List[TextBlock] = []
    best_name: str = ""
    merged_blocks: List[TextBlock] = []

    if settings.FAST_OCR:
        variants_fast = build_variants(pil, target_w=target_w, fast=True)
        best_conf, best_blocks, best_name, raw_blocks, merged_blocks = _run_variant_batch(
            engine, variants_fast, page_num, img_w, target_w, log_emit,
        )
        wc = sum(len(b.text.split()) for b in best_blocks)
        # Policy: expensive full-variant pass only when fast tier is weak (low word count OR low confidence).
        need_full_retry = (
            (best_conf < settings.OCR_RETRY_MAX_AVG_CONF)
            or (wc < settings.OCR_RETRY_MIN_WORDS)
        )
        if need_full_retry and settings.OCR_RETRY_ON_WEAK:
            log_emit(
                "OCR retry — full variant set "
                f"(words={wc}, min={settings.OCR_RETRY_MIN_WORDS}; "
                f"conf={best_conf:.2f}, min={settings.OCR_RETRY_MAX_AVG_CONF:.2f})",
                "warn",
            )
            variants_full = build_variants(pil, target_w=settings.OCR_MAX_TARGET_WIDTH, fast=False)
            bf_conf, bf_blocks, bf_nm, bf_raw, bf_merged = _run_variant_batch(
                engine, variants_full, page_num, img_w, settings.OCR_MAX_TARGET_WIDTH, log_emit,
            )
            if bf_conf > best_conf or not best_blocks:
                best_conf, best_blocks, best_name = bf_conf, bf_blocks, bf_nm
                raw_blocks = bf_raw
                merged_blocks = bf_merged
                target_w = settings.OCR_MAX_TARGET_WIDTH
    else:
        variants = build_variants(pil, target_w=settings.OCR_MAX_TARGET_WIDTH, fast=False)
        best_conf, best_blocks, best_name, raw_blocks, merged_blocks = _run_variant_batch(
            engine, variants, page_num, img_w, settings.OCR_MAX_TARGET_WIDTH, log_emit,
        )

    if not merged_blocks:
        log_emit("No text found on this page", "warn")
        return PageResult(page_num=page_num + 1, text="", text_raw="", confidence=0.0)

    log_emit(f"Best variant: [{best_name}]  conf={best_conf*100:.1f}%", "ok")

    cleaned, sections = process_blocks(merged_blocks, img_w)

    if not cleaned.strip():
        log_emit("Layout processing empty — raw join fallback", "warn")
        cleaned  = simple_clean("\n".join(b.text for b in merged_blocks))
        sections = [cleaned]

    if raw_blocks:
        text_raw = simple_clean("\n".join(b.text for b in raw_blocks))
    else:
        text_raw = simple_clean("\n".join(b.text for b in best_blocks))

    low_conf = sum(1 for b in merged_blocks if b.confidence < settings.OCR_CONF_THRESHOLD)

    return PageResult(
        page_num        = page_num + 1,
        text            = cleaned,
        text_raw        = text_raw,
        sections        = sections,
        blocks          = merged_blocks,
        confidence      = best_conf,
        best_mode       = best_name,
        low_conf_blocks = low_conf,
    )


def ocr_file(
    data:     bytes,
    filename: str,
    lang:     str,
    emit:     Optional[Callable] = None,
    pil_images: Optional[List[Image.Image]] = None,
) -> FileResult:

    def log_emit(msg: str, level: str = "info"):
        getattr(log, {"ok":"info","warn":"warning","err":"error","dim":"debug"}.get(level,"info"))(msg)
        if emit:
            emit(msg, level)

    ext    = Path(filename).suffix.lower()
    result = FileResult(
        filename  = filename,
        file_type = "pdf" if ext == ".pdf" else "image",
    )
    t0 = time.time()

    try:
        if ext == ".pdf":
            if pil_images is None:
                dpi = settings.OCR_FAST_DPI if settings.FAST_OCR else settings.OCR_QUALITY_DPI
                log_emit(f"PDF detected — converting at {dpi} DPI", "info")
                pil_images = pdf_to_images(data, dpi=dpi)
            if len(pil_images) > settings.MAX_PDF_PAGES:
                log_emit(f"Truncating PDF to first {settings.MAX_PDF_PAGES} pages", "warn")
                pil_images = pil_images[: settings.MAX_PDF_PAGES]
        else:
            if pil_images is None:
                pil_images = [Image.open(io.BytesIO(data)).convert("RGB")]
    except Exception as e:
        msg = f"File open failed: {e}"
        log_emit(msg, "err")
        result.errors.append(msg)
        return result

    result.page_count = len(pil_images)
    log_emit(f"Processing {len(pil_images)} page(s): {filename}", "info")

    all_text:     List[str]   = []
    all_text_raw: List[str]   = []
    all_confs:    List[float] = []

    for i, pil in enumerate(pil_images):
        log_emit(f"── Page {i+1}/{len(pil_images)} ──", "info")
        try:
            page_res = ocr_page(pil, lang, page_num=i, emit=emit)
            result.pages.append(page_res)
            prefix = f"[Page {i+1}]\n" if len(pil_images) > 1 else ""
            if page_res.text.strip():
                all_text.append(prefix + page_res.text)
            if page_res.text_raw.strip():
                all_text_raw.append(prefix + page_res.text_raw)
            all_confs.append(page_res.confidence)
        except Exception as e:
            msg = f"Page {i+1} failed: {e}"
            log_emit(msg, "err")
            result.errors.append(msg)

    result.full_text      = "\n\n".join(all_text)
    result.full_text_raw  = "\n\n".join(all_text_raw)
    result.avg_confidence = sum(all_confs) / len(all_confs) if all_confs else 0.0
    result.sections       = [s for p in result.pages for s in p.sections]
    result.processing_ms  = int((time.time() - t0) * 1000)

    log_emit(
        f"OCR complete: {len(pil_images)}p, "
        f"{len(result.full_text.split())} words, "
        f"conf={result.avg_confidence*100:.1f}%, "
        f"{result.processing_ms}ms",
        "ok"
    )
    return result

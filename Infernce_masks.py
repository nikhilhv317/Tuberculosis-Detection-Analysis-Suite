import os
import cv2
import torch
import numpy as np
import argparse
from pathlib import Path
from scipy import ndimage
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────
#  CONFIG  (override via CLI args or edit here)
# ─────────────────────────────────────────────────────────────
DEFAULT_INPUT  = r"D:/TB/dataset"
DEFAULT_OUTPUT = r"D:/TB/inference_output"
IMG_SIZE       = (224, 224)
SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

# ── Synced with precompute_masks.py ──
EXPECTED_LUNG_MIN_PCT  = 10.0
EXPECTED_LUNG_MAX_PCT  = 55.0   # raised: up to 55% is anatomically plausible
LUNG_AREA_HARD_CAP_PCT = 60.0   # erode back if mask still exceeds this


# ══════════════════════════════════════════════════════════════
#  LUNG MASK PIPELINE  (identical to precompute_masks.py v3)
# ══════════════════════════════════════════════════════════════

def clahe_enhance(img: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)


def remove_small_components(mask: np.ndarray, min_area_ratio: float = 0.01) -> np.ndarray:
    total    = mask.shape[0] * mask.shape[1]
    min_area = int(total * min_area_ratio)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned  = np.zeros_like(mask)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == lbl] = 255
    return cleaned


def keep_largest_n(mask: np.ndarray, n: int = 2) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(mask)
    areas = stats[1:, cv2.CC_STAT_AREA]
    n     = min(n, len(areas))
    top_n = np.argsort(areas)[-n:] + 1
    return np.isin(labels, top_n).astype(np.uint8) * 255


def fill_holes(mask: np.ndarray) -> np.ndarray:
    return ndimage.binary_fill_holes(mask > 0).astype(np.uint8) * 255


def convex_hull_per_component(mask: np.ndarray) -> np.ndarray:
    num_labels, labels, _, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    result = np.zeros_like(mask)
    for lbl in range(1, num_labels):
        component   = (labels == lbl).astype(np.uint8) * 255
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            hull = cv2.convexHull(cnt)
            cv2.drawContours(result, [hull], -1, 255, thickness=cv2.FILLED)
    return result


def apply_anatomical_ellipse_prior(mask: np.ndarray) -> np.ndarray:
    """
    Intersect mask with a loose anatomical ellipse covering the realistic
    lung field. Clips spurious detections at image borders.
    Tuned for 224×224 PA CXR.
    """
    H, W    = mask.shape
    ellipse = np.zeros((H, W), dtype=np.uint8)
    cx, cy  = W // 2, int(H * 0.46)
    rx, ry  = int(W * 0.43), int(H * 0.42)
    cv2.ellipse(ellipse, (cx, cy), (rx, ry), 0, 0, 360, 255, thickness=cv2.FILLED)
    return cv2.bitwise_and(mask, ellipse)


def erode_to_cap(mask: np.ndarray, cap_pct: float) -> np.ndarray:
    """Progressively erode until mask area ≤ cap_pct (max 20 iterations)."""
    pct = (mask > 0).sum() / mask.size * 100
    if pct <= cap_pct:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for _ in range(20):
        mask = cv2.erode(mask, kernel, iterations=1)
        pct  = (mask > 0).sum() / mask.size * 100
        if pct <= cap_pct:
            break
    return mask


def rescue_low_coverage(img_uint8: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Multi-strategy fallback for dense/bright healthy lung fields where
    Otsu under-detects. Tries triangle threshold, percentile thresholds,
    and aggressive CLAHE. Picks the candidate closest to 25% coverage.
    """
    candidates = [mask]

    # ── A. Triangle threshold ───────────────────────────────────
    blurred = cv2.GaussianBlur(img_uint8, (5, 5), 0)
    _, tri  = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
    candidates.append(cv2.bitwise_not(tri))
    candidates.append(tri)

    # ── B. Manual percentile thresholds ────────────────────────
    for pct_val in [15, 25, 35, 45]:
        thr = int(np.percentile(img_uint8, pct_val))
        _, manual = cv2.threshold(img_uint8, thr, 255, cv2.THRESH_BINARY_INV)
        candidates.append(manual)

    # ── C. Aggressive CLAHE ─────────────────────────────────────
    clahe2    = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4, 4))
    enhanced2 = clahe2.apply(img_uint8)
    blurred2  = cv2.GaussianBlur(enhanced2, (5, 5), 0)
    _, otsu2  = cv2.threshold(blurred2, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    candidates.append(cv2.bitwise_not(otsu2))

    # ── Score candidates ────────────────────────────────────────
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    best_mask, best_score = mask, float("inf")

    for cand in candidates:
        c = cv2.morphologyEx(cand, cv2.MORPH_OPEN, k_open, iterations=2)
        c = remove_small_components(c, min_area_ratio=0.01)
        c = keep_largest_n(c, n=2)
        c = fill_holes(c)
        c = apply_anatomical_ellipse_prior(c)

        cov   = (c > 0).sum() / c.size * 100
        score = abs(cov - 25.0)
        if score < best_score and cov >= EXPECTED_LUNG_MIN_PCT:
            best_mask  = c
            best_score = score

    return best_mask


def generate_lung_mask_from_uint8(img_uint8: np.ndarray) -> np.ndarray:
    """
    Full pipeline — mirrors precompute_masks.py generate_lung_mask() exactly.
    Input : uint8 grayscale [H, W]
    Output: float32 binary mask [H, W]  (0.0 or 1.0)

    Steps
    -----
     1.  CLAHE enhancement
     2.  Gaussian blur
     3.  Otsu threshold + invert  (lungs are dark in PA CXR)
     4.  Morphological open
     5.  Remove small blobs
     6.  Keep top-2 components   (left + right lobe)
     7.  Fill holes
     8.  Convex hull per lobe
     9.  Anatomical ellipse prior
    10.  Hard-cap erosion         (force <= 60%)
    11.  Mild dilation
    12.  Low-coverage rescue      (multi-strategy fallback)
    13.  Final morphological close
    """
    # 1. CLAHE
    enhanced = clahe_enhance(img_uint8)

    # 2. Gaussian blur
    blurred  = cv2.GaussianBlur(enhanced, (5, 5), 0)

    # 3. Otsu + invert
    _, otsu  = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask     = cv2.bitwise_not(otsu)

    # 4. Morphological open
    k_open   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask     = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open, iterations=2)

    # 5. Remove small components
    mask     = remove_small_components(mask, min_area_ratio=0.01)

    # 6. Keep top-2 lobes
    mask     = keep_largest_n(mask, n=2)

    # 7. Fill holes
    mask     = fill_holes(mask)

    # 8. Convex hull per lobe
    mask     = convex_hull_per_component(mask)

    # 9. Anatomical ellipse prior
    mask     = apply_anatomical_ellipse_prior(mask)

    # 10. Hard-cap erosion
    mask     = erode_to_cap(mask, cap_pct=LUNG_AREA_HARD_CAP_PCT)

    # 11. Mild dilation
    k_dil    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask     = cv2.dilate(mask, k_dil, iterations=1)

    # 12. Low-coverage rescue
    cov = (mask > 0).sum() / mask.size * 100
    if cov < EXPECTED_LUNG_MIN_PCT:
        mask = rescue_low_coverage(img_uint8, mask)

    # 13. Final close
    k_close  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask     = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=2)

    return (mask > 0).astype(np.float32)


# ══════════════════════════════════════════════════════════════
#  VISUALISATION HELPERS
# ══════════════════════════════════════════════════════════════

def make_overlay(img_uint8: np.ndarray, mask_float: np.ndarray,
                 alpha: float = 0.35) -> np.ndarray:
    """
    Green semi-transparent overlay of the lung mask on the original image.
    img_uint8 : [H, W]  uint8 grayscale
    mask_float: [H, W]  float32  0/1
    Returns   : [H, W, 3] uint8 BGR
    """
    bgr   = cv2.cvtColor(img_uint8, cv2.COLOR_GRAY2BGR)
    green = np.zeros_like(bgr)
    green[:, :, 1] = 255

    mask_3ch = np.stack([mask_float] * 3, axis=-1)
    overlay  = np.where(mask_3ch > 0.5,
                        cv2.addWeighted(bgr, 1 - alpha, green, alpha, 0),
                        bgr).astype(np.uint8)

    mask_u8     = (mask_float * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)

    return overlay


def make_three_panel(original: np.ndarray,
                     overlay: np.ndarray,
                     mask_float: np.ndarray,
                     coverage_pct: float) -> np.ndarray:
    """
    Returns a single wide image:  [Original | Overlay | Mask]
    Adds a title bar showing coverage and range status.
    """
    H, W = original.shape

    p1 = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
    p2 = overlay
    p3 = cv2.cvtColor((mask_float * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    sep   = np.full((H, 4, 3), 200, dtype=np.uint8)
    panel = np.concatenate([p1, sep, p2, sep, p3], axis=1)

    # Panel labels
    font   = cv2.FONT_HERSHEY_SIMPLEX
    scale  = max(0.4, W / 600)
    labels = ["Original", f"Lung Overlay ({coverage_pct:.1f}%)", "Mask"]
    x_pos  = [10, W + 14, 2 * W + 18]
    for txt, x in zip(labels, x_pos):
        cv2.putText(panel, txt, (x, H - 8), font, scale, (50, 50, 50),   2, cv2.LINE_AA)
        cv2.putText(panel, txt, (x, H - 8), font, scale, (200, 200, 200), 1, cv2.LINE_AA)

    # Title bar
    title_bar = np.zeros((26, panel.shape[1], 3), dtype=np.uint8)
    in_range  = EXPECTED_LUNG_MIN_PCT <= coverage_pct <= EXPECTED_LUNG_MAX_PCT
    flag      = "OK" if in_range else "OUT OF RANGE"
    color     = (100, 220, 100) if in_range else (60, 60, 220)   # green / red
    title_txt = (f"Coverage={coverage_pct:.1f}%  "
                 f"[{EXPECTED_LUNG_MIN_PCT}%-{EXPECTED_LUNG_MAX_PCT}%]  {flag}")
    cv2.putText(title_bar, title_txt, (6, 18), font, 0.48, color, 1, cv2.LINE_AA)

    return np.vstack([title_bar, panel])


# ══════════════════════════════════════════════════════════════
#  MAIN INFERENCE LOOP
# ══════════════════════════════════════════════════════════════

def collect_images(input_path: str):
    """Return sorted list of image paths from a file or directory (recursive)."""
    p = Path(input_path)
    if p.is_file():
        return [str(p)] if p.suffix.lower() in SUPPORTED_EXTS else []
    paths = []
    for ext in SUPPORTED_EXTS:
        paths.extend(p.rglob(f"*{ext}"))
        paths.extend(p.rglob(f"*{ext.upper()}"))
    return sorted(set(str(x) for x in paths))


def run_inference(input_path: str, output_dir: str):
    image_paths = collect_images(input_path)
    if not image_paths:
        print(f"[ERROR] No images found in: {input_path}")
        return

    out_root    = Path(output_dir)
    overlay_dir = out_root / "overlays"   # 3-panel visualisation
    mask_dir    = out_root / "masks"      # raw binary mask

    overlay_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True,    exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Input      : {input_path}  ({len(image_paths)} images)")
    print(f"  Output     : {output_dir}")
    print(f"  Thresholds : [{EXPECTED_LUNG_MIN_PCT}%-{EXPECTED_LUNG_MAX_PCT}%]  "
          f"hard-cap={LUNG_AREA_HARD_CAP_PCT}%")
    print(f"{'='*60}\n")

    stats_pct = []
    warn_list = []

    for img_path in tqdm(image_paths, desc="Generating masks", ncols=80):
        # ── Load ───────────────────────────────────────────────
        img_orig = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img_orig is None:
            print(f"  [SKIP] Cannot read: {img_path}")
            continue

        # ── Resize + histogram equalisation (mirrors dataloader) ─
        img_resized = cv2.resize(img_orig, IMG_SIZE, interpolation=cv2.INTER_AREA)
        img_eq      = cv2.equalizeHist(img_resized)

        # ── Generate lung mask ─────────────────────────────────
        mask_float = generate_lung_mask_from_uint8(img_eq)

        # ── Coverage stat ──────────────────────────────────────
        pct = float((mask_float > 0.5).mean() * 100)
        stats_pct.append(pct)
        if pct < EXPECTED_LUNG_MIN_PCT or pct > EXPECTED_LUNG_MAX_PCT:
            warn_list.append((img_path, round(pct, 1)))

        # ── Flatten path → safe filename ───────────────────────
        rel = (Path(img_path).relative_to(Path(input_path))
               if Path(img_path).is_relative_to(Path(input_path))
               else Path(img_path).name)
        flat_stem = str(rel).replace(os.sep, "__").replace("/", "__").rsplit(".", 1)[0]

        # ── Save raw mask ──────────────────────────────────────
        mask_u8 = (mask_float * 255).astype(np.uint8)
        cv2.imwrite(str(mask_dir / f"{flat_stem}_mask.png"), mask_u8)

        # ── Save 3-panel overlay ───────────────────────────────
        overlay     = make_overlay(img_eq, mask_float, alpha=0.35)
        three_panel = make_three_panel(img_eq, overlay, mask_float, pct)
        cv2.imwrite(str(overlay_dir / f"{flat_stem}_overlay.png"), three_panel)

    # ── Summary ────────────────────────────────────────────────
    if not stats_pct:
        print("\n[WARNING] No masks were generated.")
        return

    arr = np.array(stats_pct)
    print(f"\n{'='*60}")
    print(f"  Results saved to  : {output_dir}")
    print(f"  Total processed   : {len(stats_pct)}")
    print(f"\n  Lung area statistics:")
    print(f"    Average : {arr.mean():.1f}%")
    print(f"    Median  : {np.median(arr):.1f}%")
    print(f"    Std     : {arr.std():.1f}%")
    print(f"    Min     : {arr.min():.1f}%")
    print(f"    Max     : {arr.max():.1f}%")

    if warn_list:
        print(f"\n  {len(warn_list)} images outside "
              f"[{EXPECTED_LUNG_MIN_PCT}%-{EXPECTED_LUNG_MAX_PCT}%]:")
        for path, pct in warn_list[:10]:
            print(f"     {Path(path).name}  ->  {pct}%")
        if len(warn_list) > 10:
            print(f"     ... and {len(warn_list) - 10} more.")
    else:
        print("\n  All masks within expected lung-area range.")

    print(f"{'='*60}\n")


# ══════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chest X-ray lung mask inference + visualisation")
    parser.add_argument("--input",  type=str, default=DEFAULT_INPUT,
                        help="Path to input image file or folder (default: D:/TB/dataset)")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT,
                        help="Path to output directory (default: D:/TB/inference_output)")
    args = parser.parse_args()

    run_inference(args.input, args.output)
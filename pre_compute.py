# precompute_masks.py
"""
Precomputes lung masks for train / val / test splits and saves them as
{split}_masks/lung_masks.pt  (dict: global_idx → float32 tensor [H, W])

Improvements over v2
---------------------
  • Low-coverage rescue pipeline  – multi-strategy fallback (triangle threshold,
    percentile thresholds, aggressive CLAHE) for dense/bright healthy lung fields
    that Otsu under-detects.  Replaces simple invert-fallback.
  • Rescue only triggers when coverage < 10%  (no-op for normal images)
  • All other fixes from v2 retained:
      – Anatomical ellipse prior, hard-cap erosion, resume support,
        per-class stats, bad_masks.txt export
"""

import torch
import cv2
import numpy as np
from dataloader import get_dataloaders
from tqdm import tqdm
import os
from pathlib import Path
from scipy import ndimage


# ─────────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────────
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE  = 32
BASE_PATH   = r"D:/TB/dataset"
IMG_SIZE    = (224, 224)

EXPECTED_LUNG_MIN_PCT  = 10.0
EXPECTED_LUNG_MAX_PCT  = 55.0   # raised: up to 55% is anatomically plausible
LUNG_AREA_HARD_CAP_PCT = 60.0   # erode back if mask still exceeds this

CLASS_NAMES = {0: "healthy", 1: "sick", 2: "tb"}


# ══════════════════════════════════════════════════════════════
#  LUNG MASK PIPELINE
# ══════════════════════════════════════════════════════════════

def clahe_enhance(img: np.ndarray) -> np.ndarray:
    """CLAHE — boosts local contrast near lung edges."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)


def remove_small_components(mask: np.ndarray, min_area_ratio: float = 0.01) -> np.ndarray:
    """Drop blobs smaller than min_area_ratio × image area."""
    total    = mask.shape[0] * mask.shape[1]
    min_area = int(total * min_area_ratio)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned  = np.zeros_like(mask)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == lbl] = 255
    return cleaned


def keep_largest_n(mask: np.ndarray, n: int = 2) -> np.ndarray:
    """Keep the N largest connected components (left + right lung)."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(mask)
    areas = stats[1:, cv2.CC_STAT_AREA]
    n     = min(n, len(areas))
    top_n = np.argsort(areas)[-n:] + 1          # +1: skip background label
    return np.isin(labels, top_n).astype(np.uint8) * 255


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill internal holes (rib shadows) with scipy binary_fill_holes."""
    return ndimage.binary_fill_holes(mask > 0).astype(np.uint8) * 255


def convex_hull_per_component(mask: np.ndarray) -> np.ndarray:
    """Convex hull per lobe — smooths outline and fills hilum concavity."""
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
    lung field.  Clips spurious detections at image borders (spine,
    shoulders, diaphragm edges) that inflate the mask area.

    Ellipse parameters (tuned for 224×224 PA CXR):
      centre  : (W//2,  0.46·H)  — slightly above vertical midpoint
      radii   : (0.43·W, 0.42·H) — covers ~85% width × ~84% height
    """
    H, W    = mask.shape
    ellipse = np.zeros((H, W), dtype=np.uint8)
    cx, cy  = W // 2, int(H * 0.46)
    rx, ry  = int(W * 0.43), int(H * 0.42)
    cv2.ellipse(ellipse, (cx, cy), (rx, ry), 0, 0, 360, 255, thickness=cv2.FILLED)
    return cv2.bitwise_and(mask, ellipse)


def erode_to_cap(mask: np.ndarray, cap_pct: float) -> np.ndarray:
    """
    Progressively erode until mask area ≤ cap_pct.
    Uses small 5×5 steps (max 20 iterations) to avoid over-erosion.
    """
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
    Called when initial Otsu mask coverage < EXPECTED_LUNG_MIN_PCT.
    Healthy X-rays often have bright/dense lung fields where Otsu threshold
    sits above the lung intensity, leaving the lungs dark and under-detected.

    Strategy: try progressively lower manual thresholds and pick the best result.
    Also tries triangle thresholding which works better on unimodal histograms.

    Returns the best mask found (by proximity to 25% coverage target).
    """
    candidates = [mask]

    # ── A. Triangle threshold (better for unimodal/bright histograms) ──
    blurred = cv2.GaussianBlur(img_uint8, (5, 5), 0)
    _, tri  = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
    candidates.append(cv2.bitwise_not(tri))
    candidates.append(tri)                          # try both polarities

    # ── B. Manual percentile thresholds (10th–40th percentile steps) ───
    for pct_val in [15, 25, 35, 45]:
        thr = int(np.percentile(img_uint8, pct_val))
        _, manual = cv2.threshold(img_uint8, thr, 255, cv2.THRESH_BINARY_INV)
        candidates.append(manual)

    # ── C. Aggressive CLAHE + lower clip limit ──────────────────────────
    clahe2    = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4, 4))
    enhanced2 = clahe2.apply(img_uint8)
    blurred2  = cv2.GaussianBlur(enhanced2, (5, 5), 0)
    _, otsu2  = cv2.threshold(blurred2, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    candidates.append(cv2.bitwise_not(otsu2))

    # ── Score each candidate after cleanup ──────────────────────────────
    k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    best_mask, best_score = mask, float("inf")

    for cand in candidates:
        # Quick cleanup
        c = cv2.morphologyEx(cand, cv2.MORPH_OPEN, k_open, iterations=2)
        c = remove_small_components(c, min_area_ratio=0.01)
        c = keep_largest_n(c, n=2)
        c = fill_holes(c)
        c = apply_anatomical_ellipse_prior(c)

        cov = (c > 0).sum() / c.size * 100
        # Prefer coverage closest to anatomical target of 25%
        score = abs(cov - 25.0)
        if score < best_score and cov >= EXPECTED_LUNG_MIN_PCT:
            best_mask  = c
            best_score = score

    return best_mask


def generate_lung_mask(img_tensor: torch.Tensor) -> torch.Tensor:
    """
    Full pipeline (tensor in → tensor out).

    Steps
    -----
     1.  Denormalise [-1,1] tensor → uint8
     2.  CLAHE enhancement
     3.  Gaussian blur
     4.  Otsu threshold + invert  (lungs are dark in PA CXR)
     5.  Morphological open       (noise removal)
     6.  Remove small blobs       (< 1% image area)
     7.  Keep top-2 components    (left + right lobe)
     8.  Fill holes               (rib shadows)
     9.  Convex hull per lobe     (smooth + fill hilum)
    10.  Anatomical ellipse prior  (clip borders)
    11.  Hard-cap erosion          (force ≤ 60%)
    12.  Mild dilation             (recover edge pixels)
    13.  Low-coverage rescue       (multi-strategy fallback for dense/bright lungs)
    14.  Final morphological close
    """
    # ── 1. Denormalise ──────────────────────────────────────────
    img_np    = img_tensor.squeeze(0).cpu().numpy()
    img_uint8 = ((img_np + 1.0) / 2.0 * 255).clip(0, 255).astype(np.uint8)

    # ── 2. CLAHE ────────────────────────────────────────────────
    enhanced = clahe_enhance(img_uint8)

    # ── 3. Gaussian blur ────────────────────────────────────────
    blurred  = cv2.GaussianBlur(enhanced, (5, 5), 0)

    # ── 4. Otsu threshold + invert ───────────────────────────────
    _, otsu  = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask     = cv2.bitwise_not(otsu)

    # ── 5. Morphological open ────────────────────────────────────
    k_open   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask     = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open, iterations=2)

    # ── 6. Remove small components ───────────────────────────────
    mask     = remove_small_components(mask, min_area_ratio=0.01)

    # ── 7. Keep top-2 lobes ──────────────────────────────────────
    mask     = keep_largest_n(mask, n=2)

    # ── 8. Fill holes ────────────────────────────────────────────
    mask     = fill_holes(mask)

    # ── 9. Convex hull per lobe ──────────────────────────────────
    mask     = convex_hull_per_component(mask)

    # ── 10. Anatomical ellipse prior ─────────────────────────────
    mask     = apply_anatomical_ellipse_prior(mask)

    # ── 11. Hard-cap erosion ─────────────────────────────────────
    mask     = erode_to_cap(mask, cap_pct=LUNG_AREA_HARD_CAP_PCT)

    # ── 12. Mild dilation ────────────────────────────────────────
    k_dil    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask     = cv2.dilate(mask, k_dil, iterations=1)

    # ── 13. Low-coverage rescue ──────────────────────────────────
    #    Triggered for dense/bright lungs (healthy class) where Otsu
    #    threshold sits above lung intensity and under-detects lung area.
    cov = (mask > 0).sum() / mask.size * 100
    if cov < EXPECTED_LUNG_MIN_PCT:
        mask = rescue_low_coverage(img_uint8, mask)

    # ── 14. Final close ──────────────────────────────────────────
    k_close  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask     = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=2)

    return torch.from_numpy((mask > 0).astype(np.float32))


# ══════════════════════════════════════════════════════════════
#  STATISTICS HELPER
# ══════════════════════════════════════════════════════════════

def print_stats(arr: np.ndarray, label: str = "") -> None:
    tag = f"  [{label:<8}]" if label else "  [overall  ]"
    print(f"{tag}  n={len(arr):>5}  "
          f"avg={arr.mean():5.1f}%  "
          f"med={np.median(arr):5.1f}%  "
          f"std={arr.std():4.1f}%  "
          f"min={arr.min():5.1f}%  "
          f"max={arr.max():5.1f}%")


# ══════════════════════════════════════════════════════════════
#  PRECOMPUTE DRIVER
# ══════════════════════════════════════════════════════════════

def precompute_masks(loader, save_dir: str, split_name: str = "") -> None:
    save_dir  = Path(save_dir)
    save_path = save_dir / "lung_masks.pt"

    # ── Resume: skip if already done ────────────────────────────
    if save_path.exists():
        try:
            existing = torch.load(save_path, map_location="cpu")
            if len(existing) > 0:
                print(f"  [SKIP] {split_name} masks already exist "
                      f"({len(existing)} entries) → {save_path}")
                return
        except Exception:
            print(f"  [WARN] Existing file corrupt, regenerating → {save_path}")

    save_dir.mkdir(parents=True, exist_ok=True)

    mask_dict       = {}
    global_idx      = 0
    all_pcts        = []
    per_class_pcts  = {k: [] for k in CLASS_NAMES}
    warning_records = []                                # (idx, label, pct)

    print(f"\n  Generating masks → {save_path}")

    for imgs, labels in tqdm(loader, desc=f"  {split_name:<5}", ncols=80):
        for i in range(imgs.shape[0]):
            lung_mask = generate_lung_mask(imgs[i])
            mask_dict[global_idx] = lung_mask.contiguous()

            pct   = float((lung_mask > 0.5).float().mean() * 100)
            label = int(labels[i].item())

            all_pcts.append(pct)
            if label in per_class_pcts:
                per_class_pcts[label].append(pct)

            if pct < EXPECTED_LUNG_MIN_PCT or pct > EXPECTED_LUNG_MAX_PCT:
                warning_records.append((global_idx, label, round(pct, 1)))

            global_idx += 1

    # ── Save masks ───────────────────────────────────────────────
    torch.save(mask_dict, save_path)

    # ── Overall stats ────────────────────────────────────────────
    arr = np.array(all_pcts)
    print(f"\n  Saved {len(mask_dict)} masks → {save_path}")
    print(f"\n  ── Lung-area statistics ──────────────────────────")
    print_stats(arr)
    for cls_idx, cls_name in CLASS_NAMES.items():
        cls_arr = np.array(per_class_pcts[cls_idx])
        if len(cls_arr) > 0:
            print_stats(cls_arr, label=cls_name)
        else:
            print(f"  [{cls_name:<8}]  (no samples in this split)")

    # ── Warning summary + export ─────────────────────────────────
    if warning_records:
        print(f"\n  ⚠  {len(warning_records)} masks outside "
              f"[{EXPECTED_LUNG_MIN_PCT}%–{EXPECTED_LUNG_MAX_PCT}%]:")
        for idx, lbl, pct in warning_records[:10]:
            print(f"     #{idx:05d}  class={CLASS_NAMES.get(lbl, lbl):<8}  {pct}%")
        if len(warning_records) > 10:
            print(f"     … and {len(warning_records) - 10} more.")

        warn_txt = save_dir / "bad_masks.txt"
        with open(warn_txt, "w") as f:
            f.write(f"# Bad masks for split: {split_name}\n")
            f.write(f"# Threshold: [{EXPECTED_LUNG_MIN_PCT}%, {EXPECTED_LUNG_MAX_PCT}%]\n")
            f.write(f"# global_idx\tclass\tlung_pct\n")
            for idx, lbl, pct in warning_records:
                f.write(f"{idx}\t{CLASS_NAMES.get(lbl, lbl)}\t{pct}\n")
        print(f"\n  Bad-mask index saved → {warn_txt}")
    else:
        print(f"\n  ✓ All masks within expected range.")


# ══════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Precompute lung masks")
    parser.add_argument("--force", action="store_true",
                        help="Re-generate masks even if .pt files already exist")
    args = parser.parse_args()

    print(f"Using device : {DEVICE}")
    print(f"Base path    : {BASE_PATH}\n")

    # Delete existing .pt files if --force is set
    if args.force:
        for split_name in ("train_masks", "val_masks", "test_masks"):
            pt = Path(BASE_PATH) / split_name / "lung_masks.pt"
            if pt.exists():
                pt.unlink()
                print(f"  [force] Deleted {pt}")
        print()

    PIN = torch.cuda.is_available()   # pin_memory only useful with a GPU

    train_loader, val_loader, test_loader = get_dataloaders(
        base_path=BASE_PATH,
        batch_size=BATCH_SIZE,
        num_workers=8,
        use_equalize=True,
        img_size=IMG_SIZE,
        pin_memory=PIN,
    )

    splits = [
        (train_loader, os.path.join(BASE_PATH, "train_masks"), "train"),
        (val_loader,   os.path.join(BASE_PATH, "val_masks"),   "val"),
        (test_loader,  os.path.join(BASE_PATH, "test_masks"),  "test"),
    ]

    print("Starting lung mask precomputation...")
    print("=" * 60)

    for loader, save_dir, name in splits:
        print(f"\n[ {name.upper()} ]")
        precompute_masks(loader, save_dir, split_name=name)
        print("-" * 60)

    print("\n✓ All lung masks precomputed successfully!")
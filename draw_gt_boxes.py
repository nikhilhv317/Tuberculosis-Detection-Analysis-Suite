"""
draw_gt_boxes.py
=================
Draw COCO-format ground-truth bounding boxes onto a set of test images and
save the annotated copies to disk — so they can be visually compared
side-by-side against your model's predicted detections.

Usage
-----
Either edit ANN_PATH / IMG_DIR / OUT_DIR below and just run:
    python draw_gt_boxes.py

...or override any of them from the command line without touching the file:
    python draw_gt_boxes.py \
        --ann path/to/instances.json \
        --img-dir path/to/test_images \
        --out-dir path/to/gt_visualised

Optional flags
---------------
    --thickness 2        Box line thickness (default: 2)
    --font-scale 0.5      Label text size (default: 0.5)
    --prefix gt_           Filename prefix for saved images (default: "gt_")
    --limit 50              Only process the first N images (useful for a quick check)
    --skip-empty            Don't save images that have zero GT boxes

Expected COCO JSON structure (standard format):
{
  "images": [{"id": 1, "file_name": "img001.png", "width": ..., "height": ...}, ...],
  "annotations": [{"image_id": 1, "category_id": 2, "bbox": [x, y, w, h], ...}, ...],
  "categories": [{"id": 1, "name": "ActiveTuberculosis"},
                  {"id": 2, "name": "ObsoletePulmonaryTuberculosis"}, ...]
}
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2


# ══════════════════════════════════════════════════════════════════════════
#  EDIT THESE — default paths used if no --ann / --img-dir / --out-dir flags
#  are passed on the command line. Override any of them at the command line
#  without touching this file, e.g.:
#      python draw_gt_boxes.py --out-dir /some/other/folder
# ══════════════════════════════════════════════════════════════════════════
ANN_PATH = "D:/TB/Detection/split/test/test_coco.json"          # path to COCO-format annotations JSON
IMG_DIR  = "D:/TB/Detection/split/test/images"             # directory containing the test images
OUT_DIR  = "D:/TB/Detection/gt_visualised"           # directory to save annotated images


# ── Colours (BGR) per category name ─────────────────────────────────────────
# Matches the TB app's DET_BOX_COLOURS so ground-truth and predicted images
# use the same colour-coding when placed side by side. Edit/extend freely.
CATEGORY_COLOURS = {
    "ActiveTuberculosis":            (0,  50, 255),
    "ObsoletePulmonaryTuberculosis": (0, 200, 255),
}

# Fallback palette cycled through for any category name not listed above
_PALETTE = [
    (0, 140, 255), (60, 200, 60), (255, 120, 0), (180, 0, 200),
    (0, 220, 220), (255, 0, 120), (140, 140, 0), (0, 90, 255),
]


def colour_for_category(name: str, fallback_idx: dict) -> tuple:
    if name in CATEGORY_COLOURS:
        return CATEGORY_COLOURS[name]
    if name not in fallback_idx:
        fallback_idx[name] = len(fallback_idx) % len(_PALETTE)
    return _PALETTE[fallback_idx[name]]


def load_coco(ann_path: Path):
    with open(ann_path, "r") as f:
        coco = json.load(f)

    images = {img["id"]: img for img in coco["images"]}
    categories = {c["id"]: c["name"] for c in coco["categories"]}

    anns_by_image = defaultdict(list)
    for ann in coco["annotations"]:
        anns_by_image[ann["image_id"]].append(ann)

    return images, categories, anns_by_image


def draw_boxes(img, anns, categories, fallback_idx, thickness, font_scale):
    drawn = 0
    for ann in anns:
        if ann.get("iscrowd", 0) == 1:
            continue  # skip crowd regions, not single-instance boxes

        x, y, w, h = ann["bbox"]            # COCO format: top-left x, y, width, height
        x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)

        cat_name = categories.get(ann["category_id"], f"cat{ann['category_id']}")
        colour = colour_for_category(cat_name, fallback_idx)

        cv2.rectangle(img, (x1, y1), (x2, y2), colour, thickness)

        label = cat_name
        if "score" in ann:                   # in case predictions are ever run through this script too
            label += f" {ann['score']*100:.0f}%"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        ty = max(y1 - 4, th + 6)
        cv2.rectangle(img, (x1, ty - th - 4), (x1 + tw + 6, ty + 2), colour, -1)
        cv2.putText(img, label, (x1 + 3, ty - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
        drawn += 1

    return img, drawn


def main():
    parser = argparse.ArgumentParser(description="Draw COCO ground-truth boxes onto test images.")
    parser.add_argument("--ann", default=ANN_PATH,
                         help=f"Path to COCO-format annotations JSON (default: {ANN_PATH})")
    parser.add_argument("--img-dir", default=IMG_DIR,
                         help=f"Directory containing the test images (default: {IMG_DIR})")
    parser.add_argument("--out-dir", default=OUT_DIR,
                         help=f"Directory to save annotated images (default: {OUT_DIR})")
    parser.add_argument("--thickness", type=int, default=2, help="Box line thickness")
    parser.add_argument("--font-scale", type=float, default=0.5, help="Label text size")
    parser.add_argument("--prefix", default="gt_", help="Filename prefix for saved images")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N images")
    parser.add_argument("--skip-empty", action="store_true",
                         help="Don't save images that have zero ground-truth boxes")
    args = parser.parse_args()

    ann_path = Path(args.ann)
    img_dir = Path(args.img_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    images, categories, anns_by_image = load_coco(ann_path)

    image_items = list(images.items())
    if args.limit:
        image_items = image_items[: args.limit]

    fallback_idx = {}
    n_saved = 0
    n_missing = 0
    n_skipped_empty = 0

    for img_id, img_info in image_items:
        file_name = img_info["file_name"]
        src_path = img_dir / file_name

        if not src_path.exists():
            print(f"[WARN] missing image, skipping: {src_path}")
            n_missing += 1
            continue

        img = cv2.imread(str(src_path))
        if img is None:
            print(f"[WARN] could not read image, skipping: {src_path}")
            n_missing += 1
            continue

        anns = anns_by_image.get(img_id, [])

        if args.skip_empty and not anns:
            n_skipped_empty += 1
            continue

        annotated, n_drawn = draw_boxes(img, anns, categories, fallback_idx,
                                         args.thickness, args.font_scale)

        cv2.putText(annotated, f"GT: {n_drawn} box(es)",
                    (10, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (200, 200, 200), 1, cv2.LINE_AA)

        out_path = out_dir / f"{args.prefix}{file_name}"
        cv2.imwrite(str(out_path), annotated)
        n_saved += 1

    print(f"\nDone. Saved {n_saved} annotated image(s) to {out_dir}")
    if n_missing:
        print(f"  {n_missing} image(s) skipped (missing or unreadable)")
    if args.skip_empty:
        print(f"  {n_skipped_empty} image(s) skipped (no ground-truth boxes)")


if __name__ == "__main__":
    main()
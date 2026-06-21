"""
count_tb_classes.py
====================
Counts ActiveTuberculosis and ObsoletePulmonaryTuberculosis
annotations in a COCO-format JSON file.

Usage:
    python count_tb_classes.py                          # uses default path
    python count_tb_classes.py --json path/to/file.json
"""

import json
import argparse
from pathlib import Path
from collections import defaultdict

# ── default path — change to your file ───────────────────────────────────────
DEFAULT_JSON = r"D:/TB/Detection/split/val/val_coco.json"


def count_classes(json_path: str):
    path = Path(json_path)
    if not path.exists():
        print(f"  ✗  File not found: {json_path}")
        return

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # ── build category id → name map ─────────────────────────────────────────
    cat_map = {c["id"]: c["name"] for c in data.get("categories", [])}

    # ── count annotations per category ───────────────────────────────────────
    ann_counts   = defaultdict(int)   # category_id → annotation count
    img_with_cls = defaultdict(set)   # category_id → set of image_ids

    for ann in data.get("annotations", []):
        cid = ann["category_id"]
        ann_counts[cid]   += 1
        img_with_cls[cid].add(ann["image_id"])

    # ── image-level: images that have at least one box of each class ──────────
    total_images = len(data.get("images", []))

    # images with NO annotations at all
    annotated_imgs = {ann["image_id"] for ann in data.get("annotations", [])}
    negative_imgs  = total_images - len(annotated_imgs)

    # ── print report ─────────────────────────────────────────────────────────
    sep = "─" * 60
    print()
    print("=" * 60)
    print(f"  COCO Annotation Count Report")
    print(f"  File : {path.name}")
    print("=" * 60)
    print(f"  Total images      : {total_images}")
    print(f"  Total annotations : {len(data.get('annotations', []))}")
    print(f"  Negative images   : {negative_imgs}  (no annotations)")
    print()
    print(f"  {'Category':<40} {'Boxes':>6}  {'Images':>7}")
    print(f"  {sep}")

    for cid, name in sorted(cat_map.items(), key=lambda x: x[1]):
        boxes  = ann_counts.get(cid, 0)
        images = len(img_with_cls.get(cid, set()))
        print(f"  {name:<40} {boxes:>6}  {images:>7}")

    print(f"  {sep}")

    # ── specific TB class summary ─────────────────────────────────────────────
    active_id   = next((cid for cid, n in cat_map.items()
                        if "Active" in n), None)
    obsolete_id = next((cid for cid, n in cat_map.items()
                        if "Obsolete" in n), None)

    print()
    print("  ── TB Class Summary ──────────────────────────────────────")

    if active_id is not None:
        a_boxes  = ann_counts[active_id]
        a_images = len(img_with_cls[active_id])
        print(f"  ActiveTuberculosis")
        print(f"    Bounding boxes : {a_boxes}")
        print(f"    Images         : {a_images}  "
              f"({a_images/total_images*100:.1f}% of total)")

    if obsolete_id is not None:
        o_boxes  = ann_counts[obsolete_id]
        o_images = len(img_with_cls[obsolete_id])
        print(f"  ObsoletePulmonaryTuberculosis")
        print(f"    Bounding boxes : {o_boxes}")
        print(f"    Images         : {o_images}  "
              f"({o_images/total_images*100:.1f}% of total)")

    # images that have BOTH classes
    if active_id and obsolete_id:
        both = img_with_cls[active_id] & img_with_cls[obsolete_id]
        print(f"  Images with BOTH classes : {len(both)}")

    # images with only one class
    if active_id and obsolete_id:
        only_active   = img_with_cls[active_id] - img_with_cls[obsolete_id]
        only_obsolete = img_with_cls[obsolete_id] - img_with_cls[active_id]
        print(f"  Images with only Active TB        : {len(only_active)}")
        print(f"  Images with only Obsolete Pulm TB : {len(only_obsolete)}")

    print("=" * 60)
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Count ActiveTuberculosis and ObsoletePulmonaryTuberculosis in a COCO JSON"
    )
    parser.add_argument(
        "--json", default=DEFAULT_JSON,
        help="Path to COCO annotation JSON file"
    )
    args = parser.parse_args()
    count_classes(args.json)
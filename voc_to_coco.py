"""
voc_to_coco.py
==============
Converts a folder of Pascal VOC XML annotation files into a single
COCO-format JSON ready for the Faster R-CNN training script.

What it does
────────────
  • Reads every .xml in XML_DIR
  • Matches each XML to its image in IMAGE_DIR
  • Builds COCO-format dict:
      images      — id, file_name, width, height
      annotations — id, image_id, category_id, bbox (xywh), area, iscrowd
      categories  — id, name, supercategory
  • Validates every box is within image bounds
  • Saves single JSON to OUTPUT_JSON
  • Prints full summary: class counts, image counts, skipped files

Usage
─────
    python voc_to_coco.py

Then point your training script at the output JSON:
    ANNOTATION_FILE = "annotations_coco.json"
"""

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict

import cv2

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG — edit these paths
# ─────────────────────────────────────────────────────────────────────────────
IMAGE_DIR   = r"D:/TB/Detection/augmented/images"
XML_DIR     = r"D:/TB/Detection/augmented/annotations"
OUTPUT_JSON = r"D:/TB/Detection/annotations_coco.json"

# If True  → reads actual image dimensions from the image file (safest)
# If False → uses <size> tag from XML (faster, but trust your XMLs are correct)
READ_IMAGE_SIZE = True

# Minimum box width AND height in pixels — smaller boxes are skipped
MIN_BOX_PX = 4
# ─────────────────────────────────────────────────────────────────────────────


def parse_xml(xml_path: Path):
    """
    Returns:
      filename : str   (stem only, no extension)
      xml_w    : int
      xml_h    : int
      objects  : list of {"name": str, "xmin":f, "ymin":f, "xmax":f, "ymax":f}
    """
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError as e:
        return None, None, None, None, f"XML parse error: {e}"

    # filename stem
    raw_name = root.findtext("filename", "").strip()
    stem = Path(raw_name).stem if raw_name else xml_path.stem

    # size
    try:
        xml_w = int(root.findtext("size/width",  "0"))
        xml_h = int(root.findtext("size/height", "0"))
    except ValueError:
        xml_w = xml_h = 0

    objects = []
    for obj in root.findall("object"):
        name = obj.findtext("name", "").strip()
        bb   = obj.find("bndbox")
        if bb is None or not name:
            continue
        try:
            xmin = float(bb.findtext("xmin", "0"))
            ymin = float(bb.findtext("ymin", "0"))
            xmax = float(bb.findtext("xmax", "0"))
            ymax = float(bb.findtext("ymax", "0"))
        except (TypeError, ValueError):
            continue
        objects.append({"name": name,
                        "xmin": xmin, "ymin": ymin,
                        "xmax": xmax, "ymax": ymax})

    return stem, xml_w, xml_h, objects, None


def find_image(stem: str, image_dir: Path):
    """Try common extensions and return the first match."""
    for ext in (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"):
        p = image_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def convert():
    xml_dir   = Path(XML_DIR)
    image_dir = Path(IMAGE_DIR)
    out_path  = Path(OUTPUT_JSON)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    xml_files = sorted(xml_dir.glob("*.xml"))
    print(f"{'='*65}")
    print(f"  VOC → COCO Converter")
    print(f"  XML dir    : {xml_dir}  ({len(xml_files)} files)")
    print(f"  Image dir  : {image_dir}")
    print(f"  Output     : {out_path}")
    print(f"{'='*65}\n")

    # ── Pass 1: collect all category names ───────────────────────────────────
    print("  Pass 1/2 — collecting category names …")
    all_names = set()
    for xf in xml_files:
        _, _, _, objs, err = parse_xml(xf)
        if objs:
            for o in objs:
                all_names.add(o["name"])

    # Sort alphabetically for deterministic category IDs
    sorted_names = sorted(all_names)
    cat_to_id    = {name: i + 1 for i, name in enumerate(sorted_names)}

    print(f"  Categories found: {len(sorted_names)}")
    for name, cid in cat_to_id.items():
        print(f"    [{cid:2d}]  {name}")
    print()

    # ── Pass 2: build COCO dicts ──────────────────────────────────────────────
    print("  Pass 2/2 — building COCO structure …")
    images_list      = []
    annotations_list = []
    ann_id           = 1
    img_id           = 1

    stats = defaultdict(int)
    class_box_counts = defaultdict(int)
    skipped_files    = []

    for xf in xml_files:
        stem, xml_w, xml_h, objects, err = parse_xml(xf)

        if err:
            skipped_files.append((xf.name, err))
            stats["xml_error"] += 1
            continue

        # ── Find matching image ───────────────────────────────────────────────
        img_path = find_image(stem, image_dir)
        if img_path is None:
            skipped_files.append((xf.name, f"no image found for stem '{stem}'"))
            stats["no_image"] += 1
            continue

        # ── Get image dimensions ──────────────────────────────────────────────
        if READ_IMAGE_SIZE:
            img = cv2.imread(str(img_path))
            if img is None:
                skipped_files.append((xf.name, "image unreadable"))
                stats["unreadable"] += 1
                continue
            img_h, img_w = img.shape[:2]
        else:
            img_w, img_h = xml_w, xml_h
            if img_w <= 0 or img_h <= 0:
                skipped_files.append((xf.name, f"invalid XML size {xml_w}x{xml_h}"))
                stats["bad_size"] += 1
                continue

        # ── Filter and add annotations ────────────────────────────────────────
        valid_anns = []
        for obj in (objects or []):
            xmin = max(0.0,    obj["xmin"])
            ymin = max(0.0,    obj["ymin"])
            xmax = min(img_w,  obj["xmax"])
            ymax = min(img_h,  obj["ymax"])

            bw = xmax - xmin
            bh = ymax - ymin

            if bw < MIN_BOX_PX or bh < MIN_BOX_PX:
                stats["box_skipped"] += 1
                continue

            # COCO bbox: [x, y, width, height]
            coco_bbox = [
                round(xmin, 2),
                round(ymin, 2),
                round(bw,   2),
                round(bh,   2),
            ]
            area = round(bw * bh, 2)

            valid_anns.append({
                "id":          ann_id,
                "image_id":    img_id,
                "category_id": cat_to_id[obj["name"]],
                "bbox":        coco_bbox,
                "area":        area,
                "iscrowd":     0,
                "segmentation": [],
            })
            ann_id += 1
            class_box_counts[obj["name"]] += 1
            stats["box_kept"] += 1

        # Skip images with zero valid boxes
        if not valid_anns:
            skipped_files.append((xf.name, "no valid boxes after filtering"))
            stats["no_valid_box"] += 1
            continue

        images_list.append({
            "id":        img_id,
            "file_name": img_path.name,
            "width":     img_w,
            "height":    img_h,
        })
        annotations_list.extend(valid_anns)
        img_id += 1
        stats["images_ok"] += 1

    # ── Build final COCO dict ─────────────────────────────────────────────────
    categories_list = [
        {"id": cid, "name": name, "supercategory": "tuberculosis"}
        for name, cid in cat_to_id.items()
    ]

    coco_dict = {
        "info": {
            "description":  "TB X-Ray Detection Dataset",
            "version":      "1.0",
            "year":         2025,
            "contributor":  "",
            "date_created": "",
        },
        "licenses":    [],
        "images":      images_list,
        "annotations": annotations_list,
        "categories":  categories_list,
    }

    # ── Save ──────────────────────────────────────────────────────────────────
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(coco_dict, f, indent=2)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"  CONVERSION COMPLETE")
    print(f"  {'─'*55}")
    print(f"  {'XML files processed':<35} {len(xml_files):>8}")
    print(f"  {'Images written to JSON':<35} {stats['images_ok']:>8}")
    print(f"  {'Annotations written':<35} {stats['box_kept']:>8}")
    print(f"  {'Boxes skipped (too small)':<35} {stats['box_skipped']:>8}")
    print(f"  {'─'*55}")
    print(f"  {'Skipped — XML error':<35} {stats['xml_error']:>8}")
    print(f"  {'Skipped — no image found':<35} {stats['no_image']:>8}")
    print(f"  {'Skipped — unreadable image':<35} {stats['unreadable']:>8}")
    print(f"  {'Skipped — no valid boxes':<35} {stats['no_valid_box']:>8}")
    print(f"  {'─'*55}")

    print(f"\n  CATEGORY DISTRIBUTION  ({stats['box_kept']} total boxes)")
    print(f"  {'─'*55}")
    max_cnt = max(class_box_counts.values()) if class_box_counts else 1
    for name, cnt in sorted(class_box_counts.items(), key=lambda x: -x[1]):
        bar = "█" * int(cnt / max_cnt * 30)
        pct = cnt / stats["box_kept"] * 100 if stats["box_kept"] else 0
        print(f"  [{cat_to_id[name]:2d}] {name:<35} {cnt:>6}  {pct:>5.1f}%  {bar}")

    if skipped_files:
        print(f"\n  SKIPPED FILES ({len(skipped_files)}):")
        for fname, reason in skipped_files[:20]:
            print(f"    ⚠  {fname:<45} {reason}")
        if len(skipped_files) > 20:
            print(f"    … and {len(skipped_files)-20} more")

    print(f"\n  JSON saved → {out_path.resolve()}")
    print(f"{'='*65}\n")

    return str(out_path)


if __name__ == "__main__":
    convert()
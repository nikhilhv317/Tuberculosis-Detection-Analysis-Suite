"""
step1_fix_xml.py
================
Your images are already 512×512 (resized from originals).
Your XMLs still have coordinates annotated at the ORIGINAL resolution
(e.g. 2840×2827), with <size> correctly recording that original resolution.

This script:
  1. Reads <size> from each XML  →  source width/height (e.g. 2840×2827)
  2. Scales every box from source resolution → 512×512
  3. Clips to [0, 512], drops only truly degenerate boxes (w<2 or h<2)
  4. Saves corrected XMLs to annotations_fixed/

Run ONCE before augmentation.

Usage:
    python step1_fix_xml.py
"""

import xml.etree.ElementTree as ET
from xml.dom import minidom
from pathlib import Path

# ─── CONFIG ──────────────────────────────────────────────────────────────────
IMAGE_DIR   = r"D:/TB/TBX11K/imgs/tb"
XML_DIR     = r"D:/TB/TBX11K/annotations/xml"
OUTPUT_XML  = r"D:/TB/Detection/annotations_fixed"
TARGET_SIZE = 512
MIN_BOX_PX  = 2      # drop box if width or height < this after scaling
# ─────────────────────────────────────────────────────────────────────────────


def prettify_xml(element) -> str:
    raw = ET.tostring(element, encoding="unicode")
    return minidom.parseString(raw).toprettyxml(indent="    ")


def fix_one(xml_path: Path, out_path: Path) -> dict:
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError as e:
        return {"error": str(e)}

    # ── Source resolution from XML <size> tag ─────────────────────────────────
    src_w = int(root.findtext("size/width",  default="0") or 0)
    src_h = int(root.findtext("size/height", default="0") or 0)

    if src_w <= 0 or src_h <= 0:
        return {"error": f"Invalid size in XML: {src_w}x{src_h}"}

    scale_x = TARGET_SIZE / src_w
    scale_y = TARGET_SIZE / src_h

    # ── Build new annotation ──────────────────────────────────────────────────
    # Preserve original filename stem
    orig_filename = root.findtext("filename", "").strip()
    stem = Path(orig_filename).stem if orig_filename else xml_path.stem

    ann = ET.Element("annotation")
    ET.SubElement(ann, "filename").text  = f"{stem}.jpg"
    ET.SubElement(ann, "segmented").text = "0"
    size_el = ET.SubElement(ann, "size")
    ET.SubElement(size_el, "width").text  = str(TARGET_SIZE)
    ET.SubElement(size_el, "height").text = str(TARGET_SIZE)
    ET.SubElement(size_el, "depth").text  = "3"

    kept = dropped = 0
    for obj in root.findall("object"):
        name = obj.findtext("name", "").strip()
        bb   = obj.find("bndbox")
        if bb is None:
            dropped += 1
            continue

        try:
            xmin = float(bb.findtext("xmin", "0"))
            ymin = float(bb.findtext("ymin", "0"))
            xmax = float(bb.findtext("xmax", "0"))
            ymax = float(bb.findtext("ymax", "0"))
        except (TypeError, ValueError):
            dropped += 1
            continue

        # Skip already-degenerate source boxes
        if xmax <= xmin or ymax <= ymin:
            dropped += 1
            continue

        # Scale from original resolution → 512×512
        xmin_s = xmin * scale_x
        ymin_s = ymin * scale_y
        xmax_s = xmax * scale_x
        ymax_s = ymax * scale_y

        # Clip to image boundary
        xmin_s = max(0.0,         xmin_s)
        ymin_s = max(0.0,         ymin_s)
        xmax_s = min(TARGET_SIZE, xmax_s)
        ymax_s = min(TARGET_SIZE, ymax_s)

        # Drop only if truly degenerate after clipping
        if (xmax_s - xmin_s) < MIN_BOX_PX or (ymax_s - ymin_s) < MIN_BOX_PX:
            dropped += 1
            continue

        obj_el = ET.SubElement(ann, "object")
        ET.SubElement(obj_el, "name").text      = name
        ET.SubElement(obj_el, "pose").text      = "Unspecified"
        ET.SubElement(obj_el, "truncated").text = "0"
        ET.SubElement(obj_el, "difficult").text = "0"
        bb_el = ET.SubElement(obj_el, "bndbox")
        ET.SubElement(bb_el, "xmin").text = str(int(round(xmin_s)))
        ET.SubElement(bb_el, "ymin").text = str(int(round(ymin_s)))
        ET.SubElement(bb_el, "xmax").text = str(int(round(xmax_s)))
        ET.SubElement(bb_el, "ymax").text = str(int(round(ymax_s)))
        kept += 1

    out_path.write_text(prettify_xml(ann), encoding="utf-8")
    return {
        "kept":    kept,
        "dropped": dropped,
        "src_res": f"{src_w}x{src_h}",
    }


def main():
    xml_dir = Path(XML_DIR)
    out_dir = Path(OUTPUT_XML)
    out_dir.mkdir(parents=True, exist_ok=True)

    xml_files = sorted(xml_dir.glob("*.xml"))
    print(f"{'='*70}")
    print(f"  Fix XML Coordinates")
    print(f"  Source XMLs : {xml_dir}  ({len(xml_files)} files)")
    print(f"  Output XMLs : {out_dir}")
    print(f"  Target size : {TARGET_SIZE}×{TARGET_SIZE}")
    print(f"{'='*70}\n")

    total_kept = total_dropped = errors = 0
    res_seen   = {}

    for xml_path in xml_files:
        out_path = out_dir / xml_path.name
        result   = fix_one(xml_path, out_path)

        if "error" in result:
            print(f"  ✗  {xml_path.name}: {result['error']}")
            errors += 1
            continue

        total_kept    += result["kept"]
        total_dropped += result["dropped"]
        res_seen[result["src_res"]] = res_seen.get(result["src_res"], 0) + 1

        if result["dropped"] > 0:
            print(f"  ⚠  {xml_path.name}: kept={result['kept']}  "
                  f"dropped={result['dropped']}  src={result['src_res']}")

    print(f"\n{'='*70}")
    print(f"  DONE")
    print(f"  XMLs processed  : {len(xml_files) - errors}")
    print(f"  Errors          : {errors}")
    print(f"  Boxes kept      : {total_kept}")
    print(f"  Boxes dropped   : {total_dropped}  (degenerate source boxes only)")
    print(f"\n  Source resolutions seen:")
    for res, count in sorted(res_seen.items(), key=lambda x: -x[1]):
        print(f"    {res:<15} : {count} files")
    print(f"\n  Fixed XMLs → {out_dir.resolve()}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
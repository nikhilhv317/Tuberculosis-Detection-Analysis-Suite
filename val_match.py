"""
step3_validate.py
=================
Validates the augmented dataset output of step2_augment.py.

Checks:
  • Image–XML pairing completeness
  • Image readability and correct size (512×512)
  • Bounding box validity: in-bounds, area > 0, not degenerate
  • Class distribution
  • Box area statistics
  • Outputs CSV with every problematic file listed

Usage:
    python step3_validate.py
"""

import csv
import sys
import cv2
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

# ─── CONFIG ──────────────────────────────────────────────────────────────────
IMAGE_DIR   = r"D:/TB/Detection/augmented/images"
XML_DIR     = r"D:/TB/Detection/augmented/annotations"
REPORT_CSV  = r"D:/TB/Detection/validation_report.csv"
TARGET_SIZE = 512
MIN_BOX_PX  = 4
# ─────────────────────────────────────────────────────────────────────────────


def log(msg: str, level: str = "INFO"):
    icons = {"OK": "✅", "WARN": "⚠️ ", "ERR": "❌", "INFO": "   "}
    print(f"{icons.get(level,'   ')} {msg}", flush=True)


def validate():
    img_dir = Path(IMAGE_DIR)
    xml_dir = Path(XML_DIR)

    images = sorted([
        p for ext in (".jpg", ".jpeg", ".png")
        for p in img_dir.glob(f"*{ext}")
    ])
    xmls = {x.stem: x for x in xml_dir.glob("*.xml")}

    img_stems = {i.stem for i in images}
    xml_stems = set(xmls.keys())

    paired       = sorted(img_stems & xml_stems)
    missing_xml  = sorted(img_stems - xml_stems)
    missing_img  = sorted(xml_stems - img_stems)

    print(f"\n{'='*70}")
    print("  DATASET VALIDATION REPORT")
    print(f"  Images dir : {img_dir}")
    print(f"  XML dir    : {xml_dir}")
    print(f"{'='*70}")

    print(f"\n── PAIRING ──────────────────────────────────────")
    log(f"Images found       : {len(images)}")
    log(f"XML files found    : {len(xmls)}")
    log(f"Fully paired       : {len(paired)}", "OK" if len(paired) == len(images) else "WARN")

    if missing_xml:
        log(f"{len(missing_xml)} images missing XML:", "WARN")
        for s in missing_xml[:10]:
            print(f"       {s}")
        if len(missing_xml) > 10:
            print(f"       … +{len(missing_xml)-10} more")
    if missing_img:
        log(f"{len(missing_img)} XMLs missing image:", "WARN")
        for s in missing_img[:10]:
            print(f"       {s}")

    # ── Per-file validation ───────────────────────────────────────────────────
    print(f"\n── CONTENT CHECKS ───────────────────────────────")

    stats = defaultdict(int)
    class_counts  = defaultdict(int)
    box_areas     = []
    issue_rows    = []   # for CSV

    for stem in paired:
        img_path = next((p for p in images if p.stem == stem), None)
        xml_path = xmls[stem]

        file_issues = []

        # Image check
        img = cv2.imread(str(img_path))
        if img is None:
            stats["unreadable"] += 1
            file_issues.append("UNREADABLE_IMAGE")
            issue_rows.append({"file": stem, "issues": " | ".join(file_issues)})
            continue

        h, w = img.shape[:2]
        if w != TARGET_SIZE or h != TARGET_SIZE:
            stats["wrong_size"] += 1
            file_issues.append(f"WRONG_SIZE_{w}x{h}")

        # XML parse
        try:
            root = ET.parse(xml_path).getroot()
        except ET.ParseError as e:
            stats["xml_error"] += 1
            file_issues.append(f"XML_ERROR:{e}")
            issue_rows.append({"file": stem, "issues": " | ".join(file_issues)})
            continue

        objs = root.findall("object")
        if not objs:
            stats["no_boxes"] += 1
            file_issues.append("NO_BOXES")

        img_has_bad_box = False
        for obj in objs:
            name = obj.findtext("name", "").strip()
            bb   = obj.find("bndbox")
            if bb is None:
                stats["missing_bndbox"] += 1
                file_issues.append("MISSING_BNDBOX")
                img_has_bad_box = True
                continue

            try:
                xmin = float(bb.findtext("xmin", "0"))
                ymin = float(bb.findtext("ymin", "0"))
                xmax = float(bb.findtext("xmax", "0"))
                ymax = float(bb.findtext("ymax", "0"))
            except (TypeError, ValueError):
                stats["bad_coord"] += 1
                file_issues.append("BAD_COORD")
                img_has_bad_box = True
                continue

            bw   = xmax - xmin
            bh   = ymax - ymin
            area = bw * bh

            if bw < MIN_BOX_PX or bh < MIN_BOX_PX or area <= 0:
                stats["degenerate_box"] += 1
                file_issues.append(
                    f"DEGEN_BOX[{xmin:.0f},{ymin:.0f},{xmax:.0f},{ymax:.0f}]"
                )
                img_has_bad_box = True
                continue

            if xmin < 0 or ymin < 0 or xmax > TARGET_SIZE or ymax > TARGET_SIZE:
                stats["out_of_bounds"] += 1
                file_issues.append(
                    f"OOB[{xmin:.0f},{ymin:.0f},{xmax:.0f},{ymax:.0f}]"
                )
                img_has_bad_box = True

            class_counts[name] += 1
            box_areas.append(area)
            stats["total_boxes"] += 1

        if not file_issues:
            stats["ok"] += 1
        else:
            issue_rows.append({"file": stem, "issues": " | ".join(file_issues)})

    # ── Summary table ─────────────────────────────────────────────────────────
    total = len(paired)
    print(f"\n  {'METRIC':<40} {'COUNT':>7}   {'%':>6}")
    print(f"  {'─'*58}")
    print(f"  {'Fully valid files':<40} {stats['ok']:>7}   "
          f"{stats['ok']/max(total,1)*100:>5.1f}%")
    print(f"  {'Files with any issue':<40} "
          f"{total-stats['ok']:>7}   "
          f"{(total-stats['ok'])/max(total,1)*100:>5.1f}%")
    print(f"  {'─'*58}")
    for key, label in [
        ("unreadable",    "Unreadable images"),
        ("wrong_size",    "Wrong size (not 512×512)"),
        ("xml_error",     "XML parse errors"),
        ("no_boxes",      "Files with no boxes"),
        ("degenerate_box","Degenerate boxes"),
        ("out_of_bounds", "Out-of-bounds boxes"),
        ("missing_bndbox","Missing <bndbox> tags"),
        ("bad_coord",     "Bad coordinate values"),
    ]:
        if stats[key]:
            log(f"{label:<40} {stats[key]:>7}", "WARN")
        else:
            log(f"{label:<40} {stats[key]:>7}", "OK")

    print(f"\n  Total valid boxes : {stats['total_boxes']}")

    # ── Class distribution ────────────────────────────────────────────────────
    if class_counts:
        total_boxes = sum(class_counts.values())
        print(f"\n── CLASS DISTRIBUTION  ({total_boxes} boxes) ──────────────")
        max_cnt = max(class_counts.values())
        for cls, cnt in sorted(class_counts.items(), key=lambda x: -x[1]):
            bar  = "█" * int(cnt / max_cnt * 35)
            pct  = cnt / total_boxes * 100
            print(f"  {cls:<35} {cnt:>6}  {pct:>5.1f}%  {bar}")

    # ── Box area statistics ───────────────────────────────────────────────────
    if box_areas:
        import statistics as st
        print(f"\n── BOX AREA STATS (px²) ─────────────────────────")
        print(f"  Min    : {min(box_areas):>10.0f}")
        print(f"  Max    : {max(box_areas):>10.0f}")
        print(f"  Mean   : {st.mean(box_areas):>10.0f}")
        print(f"  Median : {st.median(box_areas):>10.0f}")
        print(f"  StdDev : {st.stdev(box_areas) if len(box_areas)>1 else 0:>10.0f}")

        # Area buckets
        buckets = {"<1000": 0, "1k–5k": 0, "5k–20k": 0, "20k–50k": 0, ">50k": 0}
        for a in box_areas:
            if   a < 1000:   buckets["<1000"]  += 1
            elif a < 5000:   buckets["1k–5k"]  += 1
            elif a < 20000:  buckets["5k–20k"] += 1
            elif a < 50000:  buckets["20k–50k"]+= 1
            else:            buckets[">50k"]   += 1
        print(f"\n  Area distribution:")
        for label, cnt in buckets.items():
            bar = "▪" * int(cnt / max(box_areas.__len__(), 1) * 40)
            print(f"    {label:<10} {cnt:>6}  {bar}")

    # ── Final verdict ─────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    bad_count = total - stats["ok"]
    if bad_count == 0 and not missing_xml and not missing_img:
        log("PERFECT — dataset is clean and ready for training!", "OK")
    else:
        log(f"{bad_count} file(s) have issues. See: {REPORT_CSV}", "WARN")

    # ── Write CSV ──────────────────────────────────────────────────────────────
    report_path = Path(REPORT_CSV)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "issues"])
        writer.writeheader()
        writer.writerows(issue_rows)

    print(f"  CSV report → {report_path.resolve()}")
    print(f"{'='*70}\n")

    return bad_count == 0


if __name__ == "__main__":
    ok = validate()
    sys.exit(0 if ok else 1)
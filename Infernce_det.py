"""
tb_detection_inference.py  —  v2
==================================
Adds on top of the original:

  1. IMAGE-LEVEL  TP / FP / FN / TN
       An image is positive  if it contains ≥1 GT box for that class.
       An image is predicted positive if ≥1 detection ≥ conf_thresh exists.
         TP_img : has GT  AND has detection
         FP_img : no GT   AND has detection  (false alarm)
         FN_img : has GT  AND no detection   (missed image)
         TN_img : no GT   AND no detection   (correct negative)

  2. PER-IMAGE RESULT TABLE  →  per_image_results.csv
       Columns: filename, true_class, pred_class, n_gt, n_det,
                max_score, image_result (TP/FP/FN/TN), mean_iou

  3. STANDARD SUMMARY METRICS  (box-level and image-level)
       Precision, Recall (Sensitivity), Specificity, F1, mAP@50,
       mAP@50:95, Mean-IoU

  4. Fixes  np.trapz  →  np.trapezoid  (NumPy ≥ 2.0 compatible)

Usage
─────
    python tb_detection_inference.py
"""

import csv
import json
import warnings
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm

warnings.filterwarnings("ignore")

try:
    import torchxrayvision as xrv
    XRV_OK = True
except ImportError:
    XRV_OK = False

from torchvision.ops import FeaturePyramidNetwork
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────────────────────
TEST_IMG_DIR  = r"D:/TB/Detection/split/test/images"
TEST_JSON     = r"D:/TB/Detection/split/test/test_coco.json"
CKPT_PATH     = r"tb_det_densenet_best.pth"
OUTPUT_DIR    = r"D:/TB/Detection/inference_results1"

CONF_THRESH   = 0.50
IOU_THRESH    = 0.50
BATCH_SIZE    = 4
SAVE_IMAGES   = True
MAX_SAVE_IMGS = 200

ANCHOR_SIZES  = ((16,), (32,), (64,), (128,), (256,))
ANCHOR_RATIOS = ((0.5, 1.0, 2.0),) * 5
FPN_OUT_CH    = 256
MIN_BOX_PX    = 6

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")


# ─────────────────────────────────────────────────────────────────────────────
#  BACKBONE
# ─────────────────────────────────────────────────────────────────────────────
class DenseNetFPN(nn.Module):
    _IN_CHANNELS = {"C1": 128, "C2": 256, "C3": 512, "C4": 1024}

    def __init__(self, weights="densenet121-res224-all",
                 out_channels=FPN_OUT_CH, freeze_bn=True):
        super().__init__()
        densenet = xrv.models.DenseNet(weights=weights)
        feat = densenet.features
        self.stem        = nn.Sequential(feat.conv0, feat.norm0,
                                         feat.relu0, feat.pool0)
        self.denseblock1 = feat.denseblock1
        self.transition1 = feat.transition1
        self.denseblock2 = feat.denseblock2
        self.transition2 = feat.transition2
        self.denseblock3 = feat.denseblock3
        self.transition3 = feat.transition3
        self.denseblock4 = feat.denseblock4
        self.norm5       = feat.norm5
        self.relu5       = nn.ReLU(inplace=True)
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=list(self._IN_CHANNELS.values()),
            out_channels=out_channels,
            extra_blocks=LastLevelMaxPool(),
        )
        self.out_channels = out_channels
        if freeze_bn:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
                    for p in m.parameters():
                        p.requires_grad = False

    def forward(self, x):
        x  = self.stem(x)
        x  = self.denseblock1(x)
        c1 = self.transition1(x)
        x  = self.denseblock2(c1)
        c2 = self.transition2(x)
        x  = self.denseblock3(c2)
        c3 = self.transition3(x)
        c4 = self.denseblock4(c3)
        c4 = self.relu5(self.norm5(c4))
        return self.fpn({"C1": c1, "C2": c2, "C3": c3, "C4": c4})


# ─────────────────────────────────────────────────────────────────────────────
#  AUTO-DETECT BACKBONE & BUILD MODEL
# ─────────────────────────────────────────────────────────────────────────────
def detect_backbone(state_dict):
    keys = list(state_dict.keys())
    if any("backbone.stem." in k or "backbone.denseblock" in k for k in keys):
        return "densenet"
    if any("backbone.body.layer" in k or "backbone.body.conv1" in k for k in keys):
        return "resnet50"
    return "unknown"


def build_model(num_classes, backbone_type):
    if backbone_type == "densenet":
        backbone   = DenseNetFPN(weights="densenet121-res224-all",
                                  out_channels=FPN_OUT_CH, freeze_bn=True)
        anchor_gen = AnchorGenerator(sizes=ANCHOR_SIZES,
                                      aspect_ratios=ANCHOR_RATIOS)
        roi_pooler = torchvision.ops.MultiScaleRoIAlign(
            featmap_names=["C1", "C2", "C3", "C4", "pool"],
            output_size=7, sampling_ratio=2)
        return FasterRCNN(
            backbone=backbone, num_classes=num_classes,
            rpn_anchor_generator=anchor_gen, box_roi_pool=roi_pooler,
            rpn_pre_nms_top_n_train=2000, rpn_pre_nms_top_n_test=1000,
            rpn_post_nms_top_n_train=1000, rpn_post_nms_top_n_test=500,
            rpn_nms_thresh=0.7,
            rpn_fg_iou_thresh=0.7, rpn_bg_iou_thresh=0.3,
            rpn_batch_size_per_image=256, rpn_positive_fraction=0.5,
            box_score_thresh=0.05, box_nms_thresh=0.4,
            box_detections_per_img=100,
            box_fg_iou_thresh=0.5, box_bg_iou_thresh=0.4,
            box_batch_size_per_image=512, box_positive_fraction=0.25,
            image_mean=[0.0], image_std=[1.0],
            min_size=448, max_size=512,
        )
    elif backbone_type == "resnet50":
        from torchvision.models.detection import (
            fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights)
        model = fasterrcnn_resnet50_fpn(
            weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
            trainable_backbone_layers=3)
        in_f = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_f, num_classes)
        return model
    raise RuntimeError(f"Unknown backbone: {backbone_type}")


# ─────────────────────────────────────────────────────────────────────────────
#  DATASET
# ─────────────────────────────────────────────────────────────────────────────
class TestDataset(torch.utils.data.Dataset):
    def __init__(self, img_dir, annotation_file, use_xrv_norm=True):
        self.img_dir      = Path(img_dir)
        self.coco         = COCO(annotation_file)
        self.ids          = sorted(self.coco.imgs.keys())
        self.use_xrv_norm = use_xrv_norm
        cats = self.coco.loadCats(self.coco.getCatIds())
        cats.sort(key=lambda c: c["id"])
        self.cat_to_label  = {c["id"]: i+1 for i, c in enumerate(cats)}
        self.label_to_name = {i+1: c["name"] for i, c in enumerate(cats)}
        self.label_to_name[0] = "__background__"
        self.num_classes   = len(cats) + 1

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_id   = self.ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]
        img_path = self.img_dir / img_info["file_name"]
        image    = torchvision.io.read_image(str(img_path))
        if image.shape[0] == 3:
            r, g, b = image[0:1], image[1:2], image[2:3]
            image = (0.299*r + 0.587*g + 0.114*b).to(torch.uint8)
        elif image.shape[0] == 4:
            image = image[:1]
        img_np = image.numpy().astype(np.float32) / 255.0
        if self.use_xrv_norm:
            img_np = (2.0 * img_np - 1.0) * 1024.0
        image    = torch.from_numpy(img_np.copy())
        ann_ids  = self.coco.getAnnIds(imgIds=img_id)
        anns     = self.coco.loadAnns(ann_ids)
        boxes, labels = [], []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            if w > MIN_BOX_PX and h > MIN_BOX_PX:
                boxes.append([x, y, x+w, y+h])
                labels.append(self.cat_to_label[ann["category_id"]])
        gt = {
            "image_id":  img_id,
            "file_name": img_info["file_name"],
            "boxes":  torch.as_tensor(boxes,  dtype=torch.float32)
                      if boxes else torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.as_tensor(labels, dtype=torch.int64)
                      if labels else torch.zeros((0,),  dtype=torch.int64),
        }
        return image, gt


def collate_fn(batch):
    imgs, gts = zip(*batch)
    return list(imgs), list(gts)


# ─────────────────────────────────────────────────────────────────────────────
#  BOX-LEVEL METRIC HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def box_iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, 0:1], b[None, :, 0])
    iy1 = np.maximum(a[:, 1:2], b[None, :, 1])
    ix2 = np.minimum(a[:, 2:3], b[None, :, 2])
    iy2 = np.minimum(a[:, 3:4], b[None, :, 3])
    inter  = np.maximum(0, ix2-ix1) * np.maximum(0, iy2-iy1)
    area_a = (a[:, 2]-a[:, 0]) * (a[:, 3]-a[:, 1])
    area_b = (b[:, 2]-b[:, 0]) * (b[:, 3]-b[:, 1])
    union  = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def compute_pr_curve(all_preds, all_gts, cls_label, iou_thresh=0.50):
    entries = []; n_gt = 0
    for pp, gg in zip(all_preds, all_gts):
        gt_boxes   = gg["boxes"][gg["labels"] == cls_label]
        n_gt      += len(gt_boxes)
        gt_matched = np.zeros(len(gt_boxes), dtype=bool)
        pmask  = pp["labels"] == cls_label
        pboxes = pp["boxes"][pmask]
        pconfs = pp["scores"][pmask]
        order  = np.argsort(-pconfs)
        pboxes, pconfs = pboxes[order], pconfs[order]
        for pb, pc in zip(pboxes, pconfs):
            if len(gt_boxes) == 0:
                entries.append((pc, False)); continue
            ious = box_iou_matrix(pb[None], gt_boxes)[0]
            best = int(np.argmax(ious))
            if ious[best] >= iou_thresh and not gt_matched[best]:
                gt_matched[best] = True; entries.append((pc, True))
            else:
                entries.append((pc, False))
    if not entries or n_gt == 0:
        return np.array([1.0]), np.array([0.0]), 0.0
    entries.sort(key=lambda x: -x[0])
    is_tp  = np.array([e[1] for e in entries], dtype=float)
    tp_cum = np.cumsum(is_tp); fp_cum = np.cumsum(1 - is_tp)
    precs  = np.concatenate([[1.0], tp_cum / (tp_cum + fp_cum + 1e-9)])
    recs   = np.concatenate([[0.0], tp_cum / (n_gt + 1e-9)])
    return precs, recs, float(_trapz(precs, recs))


def compute_box_tp_fp_fn(all_preds, all_gts, cls_label,
                         iou_thresh=0.50, conf_thresh=0.50):
    """Box-level TP/FP/FN with matched IoUs."""
    tp = fp = fn = 0; m_ious = []
    for pp, gg in zip(all_preds, all_gts):
        gt_boxes   = gg["boxes"][gg["labels"] == cls_label]
        gt_matched = np.zeros(len(gt_boxes), dtype=bool)
        pmask = (pp["labels"] == cls_label) & (pp["scores"] >= conf_thresh)
        for pb in pp["boxes"][pmask]:
            if len(gt_boxes) == 0:
                fp += 1; continue
            ious = box_iou_matrix(pb[None], gt_boxes)[0]
            best = int(np.argmax(ious))
            if ious[best] >= iou_thresh and not gt_matched[best]:
                gt_matched[best] = True; tp += 1; m_ious.append(float(ious[best]))
            else:
                fp += 1
        fn += int((~gt_matched).sum())
    return tp, fp, fn, m_ious


# ─────────────────────────────────────────────────────────────────────────────
#  IMAGE-LEVEL TP / FP / FN / TN
# ─────────────────────────────────────────────────────────────────────────────
def compute_image_level_confusion(all_preds, all_gts, cls_label,
                                  conf_thresh=0.50):
    """
    Per image:
      has_gt   = image contains ≥1 GT box of this class
      has_pred = image contains ≥1 detection of this class above conf_thresh
      TP : has_gt  AND has_pred
      FP : ~has_gt AND has_pred   (false alarm image)
      FN : has_gt  AND ~has_pred  (missed image)
      TN : ~has_gt AND ~has_pred  (correct negative)
    """
    tp = fp = fn = tn = 0
    for pp, gg in zip(all_preds, all_gts):
        has_gt   = (gg["labels"] == cls_label).any()
        has_pred = ((pp["labels"] == cls_label) &
                    (pp["scores"] >= conf_thresh)).any()
        if   has_gt  and     has_pred: tp += 1
        elif has_gt  and not has_pred: fn += 1
        elif not has_gt  and has_pred: fp += 1
        else:                          tn += 1
    return tp, fp, fn, tn


# ─────────────────────────────────────────────────────────────────────────────
#  PER-IMAGE RESULT TABLE
# ─────────────────────────────────────────────────────────────────────────────
def build_per_image_table(all_preds, all_gts, label_to_name,
                          class_labels, conf_thresh=0.50, iou_thresh=0.50):
    """
    Returns list of dicts, one row per image.
    Columns:
      filename, image_id,
      for each class: n_gt_{cls}, n_det_{cls}, max_score_{cls},
                      image_result_{cls} (TP/FP/FN/TN),
                      mean_iou_{cls}
      overall_result : TP/FP/FN/TN  (any-class)
    """
    rows = []
    for pp, gg in zip(all_preds, all_gts):
        row = {
            "filename": gg["file_name"],
            "image_id": int(gg["image_id"]),
        }
        overall_has_gt   = False
        overall_has_pred = False

        for lbl in class_labels:
            cname    = label_to_name[lbl]
            gt_mask  = gg["labels"] == lbl
            det_mask = (pp["labels"] == lbl) & (pp["scores"] >= conf_thresh)

            n_gt   = int(gt_mask.sum())
            n_det  = int(det_mask.sum())
            scores = pp["scores"][det_mask]
            max_sc = float(scores.max()) if n_det > 0 else 0.0

            has_gt   = n_gt > 0
            has_pred = n_det > 0
            overall_has_gt   = overall_has_gt   or has_gt
            overall_has_pred = overall_has_pred or has_pred

            if   has_gt  and     has_pred: img_res = "TP"
            elif has_gt  and not has_pred: img_res = "FN"
            elif not has_gt  and has_pred: img_res = "FP"
            else:                          img_res = "TN"

            # mean IoU of matched boxes for this image+class
            gt_boxes   = gg["boxes"][gt_mask]
            det_boxes  = pp["boxes"][det_mask]
            img_ious   = []
            gt_matched = np.zeros(n_gt, dtype=bool)
            for pb in det_boxes:
                if n_gt == 0: break
                ious = box_iou_matrix(pb[None], gt_boxes)[0]
                best = int(np.argmax(ious))
                if ious[best] >= iou_thresh and not gt_matched[best]:
                    gt_matched[best] = True
                    img_ious.append(float(ious[best]))

            short = cname.replace("Tuberculosis", "TB") \
                         .replace("Pulmonary", "Pulm")
            row[f"n_gt_{short}"]        = n_gt
            row[f"n_det_{short}"]       = n_det
            row[f"max_score_{short}"]   = round(max_sc, 4)
            row[f"result_{short}"]      = img_res
            row[f"mean_iou_{short}"]    = round(float(np.mean(img_ious))
                                                 if img_ious else 0.0, 4)

        if   overall_has_gt  and     overall_has_pred: row["overall_result"] = "TP"
        elif overall_has_gt  and not overall_has_pred: row["overall_result"] = "FN"
        elif not overall_has_gt  and overall_has_pred: row["overall_result"] = "FP"
        else:                                           row["overall_result"] = "TN"

        rows.append(row)
    return rows


# ─────────────────────────────────────────────────────────────────────────────
#  VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────
GT_COLOURS  = [(0, 220, 90), (255, 100, 0), (120, 80, 255),
               (255, 220, 0), (0, 190, 255)]
PRED_COLOUR = (60, 180, 255)


def save_annotated_image(img_t, gt, preds, label_to_name, out_path,
                         conf=0.50):
    arr = img_t.squeeze().numpy()
    arr = ((arr - arr.min()) / (arr.max() - arr.min() + 1e-9) * 255
           ).astype(np.uint8)
    img  = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    H, W = img.shape[:2]
    for box, lbl in zip(gt["boxes"], gt["labels"]):
        x1, y1, x2, y2 = map(int, box)
        col = GT_COLOURS[(int(lbl)-1) % len(GT_COLOURS)]
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        cv2.putText(img, f"GT:{label_to_name.get(int(lbl), str(lbl))}",
                    (x1, max(y1-4, 10)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, col, 1, cv2.LINE_AA)
    mask = preds["scores"] >= conf
    for box, lbl, sc in zip(preds["boxes"][mask],
                             preds["labels"][mask],
                             preds["scores"][mask]):
        x1, y1, x2, y2 = map(int, box); d = 8
        for x in range(x1, x2, d*2):
            cv2.line(img, (x, y1), (min(x+d, x2), y1), PRED_COLOUR, 1)
            cv2.line(img, (x, y2), (min(x+d, x2), y2), PRED_COLOUR, 1)
        for y in range(y1, y2, d*2):
            cv2.line(img, (x1, y), (x1, min(y+d, y2)), PRED_COLOUR, 1)
            cv2.line(img, (x2, y), (x2, min(y+d, y2)), PRED_COLOUR, 1)
        cv2.putText(img,
                    f"P:{label_to_name.get(int(lbl), str(lbl))} {sc:.2f}",
                    (x1, min(y2+12, H-2)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.36, PRED_COLOUR, 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), img)


def plot_pr_curves(pr_data, out_path):
    colours = ["#00d4c8", "#f59e0b", "#ef4444", "#a78bfa", "#34d399"]
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor("#0b0d12"); ax.set_facecolor("#111827")
    for i, (cls, (pr, rc, ap)) in enumerate(pr_data.items()):
        c = colours[i % len(colours)]
        ax.plot(rc, pr, color=c, linewidth=2, label=f"{cls}  AP={ap:.3f}")
        ax.fill_between(rc, pr, alpha=0.08, color=c)
    ax.set_xlabel("Recall",    color="#94a3b8", fontsize=11)
    ax.set_ylabel("Precision", color="#94a3b8", fontsize=11)
    ax.set_title("Precision–Recall  (IoU=0.50)", color="#e2e8f0",
                 fontsize=13, fontweight="bold")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.05)
    ax.tick_params(colors="#64748b")
    for sp in ax.spines.values(): sp.set_edgecolor("#1e2433")
    ax.grid(True, color="#1e2433", linewidth=0.5)
    ax.legend(facecolor="#0b0d12", edgecolor="#1e2433",
              labelcolor="#e2e8f0", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()


def plot_confusion_summary(img_conf, out_path):
    """
    Bar chart: image-level TP/FP/FN/TN per class side-by-side.
    """
    classes = list(img_conf.keys())
    metrics = ["TP", "FP", "FN", "TN"]
    colours = {"TP": "#3fb950", "FP": "#f85149",
               "FN": "#f59e0b", "TN": "#58a6ff"}
    x = np.arange(len(classes))
    w = 0.2
    fig, ax = plt.subplots(figsize=(max(8, len(classes)*3), 5))
    fig.patch.set_facecolor("#0b0d12"); ax.set_facecolor("#111827")
    for i, m in enumerate(metrics):
        vals = [img_conf[c][m] for c in classes]
        bars = ax.bar(x + i*w, vals, w, label=m,
                      color=colours[m], alpha=0.88,
                      edgecolor="#0b0d12", linewidth=0.5)
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.3, str(v),
                        ha="center", va="bottom",
                        fontsize=9, color="#c9d1d9", fontweight="bold")
    ax.set_xticks(x + w*1.5)
    ax.set_xticklabels(classes, color="#c9d1d9", fontsize=10)
    ax.set_ylabel("Images", color="#c9d1d9")
    ax.set_title("Image-Level Confusion  (TP / FP / FN / TN)",
                 color="#ffffff", fontsize=13, fontweight="bold")
    ax.tick_params(colors="#64748b")
    for sp in ax.spines.values(): sp.set_edgecolor("#1e2433")
    ax.grid(axis="y", color="#1e2433", linewidth=0.5)
    ax.legend(facecolor="#0b0d12", edgecolor="#1e2433",
              labelcolor="#e2e8f0", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    if SAVE_IMAGES:
        (out_dir / "images").mkdir(exist_ok=True)

    sep72 = "─" * 72

    print("=" * 72)
    print("  TB Detection  —  Inference & Evaluation  (v2)")
    print(f"  Device     : {DEVICE}")
    print(f"  XRV        : {'available ✓' if XRV_OK else 'NOT FOUND ✗'}")
    print(f"  Checkpoint : {CKPT_PATH}")
    print(f"  Test set   : {TEST_JSON}")
    print(f"  Output     : {out_dir}")
    print("=" * 72)

    # ── 1. Load checkpoint ────────────────────────────────────────────────────
    print("\n[1/6] Loading checkpoint …")
    ckpt          = torch.load(CKPT_PATH, map_location=DEVICE,
                                weights_only=False)
    num_classes   = ckpt.get("num_classes", 3)
    state_dict    = ckpt["model_state"]
    backbone_type = detect_backbone(state_dict)

    print(f"      Epoch         : {ckpt.get('epoch', '?')}")
    print(f"      Val loss      : {ckpt.get('val_loss', float('nan')):.4f}")
    print(f"      num_classes   : {num_classes}")
    print(f"      Backbone      : {backbone_type}")

    if backbone_type == "densenet" and not XRV_OK:
        print("\n  ✗  torchxrayvision not installed.")
        print("     conda activate tb && pip install torchxrayvision")
        return

    use_xrv_norm = (backbone_type == "densenet")
    model = build_model(num_classes, backbone_type).to(DEVICE)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    real_missing    = [k for k in missing    if "box_predictor" not in k]
    real_unexpected = [k for k in unexpected if "box_predictor" not in k]
    if real_missing or real_unexpected:
        print(f"  ⚠  Missing keys    : {len(real_missing)}")
        print(f"  ⚠  Unexpected keys : {len(real_unexpected)}")
    else:
        print("      ✓ All weights loaded cleanly.")
    model.eval()

    # ── 2. Dataset ────────────────────────────────────────────────────────────
    print("\n[2/6] Loading test dataset …")
    dataset = TestDataset(TEST_IMG_DIR, TEST_JSON, use_xrv_norm=use_xrv_norm)
    loader  = torch.utils.data.DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=2, pin_memory=True, collate_fn=collate_fn,
    )
    label_to_name = dataset.label_to_name
    class_labels  = [l for l in sorted(label_to_name) if l != 0]
    cats          = dataset.coco.loadCats(dataset.coco.getCatIds())
    cats.sort(key=lambda c: c["id"])
    label_to_catid = {i+1: c["id"] for i, c in enumerate(cats)}

    print(f"      Images  : {len(dataset)}")
    print(f"      Classes : {[label_to_name[l] for l in class_labels]}\n")

    # ── 3. Inference ──────────────────────────────────────────────────────────
    print("[3/6] Running inference …")
    all_preds = []; all_gts = []; coco_preds = []
    img_save_count = 0

    with torch.no_grad():
        for images, gts in tqdm(loader, desc="  Inferring", ncols=80):
            outputs = model([img.to(DEVICE) for img in images])
            for img_t, gt, out in zip(images, gts, outputs):
                pred_np = {k: v.cpu().numpy() for k, v in out.items()
                           if k in ("boxes", "labels", "scores")}
                gt_np   = {**gt,
                           "boxes":  gt["boxes"].numpy(),
                           "labels": gt["labels"].numpy()}
                all_preds.append(pred_np)
                all_gts.append(gt_np)

                for box, lbl, sc in zip(pred_np["boxes"],
                                        pred_np["labels"],
                                        pred_np["scores"]):
                    x1, y1, x2, y2 = box
                    coco_preds.append({
                        "image_id":    int(gt["image_id"]),
                        "category_id": label_to_catid.get(int(lbl), int(lbl)),
                        "bbox":  [float(x1), float(y1),
                                  float(x2-x1), float(y2-y1)],
                        "score": float(sc),
                    })

                if SAVE_IMAGES and (MAX_SAVE_IMGS is None
                                    or img_save_count < MAX_SAVE_IMGS):
                    fname = Path(gt["file_name"]).stem
                    save_annotated_image(
                        img_t, gt_np, pred_np, label_to_name,
                        out_dir / "images" / f"{fname}_pred.jpg",
                        conf=CONF_THRESH)
                    img_save_count += 1

    print(f"      {len(coco_preds)} detections  |  "
          f"{img_save_count} images annotated.\n")

    # ── 4. COCO mAP ───────────────────────────────────────────────────────────
    print("[4/6] COCO official mAP …")
    pred_json = out_dir / "predictions.json"
    with open(pred_json, "w") as f:
        json.dump(coco_preds, f)
    coco_gt   = COCO(TEST_JSON)
    coco_dt   = coco_gt.loadRes(str(pred_json))
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.evaluate(); coco_eval.accumulate(); coco_eval.summarize()
    s = coco_eval.stats
    coco_metrics = {
        "mAP@0.50:0.95  (primary)": s[0],
        "mAP@0.50":                 s[1],
        "mAP@0.75":                 s[2],
        "mAP-S  (area < 32²)":      s[3],
        "mAP-M  (32² – 96²)":       s[4],
        "mAP-L  (area > 96²)":      s[5],
        "mAR@1":                    s[6],
        "mAR@10":                   s[7],
        "mAR@100":                  s[8],
    }
    print()

    # ── 5. Per-class box-level + image-level metrics ───────────────────────────
    print("[5/6] Per-class metrics …")
    pr_data    = {}
    per_class  = {}
    img_conf   = {}   # image-level confusion per class

    for lbl in class_labels:
        cls_name = label_to_name[lbl]

        # Box-level AP
        pr50, rc50, ap50 = compute_pr_curve(all_preds, all_gts, lbl, 0.50)
        _,    _,    ap75 = compute_pr_curve(all_preds, all_gts, lbl, 0.75)
        ap_5095 = float(np.mean([
            compute_pr_curve(all_preds, all_gts, lbl, t)[2]
            for t in np.arange(0.50, 1.00, 0.05)
        ]))

        # Box-level TP/FP/FN + mean IoU
        tp, fp, fn, m_ious = compute_box_tp_fp_fn(
            all_preds, all_gts, lbl, IOU_THRESH, CONF_THRESH)
        prec = tp / (tp + fp + 1e-9)
        rec  = tp / (tp + fn + 1e-9)
        f1   = 2 * prec * rec / (prec + rec + 1e-9)
        miou = float(np.mean(m_ious)) if m_ious else 0.0
        n_gt = int(sum((g["labels"] == lbl).sum() for g in all_gts))

        # Image-level TP/FP/FN/TN
        itp, ifp, ifn, itn = compute_image_level_confusion(
            all_preds, all_gts, lbl, CONF_THRESH)
        img_prec = itp / (itp + ifp + 1e-9)
        img_rec  = itp / (itp + ifn + 1e-9)
        img_spec = itn / (itn + ifp + 1e-9)
        img_f1   = 2 * img_prec * img_rec / (img_prec + img_rec + 1e-9)
        n_imgs   = len(all_preds)

        per_class[cls_name] = dict(
            # box-level
            ap_5095=ap_5095, ap50=ap50, ap75=ap75,
            precision=prec, recall=rec, f1=f1,
            tp=tp, fp=fp, fn=fn, mean_iou=miou, n_gt=n_gt,
            # image-level
            img_tp=itp, img_fp=ifp, img_fn=ifn, img_tn=itn,
            img_precision=img_prec, img_recall=img_rec,
            img_specificity=img_spec, img_f1=img_f1,
        )
        pr_data[cls_name]  = (pr50, rc50, ap50)
        img_conf[cls_name] = {"TP": itp, "FP": ifp, "FN": ifn, "TN": itn}

        print(f"      {cls_name}")
        print(f"        Box  — AP50={ap50:.4f}  Prec={prec:.4f}  "
              f"Rec={rec:.4f}  F1={f1:.4f}  mIoU={miou:.4f}")
        print(f"        Img  — TP={itp}  FP={ifp}  FN={ifn}  TN={itn}  "
              f"(of {n_imgs} images)")

    print()
    plot_pr_curves(pr_data, str(out_dir / "pr_curve.png"))
    plot_confusion_summary(img_conf,
                           str(out_dir / "image_confusion_bar.png"))

    # ── 6. Per-image result CSV ────────────────────────────────────────────────
    print("[6/6] Writing per-image results CSV …")
    per_img_rows = build_per_image_table(
        all_preds, all_gts, label_to_name, class_labels,
        conf_thresh=CONF_THRESH, iou_thresh=IOU_THRESH,
    )
    csv_path = out_dir / "per_image_results.csv"
    if per_img_rows:
        fieldnames = list(per_img_rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(per_img_rows)
        print(f"      {len(per_img_rows)} rows → {csv_path}")

        # Quick breakdown
        overall_counts = defaultdict(int)
        for r in per_img_rows:
            overall_counts[r["overall_result"]] += 1
        print(f"      Overall image results: "
              f"TP={overall_counts['TP']}  "
              f"FP={overall_counts['FP']}  "
              f"FN={overall_counts['FN']}  "
              f"TN={overall_counts['TN']}")

    # ── Report ────────────────────────────────────────────────────────────────
    lines = []
    def w(s=""):
        lines.append(s); print(s)

    w(); w("=" * 72)
    w("  TB DETECTION  —  EVALUATION REPORT  (v2)")
    w("=" * 72)
    w(f"  Checkpoint  : {CKPT_PATH}")
    w(f"  Backbone    : {backbone_type}")
    w(f"  Test images : {len(dataset)}")
    w(f"  Conf thresh : {CONF_THRESH}    IoU thresh : {IOU_THRESH}")
    w()

    # ── Standard summary metrics ──────────────────────────────────────────────
    w("  ── STANDARD METRICS (box-level) ──────────────────────────────────")
    w(f"  {'Metric':<30} {'Value':>10}")
    w("  " + sep72)
    w(f"  {'mAP@0.50:0.95':<30} {coco_metrics['mAP@0.50:0.95  (primary)']:>10.4f}")
    w(f"  {'mAP@0.50':<30} {coco_metrics['mAP@0.50']:>10.4f}")
    w(f"  {'mAP@0.75':<30} {coco_metrics['mAP@0.75']:>10.4f}")
    # macro-average box precision / recall / f1 / mIoU across classes
    macro_prec = np.mean([v["precision"] for v in per_class.values()])
    macro_rec  = np.mean([v["recall"]    for v in per_class.values()])
    macro_f1   = np.mean([v["f1"]        for v in per_class.values()])
    macro_miou = np.mean([v["mean_iou"]  for v in per_class.values()])
    w(f"  {'Precision (macro)':<30} {macro_prec:>10.4f}")
    w(f"  {'Recall / Sensitivity (macro)':<30} {macro_rec:>10.4f}")
    w(f"  {'F1 Score (macro)':<30} {macro_f1:>10.4f}")
    w(f"  {'Mean IoU (macro)':<30} {macro_miou:>10.4f}")
    w()

    w("  ── COCO METRICS ───────────────────────────────────────────────────")
    w(f"  {'Metric':<35} {'Value':>10}")
    w("  " + sep72)
    for name, val in coco_metrics.items():
        w(f"  {name:<35} {val:>10.4f}")
    w()

    w("  ── PER-CLASS AP (box-level) ────────────────────────────────────────")
    w(f"  {'Class':<35} {'AP@.5:.95':>10} {'AP@.50':>8} {'AP@.75':>8}")
    w("  " + sep72)
    for cls, m in per_class.items():
        w(f"  {cls:<35} {m['ap_5095']:>10.4f} {m['ap50']:>8.4f} "
          f"{m['ap75']:>8.4f}")
    w()

    w("  ── PER-CLASS BOX-LEVEL METRICS ────────────────────────────────────")
    w(f"  {'Class':<35} {'Prec':>8} {'Recall':>8} "
      f"{'F1':>8} {'MeanIoU':>9}")
    w("  " + sep72)
    for cls, m in per_class.items():
        w(f"  {cls:<35} {m['precision']:>8.4f} {m['recall']:>8.4f} "
          f"{m['f1']:>8.4f} {m['mean_iou']:>9.4f}")
    w()

    w("  ── BOX-LEVEL TP / FP / FN ─────────────────────────────────────────")
    w(f"  {'Class':<35} {'GT':>5} {'TP':>5} {'FP':>5} {'FN':>5}")
    w("  " + sep72)
    tot = defaultdict(int)
    for cls, m in per_class.items():
        w(f"  {cls:<35} {m['n_gt']:>5} {m['tp']:>5} "
          f"{m['fp']:>5} {m['fn']:>5}")
        for k in ("n_gt", "tp", "fp", "fn"): tot[k] += m[k]
    w("  " + sep72)
    w(f"  {'TOTAL':<35} {tot['n_gt']:>5} {tot['tp']:>5} "
      f"{tot['fp']:>5} {tot['fn']:>5}")
    w()

    w("  ── IMAGE-LEVEL TP / FP / FN / TN ──────────────────────────────────")
    w(f"  {'Class':<35} {'TP':>5} {'FP':>5} {'FN':>5} {'TN':>5} "
      f"{'Prec':>7} {'Recall':>7} {'Spec':>7} {'F1':>7}")
    w("  " + sep72)
    for cls, m in per_class.items():
        w(f"  {cls:<35} {m['img_tp']:>5} {m['img_fp']:>5} "
          f"{m['img_fn']:>5} {m['img_tn']:>5} "
          f"{m['img_precision']:>7.4f} {m['img_recall']:>7.4f} "
          f"{m['img_specificity']:>7.4f} {m['img_f1']:>7.4f}")
    w()

    w("  ── CLINICAL SUMMARY ───────────────────────────────────────────────")
    for cls, m in per_class.items():
        w(f"  {cls}")
        w(f"    [ Box-Level ]")
        w(f"    Precision              : {m['precision']*100:>7.2f}%")
        w(f"    Recall (Sensitivity)   : {m['recall']*100:>7.2f}%")
        w(f"    F1 Score               : {m['f1']*100:>7.2f}%")
        w(f"    Mean IoU               : {m['mean_iou']*100:>7.2f}%")
        w(f"    AP@0.50                : {m['ap50']*100:>7.2f}%")
        w(f"    AP@0.50:0.95           : {m['ap_5095']*100:>7.2f}%")
        w(f"    [ Image-Level ]")
        w(f"    TP={m['img_tp']}  FP={m['img_fp']}  "
          f"FN={m['img_fn']}  TN={m['img_tn']}")
        w(f"    Precision              : {m['img_precision']*100:>7.2f}%")
        w(f"    Sensitivity (Recall)   : {m['img_recall']*100:>7.2f}%")
        w(f"    Specificity            : {m['img_specificity']*100:>7.2f}%")
        w(f"    F1 Score               : {m['img_f1']*100:>7.2f}%")
        w()

    w("  ── OUTPUT FILES ───────────────────────────────────────────────────")
    w(f"  metrics_report.txt       → {out_dir / 'metrics_report.txt'}")
    w(f"  per_image_results.csv    → {csv_path}")
    w(f"  predictions.json         → {pred_json}")
    w(f"  pr_curve.png             → {out_dir / 'pr_curve.png'}")
    w(f"  image_confusion_bar.png  → {out_dir / 'image_confusion_bar.png'}")
    if SAVE_IMAGES:
        w(f"  images/                  → {out_dir / 'images'}/"
          f"  ({img_save_count} saved)")
    w("=" * 72)

    (out_dir / "metrics_report.txt").write_text(
        "\n".join(lines), encoding="utf-8")
    print(f"\n  ✅  Done.  Report → {out_dir / 'metrics_report.txt'}\n")


if __name__ == "__main__":
    main()
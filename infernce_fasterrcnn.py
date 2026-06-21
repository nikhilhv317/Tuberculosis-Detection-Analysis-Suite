import torch
import torchvision
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
from tqdm import tqdm
import json
import csv
import numpy as np
from pycocotools.coco import COCO
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# ====================== CONFIG ======================
MODEL_PATH = "best_fasterrcnn_tb_resnet50.pth"
INPUT_DIR = r"E:/TB/dataset/test/tb"
TEST_ANNOTATION_FILE = "annotations_coco_fixed.json"   # ← Put your test annotations here
OUTPUT_DIR = r"E:/TB/inference_results_tb_det"

CONFIDENCE_THRESHOLD = 0.30
IOU_THRESHOLD = 0.5

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

# ====================== MODEL ======================
def get_model(num_classes=2):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


model = get_model(num_classes=2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
model.to(DEVICE)
model.eval()

transform = T.Compose([T.ToTensor()])

# ====================== IoU FUNCTION ======================
def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    if x2 < x1 or y2 < y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return inter / (area1 + area2 - inter + 1e-6)


# ====================== INFERENCE WITH GT ======================
def infer_image(image_path: Path, gt_boxes):
    orig_image = Image.open(image_path).convert("RGB")
    img_tensor = transform(orig_image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred = model(img_tensor)[0]

    pred_boxes = pred['boxes'].cpu().numpy()
    pred_scores = pred['scores'].cpu().numpy()

    draw = ImageDraw.Draw(orig_image)
    detections = []

    tp = fp = 0
    matched_gt = set()

    for pbox, score in zip(pred_boxes, pred_scores):
        if score < CONFIDENCE_THRESHOLD:
            continue

        matched = False
        for i, gbox in enumerate(gt_boxes):
            if i in matched_gt:
                continue
            if calculate_iou(pbox, gbox) >= IOU_THRESHOLD:
                tp += 1
                matched_gt.add(i)
                matched = True
                break

        if not matched:
            fp += 1

        # Draw
        x1, y1, x2, y2 = map(int, pbox)
        draw.rectangle([x1, y1, x2, y2], outline="red", width=4)
        draw.text((x1, max(y1-28, 5)), f"TB {score:.3f}", fill="red")

        detections.append({"confidence": float(score)})

    fn = len(gt_boxes) - len(matched_gt)

    # Save image
    output_path = Path(OUTPUT_DIR) / image_path.name
    orig_image.save(output_path)

    return tp, fp, fn, len(detections)


# ====================== MAIN ======================
if __name__ == '__main__':
    input_dir = Path(INPUT_DIR)
    image_files = list(input_dir.glob("*.jpg")) + list(input_dir.glob("*.png")) + list(input_dir.glob("*.jpeg"))

    # Load Ground Truth
    coco = COCO(TEST_ANNOTATION_FILE)
    print(f"Loaded {len(image_files)} test images and GT annotations.\n")

    total_tp = total_fp = total_fn = 0
    y_true = []
    y_pred = []

    for img_path in tqdm(image_files, desc="Processing"):
        img_id = int(img_path.stem.split('_')[0].replace('tb', '')) if 'tb' in img_path.stem else None
        
        # Get GT boxes for this image
        gt_boxes = []
        if img_id:
            ann_ids = coco.getAnnIds(imgIds=img_id)
            anns = coco.loadAnns(ann_ids)
            for ann in anns:
                x, y, w, h = ann['bbox']
                gt_boxes.append([x, y, x+w, y+h])

        tp, fp, fn, num_dets = infer_image(img_path, gt_boxes)

        total_tp += tp
        total_fp += fp
        total_fn += fn

        # For confusion matrix
        y_true.extend([1] * (tp + fn))      # Actual positives
        y_pred.extend([1] * tp + [0] * fn)  # Predicted

    # ====================== METRICS ======================
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print("\n" + "="*65)
    print("📊 FINAL EVALUATION METRICS")
    print("="*65)
    print(f"Precision     : {precision:.4f}")
    print(f"Recall        : {recall:.4f}")
    print(f"F1 Score      : {f1:.4f}")
    print(f"True Positives: {total_tp}")
    print(f"False Positives: {total_fp}")
    print(f"False Negatives: {total_fn}")
    print("="*65)

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix:")
    print(cm)

    # Save Confusion Matrix Plot
    plt.figure(figsize=(6,5))
    ConfusionMatrixDisplay(cm, display_labels=["Negative", "Positive"]).plot(cmap='Blues')
    plt.title("TB Detection Confusion Matrix")
    plt.savefig(Path(OUTPUT_DIR) / "confusion_matrix.png")
    plt.close()

    # Save metrics
    metrics = {
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "total_images": len(image_files)
    }

    with open(Path(OUTPUT_DIR) / "metrics_summary.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n✅ All results saved in: {OUTPUT_DIR}")
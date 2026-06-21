"""
tb_detection_train.py
======================
Faster R-CNN for TB lesion detection.
Backbone: TorchXRayVision DenseNet-121 pretrained on chest X-ray datasets
          (CheXpert + NIH + MIMIC + PadChest  — "densenet121-res224-all")
          Wrapped with a Feature Pyramid Network (FPN) for multi-scale detection.

Key design decisions
────────────────────
• X-ray-pretrained backbone  → far better low-level features than ImageNet
• FPN over 4 DenseNet scales → detects small & large lesions simultaneously
• Grayscale input normalised to [-1024, 1024] per TorchXRayVision convention
• Multi-class labels preserved from COCO annotations (not collapsed to 1)
• Separate train/val Datasets (no transform leak via random_split)
• CosineAnnealingWarmRestarts LR schedule + early stopping
• Checkpoint saves: best val-loss model + final model + full training log

Requirements
────────────
    pip install torch torchvision torchxrayvision pycocotools tqdm

Usage
─────
    python tb_detection_train.py
"""

import json
import math
import time
import warnings
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms.v2 as T
from torch.utils.data import DataLoader, Subset
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import FeaturePyramidNetwork
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool
from pycocotools.coco import COCO
from tqdm import tqdm

warnings.filterwarnings("ignore")

try:
    import torchxrayvision as xrv
    XRV_OK = True
except ImportError:
    XRV_OK = False
    print("⚠  torchxrayvision not found — run: pip install torchxrayvision")
    print("   Falling back to ImageNet ResNet50 backbone.\n")


# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────────────────────
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRAIN_IMG_DIR   = r"E:/TB/Detection/split/train/images"
VAL_IMG_DIR     = r"E:/TB/Detection/split/val/images"
TRAIN_JSON      = r"E:/TB/Detection/split/train/train_coco.json"
VAL_JSON        = r"E:/TB/Detection/split/val/val_coco.json"
# Test set — run inference separately, never touched during training
TEST_IMG_DIR    = r"E:/TB/Detection/split/test/images"
TEST_JSON       = r"E:/TB/Detection/split/test/test_coco.json"
CKPT_BEST       = "tb_det_densenet_best.pth"
CKPT_FINAL      = "tb_det_densenet_final.pth"
LOG_FILE        = "tb_det_train.log"

BATCH_SIZE      = 32        # DenseNet backbone is heavier; reduce if OOM
NUM_EPOCHS      = 300
PATIENCE        = 70       # early-stop patience
LR              = 5e-4
WEIGHT_DECAY    = 1e-4
VAL_SPLIT       = 0.2      # fraction of data used for validation
SEED            = 42

# Anchor sizes tuned for 512×512 X-rays with small-to-large lesions
ANCHOR_SIZES    = ((16,), (32,), (64,), (128,), (256,))
ANCHOR_RATIOS   = ((0.5, 1.0, 2.0),) * 5

# FPN output channels (standard)
FPN_OUT_CH      = 256

# Minimum box side after transform (pixels) — skip smaller boxes
MIN_BOX_PX      = 6



# ─────────────────────────────────────────────────────────────────────────────
#  BACKBONE: DenseNet121 (TorchXRayVision) + FPN
# ─────────────────────────────────────────────────────────────────────────────

class DenseNetFPN(nn.Module):
    """
    Extracts 4 intermediate feature maps from TorchXRayVision DenseNet-121
    and feeds them into a Feature Pyramid Network.

    Feature map layout for 512×512 input:
      C1 — after transition1 :  128ch, stride 8   (64×64)
      C2 — after transition2 :  256ch, stride 16  (32×32)
      C3 — after transition3 :  512ch, stride 32  (16×16)
      C4 — after denseblock4 : 1024ch, stride 32  (16×16) + BN/ReLU

    FPN maps all to `out_channels` (256) with top-down pathway + extra P6.
    """

    # Channel sizes at each tap point
    _IN_CHANNELS = {"C1": 128, "C2": 256, "C3": 512, "C4": 1024}

    def __init__(self, weights: str = "densenet121-res224-all",
                 out_channels: int = FPN_OUT_CH,
                 freeze_bn: bool = True):
        super().__init__()

        # ── Load X-ray pretrained DenseNet ────────────────────────────────────
        densenet = xrv.models.DenseNet(weights=weights)

        # Pull out the feature sub-networks we need
        feat = densenet.features          # nn.Sequential with named children
        self.stem        = nn.Sequential(feat.conv0, feat.norm0,
                                         feat.relu0, feat.pool0)
        self.denseblock1 = feat.denseblock1
        self.transition1 = feat.transition1   # outputs C1 (128ch)
        self.denseblock2 = feat.denseblock2
        self.transition2 = feat.transition2   # outputs C2 (256ch)
        self.denseblock3 = feat.denseblock3
        self.transition3 = feat.transition3   # outputs C3 (512ch)
        self.denseblock4 = feat.denseblock4
        self.norm5       = feat.norm5         # final BN before classifier
        self.relu5       = nn.ReLU(inplace=True)

        # ── FPN ───────────────────────────────────────────────────────────────
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=list(self._IN_CHANNELS.values()),
            out_channels=out_channels,
            extra_blocks=LastLevelMaxPool(),
        )
        self.out_channels = out_channels

        # Optionally freeze BatchNorm (recommended for small batches)
        if freeze_bn:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
                    for p in m.parameters():
                        p.requires_grad = False

    def forward(self, x):
        # x: (B, 1, H, W) normalised to [-1024, 1024]
        x  = self.stem(x)

        x  = self.denseblock1(x)
        c1 = self.transition1(x)   # 128ch

        x  = self.denseblock2(c1)
        c2 = self.transition2(x)   # 256ch

        x  = self.denseblock3(c2)
        c3 = self.transition3(x)   # 512ch

        c4 = self.denseblock4(c3)
        c4 = self.relu5(self.norm5(c4))   # 1024ch  ✓

        feature_dict = {"C1": c1, "C2": c2, "C3": c3, "C4": c4}
        return self.fpn(feature_dict)


def build_model(num_classes: int) -> nn.Module:
    """
    Assembles Faster R-CNN with:
      • DenseNet-121 (X-ray pretrained) + FPN backbone  — if XRV available
      • ResNet50-FPN fallback                            — otherwise
    num_classes: background (0) + your lesion classes
    """
    if XRV_OK:
        print("[model] Building DenseNet-121 (XRV) + FPN backbone …")
        backbone = DenseNetFPN(
            weights="densenet121-res224-all",
            out_channels=FPN_OUT_CH,
            freeze_bn=True,
        )

        anchor_gen = AnchorGenerator(
            sizes=ANCHOR_SIZES,
            aspect_ratios=ANCHOR_RATIOS,
        )

        roi_pooler = torchvision.ops.MultiScaleRoIAlign(
            featmap_names=["C1", "C2", "C3", "C4", "pool"],
            output_size=7,
            sampling_ratio=2,
        )

        model = FasterRCNN(
            backbone=backbone,
            num_classes=num_classes,
            rpn_anchor_generator=anchor_gen,
            box_roi_pool=roi_pooler,
            # Conservative RPN settings for medical images
            rpn_pre_nms_top_n_train=2000,
            rpn_pre_nms_top_n_test=1000,
            rpn_post_nms_top_n_train=1000,
            rpn_post_nms_top_n_test=500,
            rpn_nms_thresh=0.7,
            rpn_fg_iou_thresh=0.7,
            rpn_bg_iou_thresh=0.3,
            rpn_batch_size_per_image=256,
            rpn_positive_fraction=0.5,
            # ROI head settings
            box_score_thresh=0.05,
            box_nms_thresh=0.4,
            box_detections_per_img=100,
            box_fg_iou_thresh=0.5,
            box_bg_iou_thresh=0.4,
            box_batch_size_per_image=512,
            box_positive_fraction=0.25,
            # Image normalisation for XRV (mean/std handled in dataset)
            image_mean=[0.0],
            image_std=[1.0],
            min_size=448,
            max_size=512,
        )
        print("[model] DenseNet-121 FPN Faster R-CNN ready.\n")

    else:
        # ── Fallback: standard ResNet50-FPN ──────────────────────────────────
        print("[model] Building ResNet50-FPN fallback …")
        from torchvision.models.detection import (
            fasterrcnn_resnet50_fpn,
            FasterRCNN_ResNet50_FPN_Weights,
        )
        model = fasterrcnn_resnet50_fpn(
            weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
            trainable_backbone_layers=3,
        )
        in_feat = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_feat, num_classes)
        print("[model] ResNet50-FPN Faster R-CNN ready.\n")

    return model


# ─────────────────────────────────────────────────────────────────────────────
#  DATASET
# ─────────────────────────────────────────────────────────────────────────────

class TBDetectionDataset(torch.utils.data.Dataset):
    """
    COCO-format dataset for TB detection.

    Normalisation:
      • Converts image to float32 in [0, 1] via ToDtype
      • Then scales to TorchXRayVision range [-1024, 1024]
        using xrv.datasets.normalize()  — only when XRV available
      • Expands to 1-channel tensor  (grayscale kept as-is)
    """

    def __init__(self, img_dir: str, annotation_file: str,
                 transforms=None, is_train: bool = True):
        self.img_dir    = Path(img_dir)
        self.coco       = COCO(annotation_file)
        self.transforms = transforms
        self.is_train   = is_train

        # Only keep images that have at least one annotation
        self.ids = sorted([
            img_id for img_id in self.coco.imgs
            if len(self.coco.getAnnIds(imgIds=img_id)) > 0
        ])

        # Build label map: COCO category_id → contiguous class index (1-based)
        cats = self.coco.loadCats(self.coco.getCatIds())
        cats.sort(key=lambda c: c["id"])
        self.cat_to_label = {c["id"]: i + 1 for i, c in enumerate(cats)}
        self.num_classes  = len(cats) + 1   # +1 for background

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_id   = self.ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]
        img_path = self.img_dir / img_info["file_name"]

        # ── Load image ────────────────────────────────────────────────────────
        image = torchvision.io.read_image(str(img_path))   # uint8, C×H×W

        # Ensure single channel (grayscale)
        if image.shape[0] == 3:
            # Weighted RGB → grey  (ITU-R BT.601)
            r, g, b = image[0:1], image[1:2], image[2:3]
            image = (0.299 * r + 0.587 * g + 0.114 * b).to(torch.uint8)
        elif image.shape[0] == 4:
            image = image[:1]

        # uint8 → float32 numpy [0, 1]  (xrv.normalize expects numpy, not Tensor)
        import numpy as np
        img_np = image.numpy().astype(np.float32) / 255.0   # shape (1, H, W)

        # Scale to [-1024, 1024] as expected by TorchXRayVision
        # Inline the formula: (2 * (x / maxval) - 1) * 1024
        if XRV_OK:
            img_np = (2.0 * img_np - 1.0) * 1024.0

        # Back to torch float32 tensor, shape (1, H, W)
        image = torch.from_numpy(img_np.copy())


        # ── Load annotations ─────────────────────────────────────────────────
        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns    = self.coco.loadAnns(ann_ids)

        boxes, labels = [], []
        for ann in anns:
            x, y, w, h = ann["bbox"]   # COCO xywh
            if w <= MIN_BOX_PX or h <= MIN_BOX_PX:
                continue
            boxes.append([x, y, x + w, y + h])
            labels.append(self.cat_to_label[ann["category_id"]])

        if boxes:
            boxes  = torch.as_tensor(boxes,  dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
        else:
            boxes  = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,),   dtype=torch.int64)

        area    = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        iscrowd = torch.zeros(len(labels), dtype=torch.int64)

        target = {
            "boxes":    boxes,
            "labels":   labels,
            "image_id": torch.tensor([img_id]),
            "area":     area,
            "iscrowd":  iscrowd,
        }

        if self.transforms:
            image, target = self.transforms(image, target)

        return image, target


def collate_fn(batch):
    return tuple(zip(*batch))


# ─────────────────────────────────────────────────────────────────────────────
#  TRANSFORMS
# ─────────────────────────────────────────────────────────────────────────────
# Note: images are already float [-1024,1024]; transforms must NOT re-scale.
# ToDtype is intentionally omitted here — scaling done in dataset.

# Images are float32 single-channel in [-1024, 1024].
# ColorJitter and sharpness ops expect uint8 or [0,1] float — skip them.
# Only geometry transforms are safe here; pixel-level aug is done in the dataset.
train_transform = T.Compose([
    T.RandomHorizontalFlip(p=0.5),
    T.RandomVerticalFlip(p=0.3),
])

val_transform = None   # no augmentation at validation


# ─────────────────────────────────────────────────────────────────────────────
#  TRAIN / VAL SPLIT  (index-level, no transform leak)
# ─────────────────────────────────────────────────────────────────────────────

def split_dataset(img_dir, annotation_file, val_fraction=VAL_SPLIT, seed=SEED):
    """
    Builds two separate Dataset objects sharing the same COCO file
    but with different transform assignments — avoids the transform-leak
    bug that occurs when using random_split on a single dataset.
    """
    # Use train transforms to get all IDs
    full = TBDetectionDataset(img_dir, annotation_file,
                              transforms=None, is_train=True)
    n      = len(full)
    n_val  = max(1, int(n * val_fraction))
    n_train = n - n_val

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g).tolist()
    train_ids = perm[:n_train]
    val_ids   = perm[n_train:]

    train_ds = TBDetectionDataset(img_dir, annotation_file,
                                  transforms=train_transform, is_train=True)
    val_ds   = TBDetectionDataset(img_dir, annotation_file,
                                  transforms=val_transform, is_train=False)

    train_subset = Subset(train_ds, train_ids)
    val_subset   = Subset(val_ds,   val_ids)

    return train_subset, val_subset, full.num_classes


# ─────────────────────────────────────────────────────────────────────────────
#  TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────

def run_epoch(model, loader, optimizer, device, is_train: bool, epoch: int, total: int):
    model.train()   # always train() — needed to get losses in Faster R-CNN

    total_loss = defaultdict(float)
    desc = f"Epoch {epoch:3d}/{total} [{'Train' if is_train else 'Val  '}]"

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for images, targets in tqdm(loader, desc=desc, ncols=90, leave=False):
            images  = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            if is_train:
                optimizer.zero_grad()

            loss_dict = model(images, targets)
            losses    = sum(loss_dict.values())

            if is_train:
                losses.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

            for k, v in loss_dict.items():
                total_loss[k] += v.item()
            total_loss["total"] += losses.item()

    n = len(loader)
    return {k: v / n for k, v in total_loss.items()}


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    print(f"Device : {DEVICE}")
    print(f"XRV    : {'available' if XRV_OK else 'MISSING — using ResNet50 fallback'}\n")

    # ── Data ──────────────────────────────────────────────────────────────────
    print("[data] Loading pre-split datasets …")
    train_ds = TBDetectionDataset(TRAIN_IMG_DIR, TRAIN_JSON,
                                  transforms=train_transform, is_train=True)
    val_ds   = TBDetectionDataset(VAL_IMG_DIR,   VAL_JSON,
                                  transforms=val_transform,   is_train=False)
    num_classes = train_ds.num_classes
    print(f"       Train: {len(train_ds)}  Val: {len(val_ds)}  "
          f"Classes (incl. bg): {num_classes}\n")

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE,
        shuffle=True, num_workers=4,
        pin_memory=True, collate_fn=collate_fn,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=max(1, BATCH_SIZE // 2),
        shuffle=False, num_workers=2,
        pin_memory=True, collate_fn=collate_fn,
        persistent_workers=True,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(num_classes).to(DEVICE)

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] Params: {total_params/1e6:.1f}M total  "
          f"{trainable_params/1e6:.1f}M trainable\n")

    # ── Optimiser: separate LR for backbone vs head ───────────────────────────
    backbone_params = []
    head_params     = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "backbone" in name:
            backbone_params.append(p)
        else:
            head_params.append(p)

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": LR * 0.1},   # fine-tune gently
        {"params": head_params,     "lr": LR},
    ], weight_decay=WEIGHT_DECAY)

    # Cosine annealing with warm restarts — good for fine-tuning
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=20, T_mult=2, eta_min=1e-6
    )

    # ── AMP scaler (mixed precision) ─────────────────────────────────────────
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_loss    = float("inf")
    patience_counter = 0
    log_lines        = ["epoch,train_loss,val_loss,lr,time_s"]

    print("=" * 70)
    print("  TRAINING  (DenseNet-121 XRV + FPN  Faster R-CNN)")
    print("=" * 70)

    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()

        # Train
        train_losses = run_epoch(model, train_loader, optimizer,
                                 DEVICE, is_train=True,
                                 epoch=epoch, total=NUM_EPOCHS)

        # Validate
        val_losses = run_epoch(model, val_loader, optimizer,
                               DEVICE, is_train=False,
                               epoch=epoch, total=NUM_EPOCHS)

        scheduler.step()

        elapsed = time.time() - t0
        lr_now  = optimizer.param_groups[1]["lr"]   # head LR

        # Print per-epoch summary
        print(
            f"Epoch {epoch:3d}/{NUM_EPOCHS}"
            f"  Train: {train_losses['total']:.4f}"
            f"  (cls={train_losses.get('loss_classifier',0):.3f}"
            f"  box={train_losses.get('loss_box_reg',0):.3f}"
            f"  rpn_cls={train_losses.get('loss_objectness',0):.3f}"
            f"  rpn_box={train_losses.get('loss_rpn_box_reg',0):.3f})"
            f"\n          Val:   {val_losses['total']:.4f}"
            f"  LR: {lr_now:.2e}  Time: {elapsed:.0f}s"
        )

        log_lines.append(
            f"{epoch},{train_losses['total']:.6f},"
            f"{val_losses['total']:.6f},{lr_now:.2e},{elapsed:.1f}"
        )

        # Save best
        if val_losses["total"] < best_val_loss:
            best_val_loss = val_losses["total"]
            patience_counter = 0
            torch.save({
                "epoch":      epoch,
                "model_state": model.state_dict(),
                "optim_state": optimizer.state_dict(),
                "val_loss":   best_val_loss,
                "num_classes": num_classes,
            }, CKPT_BEST)
            print(f"          ✓ Best model saved  (val_loss={best_val_loss:.4f})")
        else:
            patience_counter += 1
            print(f"          patience {patience_counter}/{PATIENCE}")

        # Early stop
        if patience_counter >= PATIENCE:
            print(f"\n  Early stopping triggered at epoch {epoch}.")
            break

    # ── Final save ────────────────────────────────────────────────────────────
    torch.save({
        "epoch":       epoch,
        "model_state": model.state_dict(),
        "optim_state": optimizer.state_dict(),
        "val_loss":    val_losses["total"],
        "num_classes": num_classes,
    }, CKPT_FINAL)

    # Write training log
    Path(LOG_FILE).write_text("\n".join(log_lines), encoding="utf-8")

    print("\n" + "=" * 70)
    print("  TRAINING COMPLETE")
    print(f"  Best val loss  : {best_val_loss:.4f}")
    print(f"  Best checkpoint: {CKPT_BEST}")
    print(f"  Final model    : {CKPT_FINAL}")
    print(f"  Training log   : {LOG_FILE}")
    print("=" * 70)
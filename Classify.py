# classify_train.py
"""
TB X-Ray Classification  —  Two-Stage Pipeline
===============================================

Stage 1  (done already):   U-Net segments lungs  →  unet_lung_best.pth
Stage 2  (this script):    Masked lung image fed into a fresh EfficientNet-B2
                           classifier trained from ImageNet weights.

Masking strategies (set MASK_STRATEGY below):
  "soft"   → multiply image by U-Net probability map  (retains edge gradients)
  "hard"   → binary threshold mask, background → -1 (black)
  "crop"   → tight bounding-box crop around lung mask, then resize to IMG_SIZE

Recommended: "soft" for best accuracy.
             "crop" to remove ALL background pixels.

Dataset: Healthy / Sick / TB  — balanced.

Usage
-----
  python classify_train.py
  python classify_train.py --strategy crop
  python classify_train.py --strategy hard
"""

import os
import random
import logging
import argparse
from pathlib import Path
from datetime import datetime
from collections import Counter

import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
import segmentation_models_pytorch as smp
import timm                                   # pip install timm
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns                         # pip install seaborn scikit-learn

from dataloader import get_dataloaders


# ─────────────────────────────────────────────────────────────
#  CONFIGURATION  ← edit these
# ─────────────────────────────────────────────────────────────
BASE_PATH      = r"E:/TB/dataset"
UNET_WEIGHTS   = r"unet_lung_best.pth"
LOG_DIR        = r"E:/TB/Code3/logs"
SAVE_DIR       = r"E:/TB/Code3/checkpoints"

MASK_STRATEGY  = "soft"    # "soft" | "hard" | "crop"
IMG_SIZE       = 224
BATCH_SIZE     = 32
EPOCHS         = 350
PATIENCE       = 70
NUM_CLASSES    = 3          # 0=healthy  1=sick  2=tb

# Learning rates
LR_HEAD        = 3e-4
LR_FINETUNE    = 5e-5       # used after partial unfreeze

# Progressive unfreeze epochs
UNFREEZE_1     = 10         # unfreeze last 2 blocks of classifier backbone
UNFREEZE_2     = 20         # full fine-tune with layer-wise LR decay

CLASS_NAMES    = ["healthy", "sick", "tb"]

DEVICE  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PIN_MEM = torch.cuda.is_available()


# ─────────────────────────────────────────────────────────────
#  LOGGING
# ─────────────────────────────────────────────────────────────
Path(LOG_DIR).mkdir(parents=True, exist_ok=True)
Path(SAVE_DIR).mkdir(parents=True, exist_ok=True)

_ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
log_path = os.path.join(LOG_DIR, f"classify_{_ts}.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(log_path, encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger()


# ══════════════════════════════════════════════════════════════
#  STAGE 1 — U-NET LUNG MASKER
#  Loaded once, kept frozen, runs in eval() mode throughout.
# ══════════════════════════════════════════════════════════════

class LungMasker:
    """
    Wraps the trained U-Net. Given a batch of X-rays it returns
    the same batch with background removed (strategy-dependent).

    All operations happen on DEVICE; gradients are never computed here.
    """

    def __init__(self, weights_path: str, strategy: str = "soft"):
        assert strategy in ("soft", "hard", "crop"), \
            f"Unknown strategy '{strategy}'. Choose: soft | hard | crop"
        self.strategy = strategy

        # Build exact same architecture used in unet_train.py
        self.unet = smp.Unet(
            encoder_name="efficientnet-b2",
            encoder_weights=None,
            in_channels=1,
            classes=1,
            activation=None,
        ).to(DEVICE)

        state = torch.load(weights_path, map_location=DEVICE, weights_only=True)
        self.unet.load_state_dict(state, strict=True)
        self.unet.eval()

        # Frozen permanently — never trains
        for p in self.unet.parameters():
            p.requires_grad = False

        log.info(f"  LungMasker ready  [{strategy}]  ← {weights_path}")

    @torch.no_grad()
    def __call__(self, imgs: torch.Tensor) -> torch.Tensor:
        """
        imgs  : (B, 1, H, W)  float32, normalised to [-1, 1]
        returns masked imgs, same shape
        """
        logits = self.unet(imgs)                        # (B, 1, H, W)
        probs  = torch.sigmoid(logits)                  # soft prob [0,1]

        if self.strategy == "soft":
            # Weighted blend: lung pixels stay, background → -1
            # Retains smooth edges; better gradient signal near lung boundary
            return imgs * probs + (-1.0) * (1.0 - probs)

        elif self.strategy == "hard":
            # Binary mask — clean, crisp background removal
            binary = (probs > 0.5).float()
            return imgs * binary + (-1.0) * (1.0 - binary)

        else:  # "crop"
            # Tight bounding-box crop around lung, then resize back to IMG_SIZE
            # Removes all background pixels; gives the classifier full resolution
            # on the lung region only
            binary = (probs > 0.5).squeeze(1)           # (B, H, W)
            return torch.stack([
                self._crop_to_lung(imgs[i], binary[i])
                for i in range(imgs.shape[0])
            ])

    def _crop_to_lung(self, img: torch.Tensor,
                      mask: torch.Tensor) -> torch.Tensor:
        """
        img  : (1, H, W)
        mask : (H, W)  binary bool/float
        Returns (1, IMG_SIZE, IMG_SIZE)
        """
        H, W = mask.shape
        rows = mask.any(dim=1).nonzero(as_tuple=False)
        cols = mask.any(dim=0).nonzero(as_tuple=False)

        if rows.numel() == 0 or cols.numel() == 0:
            # No lung detected — return full image resized
            return TF.resize(img, [IMG_SIZE, IMG_SIZE],
                             interpolation=TF.InterpolationMode.BILINEAR,
                             antialias=True)

        r0, r1 = int(rows[0].item()),  int(rows[-1].item())
        c0, c1 = int(cols[0].item()),  int(cols[-1].item())

        # 5% padding around bbox so we don't clip lung edges
        pad_r = max(int((r1 - r0) * 0.05), 4)
        pad_c = max(int((c1 - c0) * 0.05), 4)
        r0 = max(r0 - pad_r, 0);  r1 = min(r1 + pad_r, H - 1)
        c0 = max(c0 - pad_c, 0);  c1 = min(c1 + pad_c, W - 1)

        cropped = img[:, r0:r1+1, c0:c1+1]
        return TF.resize(cropped, [IMG_SIZE, IMG_SIZE],
                         interpolation=TF.InterpolationMode.BILINEAR,
                         antialias=True)


# ══════════════════════════════════════════════════════════════
#  STAGE 2 — FRESH EFFICIENTNET-B2 CLASSIFIER
# ══════════════════════════════════════════════════════════════

class LungClassifier(nn.Module):
    """
    Standalone EfficientNet-B2 trained on U-Net masked lung images.

    Why a SEPARATE backbone (not the U-Net encoder)?
    ─────────────────────────────────────────────────
    The U-Net encoder was optimised for pixel-level segmentation loss.
    Its feature hierarchy is tuned to reconstruct spatial maps, not to
    discriminate between disease categories. A fresh backbone trained end-
    to-end on the masked images learns classification-relevant features
    (texture patterns, nodule shapes, infiltrate density) without any
    conflict from the segmentation objective.

    Grayscale adaptation: the ImageNet stem conv (3ch) is converted to
    1ch by averaging the RGB channel weights — preserves pretraining.
    """

    def __init__(self, num_classes: int = 3):
        super().__init__()

        self.backbone = timm.create_model(
            "efficientnet_b2",
            pretrained=True,
            num_classes=0,       # remove built-in head
            global_pool="",      # we define our own pooling
        )

        # ── Adapt stem: 3-channel → 1-channel ───────────────────
        old = self.backbone.conv_stem
        new = nn.Conv2d(
            1, old.out_channels,
            kernel_size=old.kernel_size,
            stride=old.stride,
            padding=old.padding,
            bias=False,
        )
        with torch.no_grad():
            new.weight.data = old.weight.data.mean(dim=1, keepdim=True)
        self.backbone.conv_stem = new

        feat_dim = self.backbone.num_features   # 1408 for EB2

        # ── Classification head ──────────────────────────────────
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(p=0.4),
            nn.Linear(feat_dim, 512),
            nn.GELU(),
            nn.Dropout(p=0.25),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats  = self.backbone.forward_features(x)   # (B, 1408, h, w)
        pooled = self.pool(feats)                    # (B, 1408)
        return self.head(pooled)                     # (B, num_classes)

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_last_n_blocks(self, n: int = 2):
        blocks = list(self.backbone.blocks.children())
        for block in blocks[-n:]:
            for p in block.parameters():
                p.requires_grad = True
        # BatchNorm stats always unfrozen
        for m in self.backbone.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.requires_grad_(True)

    def param_groups_with_lr_decay(self, base_lr: float) -> list:
        """Layer-wise LR decay — deeper = lower LR (standard fine-tuning practice)."""
        blocks = list(self.backbone.blocks.children())
        groups = [
            {"params": self.head.parameters(),               "lr": base_lr},
            {"params": self.pool.parameters(),               "lr": base_lr},
            {"params": self.backbone.conv_head.parameters(), "lr": base_lr * 0.5},
            {"params": self.backbone.bn2.parameters(),       "lr": base_lr * 0.5},
            {"params": self.backbone.conv_stem.parameters(), "lr": base_lr * 0.01},
            {"params": self.backbone.bn1.parameters(),       "lr": base_lr * 0.01},
        ]
        for i, block in enumerate(reversed(blocks)):
            lr = base_lr * (0.7 ** (i + 1))
            groups.append({"params": block.parameters(), "lr": lr})
        return groups


# ══════════════════════════════════════════════════════════════
#  AUGMENTATION  (applied AFTER masking)
# ══════════════════════════════════════════════════════════════

class ClassifyAugment:
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if random.random() < 0.5:
            img = TF.hflip(img)

        if random.random() < 0.5:
            angle = random.uniform(-12, 12)
            img   = TF.rotate(img, angle)

        if random.random() < 0.3:
            _, H, W = img.shape
            cp = random.uniform(0.85, 1.0)
            ch, cw = int(H * cp), int(W * cp)
            i  = random.randint(0, H - ch)
            j  = random.randint(0, W - cw)
            img = TF.resized_crop(img, i, j, ch, cw, [H, W],
                                  interpolation=TF.InterpolationMode.BILINEAR,
                                  antialias=True)

        if random.random() < 0.4:
            img = TF.adjust_brightness(img, random.uniform(0.85, 1.15))
        if random.random() < 0.4:
            img = TF.adjust_contrast(img,   random.uniform(0.85, 1.15))

        return img

augmenter = ClassifyAugment()


# ══════════════════════════════════════════════════════════════
#  INDEXED DATASET WRAPPER
# ══════════════════════════════════════════════════════════════

class IndexedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        return img, label, idx


# ══════════════════════════════════════════════════════════════
#  WEIGHTED SAMPLER  (safeguard even for balanced datasets)
# ══════════════════════════════════════════════════════════════

def make_sampler(dataset) -> WeightedRandomSampler:
    targets = [
        int(dataset[i][1].item()) if hasattr(dataset[i][1], "item")
        else int(dataset[i][1])
        for i in range(len(dataset))
    ]
    counts  = Counter(targets)
    total   = sum(counts.values())
    weights = [total / (NUM_CLASSES * counts[t]) for t in targets]

    log.info("  WeightedRandomSampler:")
    for i, name in enumerate(CLASS_NAMES):
        w = total / (NUM_CLASSES * counts[i]) if counts[i] > 0 else 0.0
        log.info(f"    {name:8s}: count={counts[i]:5d}  weight={w:.5f}")

    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


# ══════════════════════════════════════════════════════════════
#  OPTIMIZER + SCHEDULER HELPERS
# ══════════════════════════════════════════════════════════════

def make_optimizer(model: LungClassifier, stage: str):
    if stage == "head_only":
        params = [
            {"params": model.head.parameters(), "lr": LR_HEAD},
            {"params": model.pool.parameters(), "lr": LR_HEAD},
        ]
        log.info(f"  Optimizer [head_only]  LR={LR_HEAD:.1e}")

    elif stage == "partial":
        blocks = list(model.backbone.blocks.children())
        params = [
            {"params": model.head.parameters(),   "lr": LR_HEAD},
            {"params": model.pool.parameters(),   "lr": LR_HEAD},
            {"params": blocks[-1].parameters(),   "lr": LR_FINETUNE * 0.5},
            {"params": blocks[-2].parameters(),   "lr": LR_FINETUNE * 0.25},
        ]
        log.info(f"  Optimizer [partial]  head={LR_HEAD:.1e}  "
                 f"blk[-1]={LR_FINETUNE*0.5:.1e}  blk[-2]={LR_FINETUNE*0.25:.1e}")

    else:  # "full"
        params = model.param_groups_with_lr_decay(LR_FINETUNE)
        log.info(f"  Optimizer [full]  base_lr={LR_FINETUNE:.1e}  (0.7x layer decay)")

    return torch.optim.AdamW(params, weight_decay=1e-4)


def make_scheduler(optimizer, steps_per_epoch: int, epochs_left: int,
                   warmup_epochs: int = 2):
    max_lrs = [g["lr"] for g in optimizer.param_groups]
    total   = steps_per_epoch * epochs_left
    pct_s   = max(warmup_epochs / max(epochs_left, 1), 0.05)
    return torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=max_lrs, total_steps=total,
        pct_start=pct_s, anneal_strategy="cos",
        div_factor=10.0, final_div_factor=1e4,
    )


# ══════════════════════════════════════════════════════════════
#  TRAIN / EVAL LOOPS
# ══════════════════════════════════════════════════════════════

def train_one_epoch(model, masker, loader, optimizer, scheduler,
                    scaler, criterion):
    model.train()
    total_loss = correct = total = 0

    for imgs, labels, _ in tqdm(loader, desc="  [train]", ncols=80, leave=False):
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

        # U-Net mask — no gradients flow into the masker
        with torch.no_grad():
            imgs = masker(imgs)

        # Augment the already-masked image
        imgs = torch.stack([augmenter(img) for img in imgs])

        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=torch.cuda.is_available()):
            logits = model(imgs)
            loss   = criterion(logits, labels)

        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item()
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += labels.size(0)

    return total_loss / max(len(loader), 1), correct / max(total, 1)


@torch.no_grad()
def eval_one_epoch(model, masker, loader, criterion):
    model.eval()
    total_loss = correct = total = 0
    all_preds, all_labels = [], []

    for imgs, labels, _ in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        imgs = masker(imgs)

        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=torch.cuda.is_available()):
            logits = model(imgs)
            loss   = criterion(logits, labels)

        total_loss += loss.item()
        preds       = logits.argmax(1)
        correct    += (preds == labels).sum().item()
        total      += labels.size(0)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    return (total_loss / max(len(loader), 1),
            correct    / max(total, 1),
            all_preds, all_labels)


# ══════════════════════════════════════════════════════════════
#  VISUALISATION HELPERS
# ══════════════════════════════════════════════════════════════

def save_mask_samples(masker, loader, strategy: str, n: int = 8):
    """Side-by-side grid: original | masked — visual sanity check."""
    imgs, labels, _ = next(iter(loader))
    imgs = imgs[:n].to(DEVICE)

    with torch.no_grad():
        masked = masker(imgs)

    imgs   = imgs.cpu()
    masked = masked.cpu()

    fig, axes = plt.subplots(2, n, figsize=(n * 2.5, 5))
    for col in range(n):
        cls = CLASS_NAMES[labels[col].item()] if labels[col].item() < len(CLASS_NAMES) else "?"
        axes[0][col].imshow(imgs[col].squeeze(),   cmap="gray", vmin=-1, vmax=1)
        axes[0][col].set_title(f"orig\n{cls}", fontsize=7)
        axes[0][col].axis("off")
        axes[1][col].imshow(masked[col].squeeze(), cmap="gray", vmin=-1, vmax=1)
        axes[1][col].set_title(strategy, fontsize=7)
        axes[1][col].axis("off")

    plt.suptitle(f"U-Net Masking — strategy: {strategy}", fontsize=9)
    plt.tight_layout()
    path = os.path.join(LOG_DIR, f"mask_samples_{strategy}_{_ts}.png")
    plt.savefig(path, dpi=150); plt.close()
    log.info(f"  Mask sample grid → {path}")


def save_confusion_matrix(y_true, y_pred, path: str):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Test Confusion Matrix")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    log.info(f"  Confusion matrix → {path}")


def save_training_curves(history: dict, path: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["train_loss"], label="train", color="steelblue")
    axes[0].plot(history["val_loss"],   label="val",   color="darkorange")
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(True)
    axes[1].plot(history["train_acc"],  label="train", color="steelblue")
    axes[1].plot(history["val_acc"],    label="val",   color="darkorange")
    axes[1].set_title("Accuracy"); axes[1].legend(); axes[1].grid(True)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    log.info(f"  Training curves → {path}")


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

def main(strategy: str):
    log.info("=" * 65)
    log.info("TB Classification — U-Net Masked + Fresh EfficientNet-B2")
    log.info(f"Device        : {DEVICE}")
    log.info(f"Mask strategy : {strategy}")
    log.info(f"Classes       : {CLASS_NAMES}")
    log.info(f"Epochs        : {EPOCHS}   Batch: {BATCH_SIZE}   Patience: {PATIENCE}")
    log.info(f"LR head       : {LR_HEAD:.1e}   LR finetune: {LR_FINETUNE:.1e}")
    log.info(f"Unfreeze at   : epoch {UNFREEZE_1} (partial) → {UNFREEZE_2} (full)")
    log.info("=" * 65)

    # ── 1. Frozen U-Net masker ────────────────────────────────────
    masker = LungMasker(UNET_WEIGHTS, strategy=strategy)

    # ── 2. Datasets ───────────────────────────────────────────────
    train_base, val_base, test_base = get_dataloaders(
        base_path=BASE_PATH,
        batch_size=BATCH_SIZE,
        num_workers=8,
        use_equalize=True,
        img_size=(IMG_SIZE, IMG_SIZE),
        pin_memory=PIN_MEM,
    )

    train_sampler = make_sampler(train_base.dataset)

    train_loader = DataLoader(
        IndexedDataset(train_base.dataset),
        batch_size=BATCH_SIZE,
        sampler=train_sampler,
        num_workers=8,
        pin_memory=PIN_MEM,
        drop_last=False,
    )
    val_loader = DataLoader(
        IndexedDataset(val_base.dataset),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=8,
        pin_memory=PIN_MEM,
    )
    test_loader = DataLoader(
        IndexedDataset(test_base.dataset),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=8,
        pin_memory=PIN_MEM,
    )

    # ── 3. Visual sanity check ────────────────────────────────────
    log.info("\nSaving mask sample grid for visual check...")
    save_mask_samples(masker, train_loader, strategy)

    # ── 4. Classifier ─────────────────────────────────────────────
    log.info("\nBuilding fresh EfficientNet-B2 classifier...")
    model = LungClassifier(num_classes=NUM_CLASSES).to(DEVICE)
    model.freeze_backbone()   # head-only phase initially

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    steps_per_epoch = len(train_loader)
    optimizer = make_optimizer(model, "head_only")
    scheduler = make_scheduler(optimizer, steps_per_epoch, EPOCHS)
    scaler    = torch.amp.GradScaler(enabled=torch.cuda.is_available())

    torch.backends.cudnn.benchmark = True

    # ── 5. Training loop ──────────────────────────────────────────
    best_val_acc     = 0.0
    best_val_loss    = float("inf")
    patience_counter = 0
    best_ckpt        = os.path.join(SAVE_DIR, f"classify_best_{strategy}.pth")

    history = {"train_loss": [], "val_loss": [],
               "train_acc":  [], "val_acc":  []}

    log.info("\nStarting training...\n")

    for epoch in range(EPOCHS):

        # ── Stage 1: partial unfreeze ─────────────────────────────
        if epoch == UNFREEZE_1:
            model.unfreeze_last_n_blocks(n=2)
            optimizer = make_optimizer(model, "partial")
            scheduler = make_scheduler(optimizer, steps_per_epoch,
                                       EPOCHS - epoch, warmup_epochs=1)
            scaler    = torch.amp.GradScaler(enabled=torch.cuda.is_available())
            log.info(f"\n[Epoch {epoch+1}] Partial unfreeze — last 2 backbone blocks")

        # ── Stage 2: full unfreeze ────────────────────────────────
        if epoch == UNFREEZE_2:
            for p in model.backbone.parameters():
                p.requires_grad = True
            optimizer = make_optimizer(model, "full")
            scheduler = make_scheduler(optimizer, steps_per_epoch,
                                       EPOCHS - epoch, warmup_epochs=1)
            scaler    = torch.amp.GradScaler(enabled=torch.cuda.is_available())
            log.info(f"\n[Epoch {epoch+1}] Full unfreeze — layer-wise LR decay")

        # ── Train / validate ──────────────────────────────────────
        train_loss, train_acc = train_one_epoch(
            model, masker, train_loader, optimizer, scheduler, scaler, criterion
        )
        val_loss, val_acc, val_preds, val_labels = eval_one_epoch(
            model, masker, val_loader, criterion
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        lr_now = optimizer.param_groups[0]["lr"]
        log.info(
            f"Epoch {epoch+1:02d}/{EPOCHS} | "
            f"Train  loss={train_loss:.4f}  acc={train_acc:.4f} | "
            f"Val  loss={val_loss:.4f}  acc={val_acc:.4f} | "
            f"Best={best_val_acc:.4f} | LR={lr_now:.2e}"
        )

        # ── Checkpoint ────────────────────────────────────────────
        if val_acc > best_val_acc:
            best_val_acc  = val_acc
            best_val_loss = val_loss
            patience_counter = 0
            torch.save({
                "epoch":       epoch + 1,
                "model_state": model.state_dict(),
                "val_acc":     val_acc,
                "val_loss":    val_loss,
                "strategy":    strategy,
                "class_names": CLASS_NAMES,
                "num_classes": NUM_CLASSES,
            }, best_ckpt)
            log.info(f"   → Best model saved  (val_acc={best_val_acc:.4f})")
        else:
            patience_counter += 1
            log.info(f"   → No improvement ({patience_counter}/{PATIENCE})")

        if patience_counter >= PATIENCE:
            log.info("Early stopping triggered!")
            break

    # ── 6. Test evaluation ────────────────────────────────────────
    log.info("\n" + "=" * 65)
    log.info("Loading best checkpoint for test evaluation...")
    ckpt = torch.load(best_ckpt, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    test_loss, test_acc, test_preds, test_labels = eval_one_epoch(
        model, masker, test_loader, criterion
    )

    report = classification_report(
        test_labels, test_preds, target_names=CLASS_NAMES, digits=4
    )
    log.info(f"\nTest Loss : {test_loss:.4f}")
    log.info(f"Test Acc  : {test_acc:.4f}")
    log.info(f"\n{report}")

    # ── 7. Plots ──────────────────────────────────────────────────
    save_confusion_matrix(
        test_labels, test_preds,
        path=os.path.join(LOG_DIR, f"confusion_{strategy}_{_ts}.png"),
    )
    save_training_curves(
        history,
        path=os.path.join(LOG_DIR, f"curves_{strategy}_{_ts}.png"),
    )

    # ── 8. Final save ─────────────────────────────────────────────
    final_ckpt = os.path.join(SAVE_DIR, f"classify_final_{strategy}.pth")
    torch.save({
        "model_state":  model.state_dict(),
        "best_val_acc": best_val_acc,
        "test_acc":     test_acc,
        "strategy":     strategy,
        "class_names":  CLASS_NAMES,
        "num_classes":  NUM_CLASSES,
    }, final_ckpt)

    log.info("=" * 65)
    log.info("Done!")
    log.info(f"Best Val Acc : {best_val_acc:.4f}")
    log.info(f"Test Acc     : {test_acc:.4f}")
    log.info(f"Best ckpt    : {best_ckpt}")
    log.info(f"Final ckpt   : {final_ckpt}")
    log.info(f"Log          : {log_path}")
    log.info("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--strategy",
        choices=["soft", "hard", "crop"],
        default=MASK_STRATEGY,
        help=(
            "soft: image × sigmoid prob map  (recommended)\n"
            "hard: binary mask, background → black\n"
            "crop: tight lung bbox crop + resize"
        ),
    )
    args = parser.parse_args()
    main(args.strategy)
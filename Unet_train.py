# unet_train.py
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp
import torchvision.transforms.functional as TF
import random
from collections import Counter
from dataloader import get_dataloaders
from tqdm import tqdm
import os
import logging
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path
from torch.utils.data import WeightedRandomSampler

# ─────────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────────
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 32
EPOCHS     = 80
IMG_SIZE   = 224
PATIENCE   = 20          # increased — OneCycleLR needs more time

# Learning rates
LR_DECODER          = 1e-4
LR_ENCODER_UNFREEZE = 2e-5

UNFREEZE_EPOCH   = 10    # let decoder plateau first
UNFREEZE_EPOCH_2 = 18    # full unfreeze with layer-wise LR decay
WARMUP_EPOCHS    = 2

BASE_PATH  = r"E:/TB/dataset"
LOG_DIR    = r"E:/TB/logs"

EXPECTED_LUNG_MIN_PCT = 10.0
EXPECTED_LUNG_MAX_PCT = 55.0


# ─────────────────────────────────────────────────────────────
#  LOGGING SETUP
# ─────────────────────────────────────────────────────────────
Path(LOG_DIR).mkdir(parents=True, exist_ok=True)
log_path = os.path.join(LOG_DIR, f"unet_train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(log_path, encoding="utf-8"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger()


# ══════════════════════════════════════════════════════════════
#  AUGMENTATION
# ══════════════════════════════════════════════════════════════

class JointAugment:
    """
    Geometry-safe augmentation: same spatial transform applied to
    both image and mask. Intensity jitter on image only.
    """
    def __call__(self, img: torch.Tensor, mask: torch.Tensor):
        # Random horizontal flip
        if random.random() < 0.5:
            img  = TF.hflip(img)
            mask = TF.hflip(mask)

        # Random rotation +-10 deg
        if random.random() < 0.5:
            angle = random.uniform(-10, 10)
            img  = TF.rotate(img,  angle)
            mask = TF.rotate(mask, angle)

        # Random brightness / contrast on image only
        if random.random() < 0.4:
            img = TF.adjust_brightness(img, random.uniform(0.85, 1.15))
        if random.random() < 0.4:
            img = TF.adjust_contrast(img, random.uniform(0.85, 1.15))

        # Random zoom crop + resize
        if random.random() < 0.3:
            _, H, W = img.shape
            crop_pct = random.uniform(0.85, 1.0)
            ch, cw   = int(H * crop_pct), int(W * crop_pct)
            i = random.randint(0, H - ch)
            j = random.randint(0, W - cw)
            img  = TF.resized_crop(img,  i, j, ch, cw, [H, W])
            mask = TF.resized_crop(mask, i, j, ch, cw, [H, W],
                                   interpolation=TF.InterpolationMode.NEAREST)

        return img, mask

augment = JointAugment()


# ══════════════════════════════════════════════════════════════
#  MASK LOADING + FILTERING
# ══════════════════════════════════════════════════════════════

def load_and_filter_masks(masks_pt_path: str, split_name: str):
    raw = torch.load(masks_pt_path, map_location="cpu", weights_only=True)

    good_mask_dict = {}
    bad_count      = 0

    for idx, mask in raw.items():
        mask = mask.float()
        if mask.max() > 1.0:
            mask = mask / 255.0

        pct = float((mask > 0.5).float().mean().item() * 100)
        if EXPECTED_LUNG_MIN_PCT <= pct <= EXPECTED_LUNG_MAX_PCT:
            good_mask_dict[idx] = mask
        else:
            bad_count += 1

    total = len(raw)
    good  = len(good_mask_dict)
    log.info(f"  [{split_name}] masks loaded : {total}  "
             f"good={good}  bad/skipped={bad_count}  "
             f"({bad_count / total * 100:.1f}% filtered out)")

    return good_mask_dict, set(good_mask_dict.keys())


# ══════════════════════════════════════════════════════════════
#  CLASS IMBALANCE AUDIT
# ══════════════════════════════════════════════════════════════

def audit_dataset(base_loader, masks: dict, split_name: str):
    """
    Logs per-class image counts and average lung mask coverage.
    Call this before training to catch imbalance and mask quality issues.
    """
    dataset = base_loader.dataset
    class_counts      = Counter()
    mask_pct_by_class = {}

    for idx in range(len(dataset)):
        img, label = dataset[idx]
        label_int = label.item() if hasattr(label, 'item') else label
        cls = dataset.classes[label_int]
        class_counts[cls] += 1

        if idx in masks:
            pct = float((masks[idx] > 0.5).float().mean().item() * 100)
            mask_pct_by_class.setdefault(cls, []).append(pct)

    log.info(f"\n[{split_name}] Class distribution:")
    for cls, count in sorted(class_counts.items()):
        pcts = mask_pct_by_class.get(cls, [])
        if pcts:
            log.info(
                f"  {cls:8s}: {count:5d} images  |  "
                f"masks with good coverage: {len(pcts):5d}  |  "
                f"avg lung area: {sum(pcts)/len(pcts):.1f}%  |  "
                f"range: [{min(pcts):.1f}%, {max(pcts):.1f}%]"
            )
        else:
            log.info(f"  {cls:8s}: {count:5d} images  |  NO valid masks")
    log.info("")


def visualize_masks_by_class(dataset, masks: dict, n_per_class: int = 4,
                              save_path: str = "mask_audit.png"):
    """
    Saves a grid of image/mask pairs grouped by class.
    Run once before training to visually verify mask quality per class.
    """
    by_class = {}
    for idx in range(len(dataset)):
        img, label = dataset[idx]
        label_int = label.item() if hasattr(label, 'item') else label
        cls = dataset.classes[label_int]
        if idx in masks and len(by_class.get(cls, [])) < n_per_class:
            by_class.setdefault(cls, []).append((img, masks[idx], idx))

    n_classes = len(by_class)
    fig, axes = plt.subplots(
        n_classes, n_per_class * 2,
        figsize=(n_per_class * 5, n_classes * 3)
    )
    if n_classes == 1:
        axes = [axes]

    for row, (cls, samples) in enumerate(sorted(by_class.items())):
        for col, (img, mask, idx) in enumerate(samples):
            ax_img  = axes[row][col * 2]
            ax_mask = axes[row][col * 2 + 1]

            ax_img.imshow(img.squeeze().numpy(), cmap="gray")
            ax_img.set_title(f"{cls} [{idx}]", fontsize=8)
            ax_img.axis("off")

            ax_mask.imshow(mask.squeeze().numpy(), cmap="hot", vmin=0, vmax=1)
            pct = float((mask > 0.5).float().mean().item() * 100)
            ax_mask.set_title(f"lung {pct:.1f}%", fontsize=8)
            ax_mask.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    log.info(f"Saved mask audit grid → {save_path}")


# ══════════════════════════════════════════════════════════════
#  WEIGHTED SAMPLER  (fixes class imbalance)
# ══════════════════════════════════════════════════════════════

def make_weighted_sampler(dataset, good_indices: set) -> WeightedRandomSampler:
    """
    Each sample is weighted by 1 / class_frequency so that under-represented
    classes (tb, sick) are seen as often as the majority class (health).
    Samples without a valid mask get weight=0 so they are never drawn.
    """
    # FIX: call .item() to convert label tensor → int for Counter to work correctly
    targets = [
        dataset[i][1].item() if hasattr(dataset[i][1], 'item') else dataset[i][1]
        for i in range(len(dataset))
    ]
    class_counts = Counter(targets)

    # Base weight = inverse class frequency
    weights = []
    for idx, label in enumerate(targets):
        if idx in good_indices:
            weights.append(1.0 / class_counts[label])
        else:
            weights.append(0.0)   # no valid mask → never sampled

    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights),
        replacement=True
    )

    # Log effective distribution
    cls_names = dataset.classes
    log.info("  WeightedRandomSampler class weights:")
    for label, cls in enumerate(cls_names):
        w = 1.0 / class_counts[label] if class_counts[label] > 0 else 0
        log.info(f"    {cls:8s}: count={class_counts[label]:5d}  weight={w:.6f}")

    return sampler


# ══════════════════════════════════════════════════════════════
#  PICKLABLE COLLATOR
# ══════════════════════════════════════════════════════════════

class MaskCollator:
    def __init__(self, good_indices: set, masks: dict, do_augment: bool = False):
        self.good_indices = good_indices
        self.masks        = masks
        self.do_augment   = do_augment

    def __call__(self, batch):
        filtered = [(img, lbl, idx) for img, lbl, idx in batch
                    if idx in self.good_indices]
        if not filtered:
            return None

        imgs_out  = []
        masks_out = []

        for img, lbl, idx in filtered:
            mask = self.masks[idx].unsqueeze(0)   # (1, H, W)
            if self.do_augment:
                img, mask = augment(img, mask)
            imgs_out.append(img)
            masks_out.append(mask)

        imgs_tensor   = torch.stack(imgs_out)
        masks_tensor  = torch.stack(masks_out)
        labels_tensor = torch.stack([item[1] for item in filtered])
        return imgs_tensor, masks_tensor, labels_tensor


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
#  OPTIMIZER + SCHEDULER
# ══════════════════════════════════════════════════════════════

def build_optimizer_frozen(model):
    """Decoder + head only — encoder frozen."""
    param_groups = [
        {"params": [p for p in model.decoder.parameters()           if p.requires_grad], "lr": LR_DECODER},
        {"params": [p for p in model.segmentation_head.parameters() if p.requires_grad], "lr": LR_DECODER},
    ]
    log.info(f"  Optimizer: decoder-only  LR={LR_DECODER:.1e}")
    return torch.optim.AdamW(param_groups, weight_decay=1e-4)


def build_optimizer_partial(model):
    """Decoder + last 2 encoder blocks."""
    encoder_blocks = list(model.encoder.children())
    param_groups = [
        {"params": model.decoder.parameters(),           "lr": LR_DECODER},
        {"params": model.segmentation_head.parameters(), "lr": LR_DECODER},
        {"params": encoder_blocks[-1].parameters(),      "lr": 1e-5},
        {"params": encoder_blocks[-2].parameters(),      "lr": 5e-6},
    ]
    log.info(f"  Optimizer: partial unfreeze  decoder={LR_DECODER:.1e}  "
             f"enc[-1]=1e-5  enc[-2]=5e-6")
    return torch.optim.AdamW(param_groups, weight_decay=1e-4)


def build_optimizer_full(model):
    """Full model with layer-wise LR decay (deeper = lower LR)."""
    encoder_blocks = list(model.encoder.children())
    param_groups = [
        {"params": model.decoder.parameters(),           "lr": LR_DECODER},
        {"params": model.segmentation_head.parameters(), "lr": LR_DECODER},
    ]
    for i, block in enumerate(reversed(encoder_blocks)):
        lr = LR_ENCODER_UNFREEZE * (0.7 ** i)
        param_groups.append({"params": block.parameters(), "lr": lr})
    lrs = [pg["lr"] for pg in param_groups]
    log.info(f"  Optimizer: full unfreeze  LRs={[f'{l:.1e}' for l in lrs]}")
    return torch.optim.AdamW(param_groups, weight_decay=1e-4)


def build_scheduler(optimizer, steps_per_epoch: int, epochs_remaining: int,
                    warmup_epochs: int = WARMUP_EPOCHS):
    """
    OneCycleLR: linear warmup then cosine annealing.
    Predictable, no per-epoch math needed — just call scheduler.step() once per batch.
    """
    max_lrs    = [pg["lr"] for pg in optimizer.param_groups]
    total_steps = steps_per_epoch * epochs_remaining
    pct_start   = max(warmup_epochs / max(epochs_remaining, 1), 0.05)

    log.info(f"  Scheduler: OneCycleLR  "
             f"total_steps={total_steps}  warmup={warmup_epochs} epochs  "
             f"max_lr={[f'{l:.1e}' for l in max_lrs]}")

    return torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lrs,
        total_steps=total_steps,
        pct_start=pct_start,
        anneal_strategy="cos",
        div_factor=10.0,
        final_div_factor=1e4,
    )


# ══════════════════════════════════════════════════════════════
#  LOSS  (Tversky + Focal — more stable than Dice+BCE)
# ══════════════════════════════════════════════════════════════

# alpha=0.3 / beta=0.7 → penalises false negatives more
# (missing lung tissue is worse than over-segmenting)
tversky_loss = smp.losses.TverskyLoss(mode="binary", alpha=0.3, beta=0.7)
focal_loss   = smp.losses.FocalLoss(mode="binary", gamma=2.0)

def loss_fn(pred, target):
    return 0.7 * tversky_loss(pred, target) + 0.3 * focal_loss(pred, target)


# ══════════════════════════════════════════════════════════════
#  METRICS
# ══════════════════════════════════════════════════════════════

def compute_iou(preds_logits, masks):
    preds_binary = (torch.sigmoid(preds_logits) > 0.5).long()
    tp, fp, fn, tn = smp.metrics.get_stats(preds_binary, masks.long(), mode="binary")
    return smp.metrics.iou_score(tp, fp, fn, tn, reduction="micro").item()


# ══════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    log.info("=" * 60)
    log.info("U-Net Lung Segmentation Training")
    log.info(f"Device        : {DEVICE}")
    log.info(f"Base path     : {BASE_PATH}")
    log.info(f"Log file      : {log_path}")
    log.info(f"Epochs        : {EPOCHS}  |  Batch: {BATCH_SIZE}  |  Patience: {PATIENCE}")
    log.info(f"LR decoder    : {LR_DECODER:.1e}")
    log.info(f"LR encoder    : partial unfreeze epoch {UNFREEZE_EPOCH} → "
             f"full unfreeze epoch {UNFREEZE_EPOCH_2}")
    log.info(f"Mask range    : [{EXPECTED_LUNG_MIN_PCT}%-{EXPECTED_LUNG_MAX_PCT}%]")
    log.info("=" * 60)

    # ── 1. Load datasets ─────────────────────────────────────────
    train_loader_base, val_loader_base, _ = get_dataloaders(
        base_path=BASE_PATH,
        batch_size=BATCH_SIZE,
        num_workers=8,
        use_equalize=True,
        img_size=(IMG_SIZE, IMG_SIZE),
    )

    # ── 2. Load + filter masks ───────────────────────────────────
    log.info("Loading and filtering precomputed lung masks...")

    train_masks, train_good_idx = load_and_filter_masks(
        os.path.join(BASE_PATH, "train_masks", "lung_masks.pt"), "train")
    val_masks, val_good_idx = load_and_filter_masks(
        os.path.join(BASE_PATH, "val_masks", "lung_masks.pt"), "val")

    log.info(f"  Training on   {len(train_masks)} / {len(train_loader_base.dataset)} samples")
    log.info(f"  Validating on {len(val_masks)}  / {len(val_loader_base.dataset)} samples")

    # ── 3. Audit class distribution + mask quality ───────────────
    log.info("Auditing class distribution and mask quality...")
    audit_dataset(train_loader_base, train_masks, "train")
    audit_dataset(val_loader_base,   val_masks,   "val")

    # Visual sanity check — saves mask_audit.png, review before training
    visualize_masks_by_class(
        train_loader_base.dataset, train_masks,
        n_per_class=4,
        save_path=os.path.join(LOG_DIR, "mask_audit_train.png")
    )

    # ── 4. Build weighted sampler ────────────────────────────────
    log.info("Building weighted sampler to correct class imbalance...")
    train_sampler = make_weighted_sampler(
        train_loader_base.dataset, train_good_idx
    )

    PIN = torch.cuda.is_available()

    # NOTE: sampler=... replaces shuffle=True
    train_loader = torch.utils.data.DataLoader(
        IndexedDataset(train_loader_base.dataset),
        batch_size=BATCH_SIZE,
        sampler=train_sampler,        # ← weighted sampler here
        num_workers=8,
        pin_memory=PIN,
        drop_last=False,
        collate_fn=MaskCollator(train_good_idx, train_masks, do_augment=True),
    )
    val_loader = torch.utils.data.DataLoader(
        IndexedDataset(val_loader_base.dataset),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=8,
        pin_memory=PIN,
        drop_last=False,
        collate_fn=MaskCollator(val_good_idx, val_masks, do_augment=False),
    )

    # ── 5. Sanity checks ─────────────────────────────────────────
    sample_mask = next(iter(train_masks.values()))
    lung_pct    = (sample_mask > 0.5).float().mean().item() * 100
    log.info(f"Sample mask → shape: {sample_mask.shape}, "
             f"lung area: {lung_pct:.1f}%, "
             f"range: [{sample_mask.min():.3f}, {sample_mask.max():.3f}]")

    sample_batch = next(iter(train_loader))
    if sample_batch is not None:
        _imgs, _masks, _ = sample_batch
        log.info(f"Image tensor  → shape: {_imgs.shape},  "
                 f"range: [{_imgs.min():.3f}, {_imgs.max():.3f}]")
        log.info(f"Mask tensor   → shape: {_masks.shape}, "
                 f"unique vals: {_masks.unique().tolist()[:8]}")
        del _imgs, _masks

    # ── 6. Model ─────────────────────────────────────────────────
    log.info("Building U-Net model (efficientnet-b2)...")
    model = smp.Unet(
        encoder_name="efficientnet-b2",
        encoder_weights="imagenet",
        in_channels=1,
        classes=1,
        activation=None,
    ).to(DEVICE)

    for param in model.encoder.parameters():
        param.requires_grad = False
    log.info(f"Encoder frozen — partial unfreeze at epoch {UNFREEZE_EPOCH}, "
             f"full unfreeze at epoch {UNFREEZE_EPOCH_2}")

    steps_per_epoch = len(train_loader)
    optimizer = build_optimizer_frozen(model)
    scheduler = build_scheduler(optimizer, steps_per_epoch, EPOCHS)

    scaler = torch.amp.GradScaler()
    torch.backends.cudnn.benchmark = True

    # ── 7. Training loop ─────────────────────────────────────────
    log.info("Starting training...\n")

    best_val_loss    = float("inf")
    best_val_iou     = 0.0
    patience_counter = 0
    best_model_path  = "unet_lung_best.pth"

    for epoch in range(EPOCHS):

        # ── Unfreeze stage 1: last 2 encoder blocks ──────────────
        if epoch == UNFREEZE_EPOCH:
            encoder_blocks = list(model.encoder.children())
            for block in encoder_blocks[-2:]:
                for param in block.parameters():
                    param.requires_grad = True
            optimizer = build_optimizer_partial(model)
            scheduler = build_scheduler(optimizer, steps_per_epoch,
                                        EPOCHS - epoch, warmup_epochs=1)
            log.info(f"Epoch {epoch+1:02d} — Partial encoder unfreeze (last 2 blocks)")

        # ── Unfreeze stage 2: full encoder with LR decay ─────────
        if epoch == UNFREEZE_EPOCH_2:
            for param in model.encoder.parameters():
                param.requires_grad = True
            optimizer = build_optimizer_full(model)
            scheduler = build_scheduler(optimizer, steps_per_epoch,
                                        EPOCHS - epoch, warmup_epochs=1)
            log.info(f"Epoch {epoch+1:02d} — Full encoder unfreeze with LR decay")

        # ── Train ─────────────────────────────────────────────────
        model.train()
        train_loss    = 0.0
        train_iou     = 0.0
        train_batches = 0

        progress = tqdm(train_loader, desc=f"Epoch {epoch+1:02d}/{EPOCHS} [Train]")

        for batch in progress:
            if batch is None:
                continue

            imgs, batch_masks, _ = batch
            imgs        = imgs.to(DEVICE)
            batch_masks = batch_masks.to(DEVICE)

            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                preds = model(imgs)
                loss  = loss_fn(preds, batch_masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()   # OneCycleLR steps once per batch

            train_loss    += loss.item()
            train_iou     += compute_iou(preds.detach().float(), batch_masks)
            train_batches += 1
            progress.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_train_loss = train_loss / max(train_batches, 1)
        avg_train_iou  = train_iou  / max(train_batches, 1)

        # ── Validate ──────────────────────────────────────────────
        model.eval()
        val_loss    = 0.0
        val_iou     = 0.0
        val_batches = 0

        with torch.no_grad():
            for batch in val_loader:
                if batch is None:
                    continue

                imgs, batch_masks, _ = batch
                imgs        = imgs.to(DEVICE)
                batch_masks = batch_masks.to(DEVICE)

                preds    = model(imgs)
                loss     = loss_fn(preds, batch_masks)
                val_loss += loss.item()
                val_iou  += compute_iou(preds.float(), batch_masks)
                val_batches += 1

        avg_val_loss = val_loss / max(val_batches, 1)
        avg_val_iou  = val_iou  / max(val_batches, 1)
        current_lr   = optimizer.param_groups[0]["lr"]

        # ── Epoch summary ─────────────────────────────────────────
        log.info(
            f"Epoch {epoch+1:02d}/{EPOCHS} | "
            f"Train Loss: {avg_train_loss:.4f}  IoU: {avg_train_iou:.4f} | "
            f"Val Loss: {avg_val_loss:.4f}  IoU: {avg_val_iou:.4f} | "
            f"Best IoU: {best_val_iou:.4f} | "
            f"LR: {current_lr:.2e}"
        )

        # ── Checkpoint on val IoU ─────────────────────────────────
        if avg_val_iou > best_val_iou:
            best_val_loss    = avg_val_loss
            best_val_iou     = avg_val_iou
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
            log.info(f"   -> Best model saved! "
                     f"(Val Loss: {best_val_loss:.4f}, Val IoU: {best_val_iou:.4f})")
        else:
            patience_counter += 1
            log.info(f"   -> No improvement ({patience_counter}/{PATIENCE})")

        if patience_counter >= PATIENCE:
            log.info("Early stopping triggered!")
            break

    # ── Final save ────────────────────────────────────────────────
    torch.save(model.state_dict(), "unet_lung_final.pth")
    log.info("=" * 60)
    log.info("Training Completed!")
    log.info(f"Best model saved as  : {best_model_path}")
    log.info(f"Best Val Loss        : {best_val_loss:.4f}")
    log.info(f"Best Val IoU         : {best_val_iou:.4f}")
    log.info(f"Final model saved as : unet_lung_final.pth")
    log.info(f"Log saved to         : {log_path}")
    log.info("=" * 60)
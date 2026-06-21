# unet_inference.py

import os, csv
import numpy as np
import torch
import segmentation_models_pytorch as smp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
from torchvision import datasets, transforms

# ─────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE   = 224
THRESHOLD  = 0.5
ALPHA      = 0.45   # overlay transparency

BASE_PATH  = r"D:/TB/dataset"
MODEL_PATH = "unet_lung_best.pth"
OUT_DIR    = r"D:/TB/Code3/inference_results_v2"

LUNG_MIN_PCT = 10.0
LUNG_MAX_PCT = 55.0


# ─────────────────────────────────────────────────────────────
#  DATA
# ─────────────────────────────────────────────────────────────

def get_test_dataset():
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    dataset = datasets.ImageFolder(os.path.join(BASE_PATH, "test"), transform=transform)
    print(f"Test samples: {len(dataset)}  |  classes: {dataset.classes}")
    return dataset


class IndexedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        return img, label, idx


def load_masks():
    raw  = torch.load(os.path.join(BASE_PATH, "test_masks", "lung_masks.pt"),
                      map_location="cpu", weights_only=True)
    good = {}
    for idx, mask in raw.items():
        mask = mask.float()
        if mask.max() > 1.0:
            mask = mask / 255.0
        pct = float((mask > 0.5).float().mean().item() * 100)
        if LUNG_MIN_PCT <= pct <= LUNG_MAX_PCT:
            good[idx] = mask
    print(f"Masks: {len(raw)} total -> {len(good)} valid")
    return good


# ─────────────────────────────────────────────────────────────
#  METRICS
# ─────────────────────────────────────────────────────────────

def compute_metrics(pred_logit, gt_mask):
    prob     = torch.sigmoid(pred_logit).cpu().float()
    gt       = gt_mask.cpu().float()
    pred_bin = (prob > THRESHOLD).long()
    gt_bin   = (gt   > 0.5).long()

    tp = (pred_bin * gt_bin).sum().item()
    fp = (pred_bin * (1 - gt_bin)).sum().item()
    fn = ((1 - pred_bin) * gt_bin).sum().item()
    tn = ((1 - pred_bin) * (1 - gt_bin)).sum().item()
    e  = 1e-7

    try:
        auc = roc_auc_score(gt_bin.numpy().flatten(), prob.numpy().flatten()) \
              if gt_bin.sum() > 0 else float("nan")
    except Exception:
        auc = float("nan")

    return dict(
        dice        = (2*tp) / (2*tp + fp + fn + e),
        iou         = tp / (tp + fp + fn + e),
        sensitivity = tp / (tp + fn + e),
        specificity = tn / (tn + fp + e),
        precision   = tp / (tp + fp + e),
        auc         = auc,
        tp=tp, fp=fp, fn=fn, tn=tn,
    )


# ─────────────────────────────────────────────────────────────
#  GREEN OVERLAY HELPER
# ─────────────────────────────────────────────────────────────

def make_green_overlay(img_np, mask_np):
    """
    img_np  : (H, W) float [0, 1]  — grayscale
    mask_np : (H, W) bool          — segmentation mask
    returns : (H, W, 3) float [0, 1] RGB with green overlay on mask region
    """
    rgb = np.stack([img_np, img_np, img_np], axis=-1)   # grey -> RGB
    rgb[mask_np, 0] = rgb[mask_np, 0] * (1 - ALPHA)           # reduce red
    rgb[mask_np, 1] = np.clip(rgb[mask_np, 1] * (1-ALPHA) + ALPHA, 0, 1)  # boost green
    rgb[mask_np, 2] = rgb[mask_np, 2] * (1 - ALPHA)           # reduce blue
    return rgb


# ─────────────────────────────────────────────────────────────
#  OVERLAY  (original | GT green | Pred green)
# ─────────────────────────────────────────────────────────────

def save_overlay(img_t, gt_t, pred_logit_t, save_path, title=""):
    # normalise image back to [0, 1] for display
    img  = img_t.squeeze().cpu().numpy()
    img  = (img - img.min()) / (img.max() - img.min() + 1e-7)

    gt   = (gt_t.squeeze().cpu().numpy() > 0.5)
    pred = (torch.sigmoid(pred_logit_t).squeeze().cpu().numpy() > THRESHOLD)

    gt_overlay   = make_green_overlay(img, gt)
    pred_overlay = make_green_overlay(img, pred)

    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    fig.patch.set_facecolor("#0f0f0f")

    axes[0].imshow(img,          cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Original",     color="white", fontsize=10)

    axes[1].imshow(gt_overlay,   vmin=0, vmax=1)
    axes[1].set_title("Ground Truth", color="white", fontsize=10)

    axes[2].imshow(pred_overlay, vmin=0, vmax=1)
    axes[2].set_title("Prediction",   color="white", fontsize=10)

    for ax in axes:
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=9, color="#aaaaaa", y=0.02)

    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches="tight", facecolor="#0f0f0f")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────
#  CONFUSION MATRIX
# ─────────────────────────────────────────────────────────────

def save_confusion_matrix(records, save_path):
    tp = sum(r["tp"] for r in records)
    fp = sum(r["fp"] for r in records)
    fn = sum(r["fn"] for r in records)
    tn = sum(r["tn"] for r in records)

    cm   = np.array([[int(tn), int(fp)], [int(fn), int(tp)]])
    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_facecolor("#111111")
    ax.set_facecolor("#111111")
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=["Background", "Lung"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Pixel-level Confusion Matrix", color="white")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    plt.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches="tight", facecolor="#111111")
    plt.close()


# ─────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    overlay_dir = os.path.join(OUT_DIR, "overlays")
    Path(overlay_dir).mkdir(parents=True, exist_ok=True)

    print(f"\nDevice: {DEVICE}\n")

    dataset  = get_test_dataset()
    masks    = load_masks()
    good_idx = set(masks.keys())

    loader = torch.utils.data.DataLoader(
        IndexedDataset(dataset), batch_size=1,
        shuffle=False, num_workers=4, pin_memory=torch.cuda.is_available(),
    )

    model = smp.Unet(
        encoder_name="efficientnet-b2", encoder_weights=None,
        in_channels=1, classes=1, activation=None,
    ).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    print("Model loaded.\n")

    all_records = []
    skipped     = 0

    with torch.no_grad():
        for img_t, label_t, idx_t in tqdm(loader, desc="Inference"):
            idx = idx_t.item()
            cls = dataset.classes[label_t.item()]

            if idx not in good_idx:
                skipped += 1
                continue

            img  = img_t.to(DEVICE)
            gt   = masks[idx].unsqueeze(0).to(DEVICE)
            pred = model(img)

            m = compute_metrics(pred.squeeze(0), gt)
            m.update(sample_idx=idx, **{"class": cls})
            all_records.append(m)

            save_overlay(
                img_t.squeeze(0), gt, pred.squeeze(0),
                save_path=os.path.join(overlay_dir, f"{cls}_{idx:05d}.png"),
                title=f"{cls}  |  idx {idx}  |  Dice {m['dice']:.3f}",
            )

    print(f"\nProcessed: {len(all_records)}  |  Skipped: {skipped}")

    # ── CSV ───────────────────────────────────────────────────
    csv_path = os.path.join(OUT_DIR, "test_metrics.csv")
    fields   = ["sample_idx","class","dice","iou","sensitivity","specificity","precision","auc"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_records)
    print(f"CSV saved        -> {csv_path}")

    # ── Confusion matrix ──────────────────────────────────────
    cm_path = os.path.join(OUT_DIR, "confusion_matrix.png")
    save_confusion_matrix(all_records, cm_path)
    print(f"Confusion matrix -> {cm_path}")
    print(f"Overlays         -> {overlay_dir}/")

    # ── Quick summary ─────────────────────────────────────────
    print("\n" + "-"*45)
    for k in ["dice","iou","sensitivity","specificity","precision","auc"]:
        vals = [r[k] for r in all_records if not np.isnan(r[k])]
        print(f"  {k:14s}: {np.mean(vals):.4f}  +/- {np.std(vals):.4f}")
    print("-"*45)
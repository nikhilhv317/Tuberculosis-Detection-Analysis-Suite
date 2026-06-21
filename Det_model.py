import torch
import torchvision
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torch.utils.data import DataLoader, random_split
import torchvision.transforms.v2 as T
from pycocotools.coco import COCO
from pathlib import Path
from tqdm import tqdm
import torch.optim.lr_scheduler as lr_scheduler

# ====================== CONFIG ======================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 8
NUM_EPOCHS = 250
PATIENCE = 15
LR = 0.001

IMG_DIR = "E:/TB/det_images"
ANNOTATION_FILE = "annotations_coco_fixed.json"

print(f"Device: {DEVICE}\n")

# ====================== TRANSFORMS ======================
train_transform = T.Compose([
    T.RandomHorizontalFlip(p=0.5),
    T.RandomVerticalFlip(p=0.3),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    T.RandomAdjustSharpness(sharpness_factor=2, p=0.3),
    T.ToDtype(torch.float32, scale=True),
])

val_transform = T.Compose([
    T.ToDtype(torch.float32, scale=True),
])


class TBDataset(torch.utils.data.Dataset):
    def __init__(self, img_dir, annotation_file, transforms=None):
        self.img_dir = Path(img_dir)
        self.coco = COCO(annotation_file)
        self.ids = [img_id for img_id in self.coco.imgs.keys()
                   if len(self.coco.getAnnIds(imgIds=img_id)) > 0]
        self.transforms = transforms

    def __getitem__(self, idx):
        img_id = self.ids[idx]
        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)
        img_info = self.coco.loadImgs(img_id)[0]

        img_path = self.img_dir / img_info['file_name']
        image = torchvision.io.read_image(str(img_path))  # uint8

        boxes = []
        labels = []
        for ann in anns:
            x, y, w, h = ann['bbox']
            if w > 5 and h > 5:
                boxes.append([x, y, x + w, y + h])
                labels.append(1)

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)

        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        iscrowd = torch.zeros((len(labels),), dtype=torch.int64)

        target = {
            'boxes': boxes,
            'labels': labels,
            'image_id': torch.tensor([img_id]),
            'area': area,
            'iscrowd': iscrowd,
        }

        if self.transforms:
            image, target = self.transforms(image, target)

        return image, target

    def __len__(self):
        return len(self.ids)


def collate_fn(batch):
    return tuple(zip(*batch))


def get_model(num_classes=2):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
        trainable_backbone_layers=3
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


# ====================== MAIN ======================
if __name__ == '__main__':
    full_dataset = TBDataset(IMG_DIR, ANNOTATION_FILE, transforms=None)

    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size

    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size],
                                              generator=torch.Generator().manual_seed(42))

    # Assign transforms
    train_dataset.dataset.transforms = train_transform
    val_dataset.dataset.transforms = val_transform

    print(f"Total Images: {len(full_dataset)} | Train: {len(train_dataset)} | Val: {len(val_dataset)}\n")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=6, pin_memory=True, collate_fn=collate_fn)

    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=4, pin_memory=True, collate_fn=collate_fn)

    model = get_model(num_classes=2)
    model.to(DEVICE)

    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=0.0005)
    scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=6, min_lr=1e-6)

    best_val_loss = float('inf')
    patience_counter = 0
    best_model_path = "best_fasterrcnn_tb_resnet50.pth"

    print("🚀 Starting Training...\n")

    for epoch in range(NUM_EPOCHS):
        # ====================== TRAINING ======================
        model.train()
        train_loss = 0.0
        for images, targets in tqdm(train_loader, desc=f"Epoch {epoch+1:3d}/{NUM_EPOCHS} [Train]"):
            images = [img.to(DEVICE) for img in images]
            targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]

            optimizer.zero_grad()
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            losses.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += losses.item()

        avg_train_loss = train_loss / len(train_loader)

        # ====================== VALIDATION ======================
        model.train()   # Important: Use train() mode to get losses even during validation
        val_loss = 0.0
        with torch.no_grad():
            for images, targets in tqdm(val_loader, desc=f"Epoch {epoch+1:3d}/{NUM_EPOCHS} [Val]", leave=False):
                images = [img.to(DEVICE) for img in images]
                targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]

                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values())
                val_loss += losses.item()

        avg_val_loss = val_loss / len(val_loader)
        scheduler.step(avg_val_loss)

        print(f"Epoch {epoch+1:3d} | Train: {avg_train_loss:.4f} | Val: {avg_val_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"   → Best model saved!")
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            print(f"\n Early Stopping at Epoch {epoch+1}")
            break

    torch.save(model.state_dict(), "fasterrcnn_tb_final.pth")
    print("\n✅ Training Completed!")
    print(f"Best Validation Loss: {best_val_loss:.4f}")
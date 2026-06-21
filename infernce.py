# inference_folder.py
import torch
import torchvision.models as models
import torch.nn as nn
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt

# ========================= CONFIG =========================
MODEL_PATH = "densenet121_best.pth"
MASKS_DIR = r"E:/TB/dataset/test_masks/"
INPUT_FOLDER = r"E:/TB/dataset/test/ALL"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 224

class_names = ["Healthy", "Sick", "TB"]
class_map = {"healthy": 0, "sick": 1, "tb": 2}

# Output folder
OUTPUT_VIS_DIR = Path("output_visualized")
OUTPUT_VIS_DIR.mkdir(exist_ok=True)

print(f" Visualized images will be saved in: ./{OUTPUT_VIS_DIR.name}/")

# ========================= LOAD MODEL & MASKS =========================
print(" Loading model...")
model = models.densenet121(pretrained=False)
model.features.conv0 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
model.classifier = nn.Linear(model.classifier.in_features, 3)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
model = model.to(DEVICE)
model.eval()

print(" Loading masks...")
masks_dict = torch.load(Path(MASKS_DIR) / "lung_masks_improved.pt", weights_only=True)
masks_list = [masks_dict[i] for i in range(len(masks_dict))]
print(f" Loaded model + {len(masks_list)} masks")

# ========================= INFERENCE =========================
predictions = []
true_labels = []
image_paths = []
confidences = []

print("\n🚀 Running inference...")

idx = 0
for class_name in class_names:
    class_folder = Path(INPUT_FOLDER) / class_name.lower()
    if not class_folder.exists():
        print(f"Folder not found: {class_folder}")
        continue

    image_files = list(class_folder.glob("*.jpg")) + list(class_folder.glob("*.png")) + list(class_folder.glob("*.jpeg"))
    
    for img_path in tqdm(image_files, desc=class_name):
        try:
            # Original image for visualization
            orig_img = cv2.imread(str(img_path))
            if orig_img is None:
                continue

            # Preprocess for model
            gray = cv2.cvtColor(orig_img, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            gray = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
            img_norm = (gray.astype(np.float32) / 255.0 * 2.0) - 1.0

            img_tensor = torch.from_numpy(img_norm).unsqueeze(0).unsqueeze(0).float().to(DEVICE)

            # Apply mask
            if idx < len(masks_list):
                mask = masks_list[idx].unsqueeze(0).unsqueeze(0).to(DEVICE)
                img_tensor = img_tensor * mask

            # Predict
            with torch.no_grad():
                output = model(img_tensor)
                probs = torch.nn.functional.softmax(output[0], dim=0)
                pred_idx = torch.argmax(probs).item()
                confidence = probs[pred_idx].item() * 100

            true_idx = class_map[class_name.lower()]

            # Store metrics
            predictions.append(pred_idx)
            true_labels.append(true_idx)
            image_paths.append(str(img_path))
            confidences.append(round(confidence, 2))

            # ====================== CREATE VISUALIZED IMAGE ======================
            display_img = cv2.resize(orig_img, (512, 512))

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.85
            thickness = 2

            # True Label (Green)
            cv2.putText(display_img, f"True : {class_names[true_idx]}", 
                        (10, 35), font, font_scale, (0, 255, 0), thickness)

            # Predicted Label (Green if correct, Red if wrong)
            color = (0, 255, 0) if pred_idx == true_idx else (0, 0, 255)
            cv2.putText(display_img, f"Pred : {class_names[pred_idx]}  ({confidence:.1f}%)", 
                        (10, 70), font, font_scale, color, thickness)

            # Unique filename - IMPORTANT FIX
            original_name = img_path.stem
            save_name = f"{original_name}_true_{class_names[true_idx]}_pred_{class_names[pred_idx]}_{confidence:.1f}.jpg"
            
            save_path = OUTPUT_VIS_DIR / save_name
            cv2.imwrite(str(save_path), display_img)

            idx += 1

        except Exception as e:
            print(f"Error processing {img_path.name}: {e}")

print(f"\n Total images processed: {len(predictions)}")
print(f" All visualized images saved in folder: '{OUTPUT_VIS_DIR}'")

# ========================= METRICS & REPORTS =========================
if len(predictions) > 0:
    accuracy = accuracy_score(true_labels, predictions)
    print(f"\n Accuracy: {accuracy*100:.2f}%")

    print("\n Classification Report:")
    print(classification_report(true_labels, predictions, target_names=class_names, digits=4))

    # Confusion Matrix
    cm = confusion_matrix(true_labels, predictions)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.savefig("confusion_matrix.png", dpi=300, bbox_inches='tight')
    plt.close()

    # Results CSV
    df = pd.DataFrame({
        'image_path': image_paths,
        'true_label': [class_names[i] for i in true_labels],
        'predicted_label': [class_names[i] for i in predictions],
        'confidence': confidences
    })
    df.to_csv("inference_results.csv", index=False)

    print(" Results saved → inference_results.csv")
    print(" Confusion matrix saved → confusion_matrix.png")

print("\n🎉 Done! Open the 'output_visualized' folder to see all 48 images.")
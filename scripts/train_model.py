# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch",
#     "torchvision",
#     "numpy",
#     "safetensors",
#     "pillow",
#     "tqdm",
#     "matplotlib",
#     "packaging",
#     "opencv-python",
#     "onnx",
#     "onnxscript",
#     "onnxruntime"
# ]
# ///

import os
import io
import time
import json
import logging
import random
from pathlib import Path
from PIL import Image
from collections import defaultdict
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from safetensors.torch import save_file

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Config
DATA_DIR = Path("dataset/labeled")
MODEL_DIR = Path("models")
IMG_W, IMG_H = 160, 64
EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 15
AUGMENT_PROB = 0.8
TRAIN_SPLIT = 0.85

def preprocess_image(img_pil):
    """Base preprocessing using OpenCV and PIL."""
    img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    
    # Thresholding as in reference
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
    )
    
    # Median Blur
    denoised = cv2.medianBlur(binary, 3)
    
    return Image.fromarray(denoised)

def augment_image(img_arr: np.ndarray) -> np.ndarray:
    """Robust Data Augmentation with CV2."""
    if random.random() > AUGMENT_PROB:
        return img_arr

    # Expand dims safely
    if img_arr.ndim == 2:
        img_arr = np.expand_dims(img_arr, -1)
    
    h, w = img_arr.shape[:2]
    
    # 1. Random Rotation (-5 to 5)
    angle = random.uniform(-5, 5)
    M_rot = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    img_arr = cv2.warpAffine(img_arr, M_rot, (w, h), borderValue=0)
    
    # 2. Random Shear (-0.15 to 0.15)
    shear = random.uniform(-0.15, 0.15)
    M_shear = np.float32([[1, shear, 0], [0, 1, 0]])
    img_arr = cv2.warpAffine(img_arr, M_shear, (w, h), borderValue=0)
    
    # 3. Random Scale (0.9 to 1.1)
    scale = random.uniform(0.9, 1.1)
    M_scale = cv2.getRotationMatrix2D((w / 2, h / 2), 0, scale)
    img_arr = cv2.warpAffine(img_arr, M_scale, (w, h), borderValue=0)
    
    # Morphology (erode / dilate)
    if random.random() < 0.3:
        kernel = np.ones((2, 2), np.uint8)
        if random.random() < 0.5:
            img_arr = cv2.dilate(img_arr, kernel, iterations=1)
        else:
            img_arr = cv2.erode(img_arr, kernel, iterations=1)
            
    # Add Noise
    if random.random() < 0.3:
        noise = np.random.normal(0, 0.05, img_arr.shape)
        img_arr = np.clip(img_arr + noise, 0, 1)

    return img_arr

class CaptchaDataset(Dataset):
    def __init__(self, data_list, all_chars, transform=False):
        self.data_list = data_list
        self.char_map = {c: i+1 for i, c in enumerate(all_chars)}
        self.transform = transform

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        path, label = self.data_list[idx]
        
        try:
            img = Image.open(path).convert("RGB")
            # Apply common processing
            img = preprocess_image(img).convert("L").resize((IMG_W, IMG_H))
            img_arr = np.array(img, dtype=np.float32) / 255.0
            
            if self.transform:
                img_arr = augment_image(img_arr)
            
            img_tensor = torch.tensor(img_arr, dtype=torch.float32).unsqueeze(0)
            target = torch.tensor([self.char_map[c] for c in label], dtype=torch.long)
            length = torch.tensor(len(label), dtype=torch.long)
            
            return img_tensor, target, length
        except Exception as e:
            logger.error(f"Error loading {path}: {e}")
            # Fallback
            return torch.zeros((1, IMG_H, IMG_W)), torch.tensor([1,1,1,1], dtype=torch.long), torch.tensor(4, dtype=torch.long)

def collate_fn(batch):
    images, targets, target_lengths = zip(*batch)
    images = torch.stack(images, 0)
    targets = torch.cat(targets, 0)
    target_lengths = torch.stack(target_lengths, 0)
    return images, targets, target_lengths

class CRNN(nn.Module):
    def __init__(self, num_classes, img_h=64):
        super().__init__()
        
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2), # 32x80
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2), # 16x40
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, (2, 2)), # 8x20
            
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)), # 4x20
            
            nn.Conv2d(512, 512, kernel_size=2, padding=0), # 3x19
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25)
        )
        
        self.num_classes = num_classes
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(29184, 4 * num_classes)

    def forward(self, x):
        conv = self.cnn(x)           # (b, 512, 3, 19)
        flat = conv.view(conv.size(0), -1)  # (b, 29184)
        flat = self.dropout(flat)
        out = self.fc(flat)          # (b, 4 * num_classes)
        out = out.view(-1, 4, self.num_classes) # (b, 4, num_classes)
        return out

def fixed_length_decode(preds, idx_to_char):
    preds = torch.argmax(preds, dim=-1)
    
    decoded = []
    for pred_seq in preds:
        pred_txt = "".join([idx_to_char.get(idx.item(), "") for idx in pred_seq])
        decoded.append(pred_txt)
    return decoded

def main():
    if not DATA_DIR.exists():
        logger.error(f"Directory {DATA_DIR} not found.")
        return

    images = list(DATA_DIR.glob("*.png")) + list(DATA_DIR.glob("*.jpg"))
    if not images:
        logger.error(f"No images found in {DATA_DIR}")
        return

    data = []
    labels_set = set()
    for img_path in images:
        parts = img_path.name.split("_")
        if len(parts) >= 1:
            label = parts[0].upper()
            data.append((img_path, label))
            labels_set.update(list(label))
            
    all_chars = sorted(list(labels_set))
    num_classes = len(all_chars) + 1  # +1 for CTC blank (index 0)
    logger.info(f"Loaded {len(data)} items. Classes: {num_classes} ({all_chars})")

    random.shuffle(data)
    split_idx = int(len(data) * TRAIN_SPLIT)
    train_data = data[:split_idx]
    val_data = data[split_idx:]

    train_dataset = CaptchaDataset(train_data, all_chars, transform=True)
    val_dataset = CaptchaDataset(val_data, all_chars, transform=False)
    
    # Num workers 0 to avoid multiprocessing fork deadlocks with OpenCV on macOS
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=0)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    model = CRNN(num_classes=num_classes, img_h=IMG_H).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    best_val_acc = 0.0
    patience_counter = 0
    idx_to_char = {i+1: c for i, c in enumerate(all_chars)}

    print("Starting training...")
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        
        for images_bt, targets_bt, lengths_bt in train_loader:
            images_bt = images_bt.to(device)
            targets_bt = targets_bt.to(device)
            
            optimizer.zero_grad()
            preds = model(images_bt)  # (b, 4, num_classes)
            
            # CrossEntropy expects preds: (b*4, num_classes) and targets: (b*4)
            loss = criterion(preds.reshape(-1, num_classes), targets_bt)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_correct = 0
        total_val = 0
        
        with torch.no_grad():
            for images_bt, targets_bt, lengths_bt in val_loader:
                images_bt = images_bt.to(device)
                preds = model(images_bt)
                
                decoded_preds = fixed_length_decode(preds, idx_to_char)
                
                # reconstruct targets
                targets_cpu = targets_bt.cpu().numpy()
                lengths_cpu = lengths_bt.cpu().numpy()
                idx = 0
                for i in range(len(lengths_cpu)):
                    l = lengths_cpu[i]
                    target_str = "".join([idx_to_char.get(t, "") for t in targets_cpu[idx:idx+l]])
                    
                    if decoded_preds[i] == target_str:
                        val_correct += 1
                    total_val += 1
                    idx += l

        val_acc = val_correct / max(total_val, 1)
        avg_train_loss = train_loss / len(train_loader)
        
        print(f"Epoch {epoch+1:03d}/{EPOCHS:03d} | Loss: {avg_train_loss:.4f} | Val Acc: {val_acc:.2%}")
        
        scheduler.step(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            
            # Save Safetensors
            save_file(model.state_dict(), MODEL_DIR / "captcha_model.safetensors")
            
            # Save Metadata
            with open(MODEL_DIR / "meta.json", "w") as f:
                json.dump({
                    "charset": all_chars,
                    "img_h": IMG_H,
                    "img_w": IMG_W,
                    "num_classes": num_classes,
                    "best_val_acc": best_val_acc
                }, f)
        else:
            patience_counter += 1

        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print(f"Early stopping triggered! (Best Val Acc: {best_val_acc:.2%})")
            break

    print("Exporting to ONNX...")
    model.eval()
    model.to("cpu")
    dummy_input = torch.randn(1, 1, IMG_H, IMG_W)
    torch.onnx.export(
        model,
        dummy_input,
        MODEL_DIR / "captcha_model.onnx",
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {1: "batch_size"}}
    )
    print("Done!")

if __name__ == "__main__":
    main()

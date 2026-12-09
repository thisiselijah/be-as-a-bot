"""Captcha images -> training tensors: augmentation and Dataset.

Preprocessing itself lives in captcha_preprocess.py (shared with inference);
the list of images, labels and splits in captcha_manifest.py.
"""
import logging
import random

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from captcha_preprocess import IMG_H, IMG_W, to_model_input

logger = logging.getLogger(__name__)

AUGMENT_PROB = 0.8


def augment_image(img_arr: np.ndarray, mode: str = "binary") -> np.ndarray:
    """Robust Data Augmentation with CV2.

    Geometric transforms expose image borders. In binary mode the background is
    black, so fill with 0; in gray mode the background is light, so repeat the
    edge pixels instead of introducing black bars.
    """
    border = {"borderValue": 0} if mode == "binary" else {"borderMode": cv2.BORDER_REPLICATE}
    if random.random() > AUGMENT_PROB:
        return img_arr

    # Expand dims safely
    if img_arr.ndim == 2:
        img_arr = np.expand_dims(img_arr, -1)

    h, w = img_arr.shape[:2]

    # 1. Random Rotation (-5 to 5)
    angle = random.uniform(-5, 5)
    M_rot = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    img_arr = cv2.warpAffine(img_arr, M_rot, (w, h), **border)

    # 2. Random Shear (-0.15 to 0.15)
    shear = random.uniform(-0.15, 0.15)
    M_shear = np.float32([[1, shear, 0], [0, 1, 0]])
    img_arr = cv2.warpAffine(img_arr, M_shear, (w, h), **border)

    # 3. Random Scale (0.9 to 1.1)
    scale = random.uniform(0.9, 1.1)
    M_scale = cv2.getRotationMatrix2D((w / 2, h / 2), 0, scale)
    img_arr = cv2.warpAffine(img_arr, M_scale, (w, h), **border)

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
    def __init__(self, data_list, all_chars, transform=False, mode="binary"):
        self.data_list = data_list
        self.mode = mode
        self.char_map = {c: i+1 for i, c in enumerate(all_chars)}
        self.transform = transform

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        sample = self.data_list[idx]
        path, label = sample.path, sample.label

        try:
            img_arr = to_model_input(Image.open(path), self.mode)

            if self.transform:
                img_arr = augment_image(img_arr, self.mode)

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

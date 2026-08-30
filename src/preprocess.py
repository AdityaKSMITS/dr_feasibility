"""Graham-style preprocessing pipeline for fundus images (see 38.md section 6).

Order: crop black borders -> square center crop -> resize -> Graham
illumination correction -> ImageNet normalization.

No statistics are fitted on val/test sets.
"""
from __future__ import annotations

import pathlib

import albumentations as A
import cv2
import numpy as np
import torch
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _load_bgr(path: str | pathlib.Path) -> np.ndarray:
    return cv2.imread(str(path), cv2.IMREAD_COLOR)


def _crop_to_retina(img: np.ndarray) -> np.ndarray:
    """Tight bounding box around the circular retina (non-black pixels)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(gray > 12)
    if len(xs) == 0:
        return img
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return img[y0:y1 + 1, x0:x1 + 1]


def _square_center_crop(img: np.ndarray) -> np.ndarray:
    """Center-crop to a square using the shorter side (keeps retina circular)."""
    h, w = img.shape[:2]
    s = min(h, w)
    y = (h - s) // 2
    x = (w - s) // 2
    return img[y:y + s, x:x + s]


def _graham(img: np.ndarray) -> np.ndarray:
    """Graham et al. illumination correction (38.md section 6, step 3)."""
    corrected = cv2.addWeighted(
        img, 4, cv2.GaussianBlur(img, (0, 0), sigmaX=10), -4, 128
    )
    out = np.clip(corrected, 0, 255).astype(np.uint8)
    return out


class FundusPreprocessor:
    def __init__(self, input_size: int = 512, training: bool = False):
        self.input_size = input_size
        self.training = training
        self._aug = None
        if training:
            self._aug = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.RandomBrightnessContrast(p=0.3, brightness_limit=0.15, contrast_limit=0.15),
                A.GaussianBlur(p=0.1, blur_limit=3),
                A.ImageCompression(p=0.1, quality_lower=60, quality_upper=100),
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                A.ToTensorV2(),
            ])
        else:
            self._aug = A.Compose([
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                A.ToTensorV2(),
            ])

    def __call__(self, path: str | pathlib.Path) -> torch.Tensor:
        img = _load_bgr(path)
        if img is None:
            raise FileNotFoundError(f"unreadable image: {path}")
        img = _crop_to_retina(img)
        img = _square_center_crop(img)
        img = cv2.resize(img, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
        img = _graham(img)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self._aug(image=img)["image"].float()

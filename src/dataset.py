"""APTOS 5-class dataset loading shared by train/evaluate (38.md sections 6-14)."""
from __future__ import annotations

import pathlib
from typing import Sequence

import pandas as pd
import torch
from torch.utils.data import Dataset

from preprocess import FundusPreprocessor

PREPROCESSOR_CACHE: dict[tuple[int, bool], FundusPreprocessor] = {}


def get_preprocessor(input_size: int, training: bool) -> FundusPreprocessor:
    key = (input_size, training)
    if key not in PREPROCESSOR_CACHE:
        PREPROCESSOR_CACHE[key] = FundusPreprocessor(input_size=input_size, training=training)
    return PREPROCESSOR_CACHE[key]


class AptosDataset(Dataset):
    """Serves (image_id, label, tensor) from a splits CSV + image directory."""

    def __init__(self, split_csv: str | pathlib.Path, image_dir: str | pathlib.Path,
                 input_size: int, training: bool = False):
        self.csv_path = pathlib.Path(split_csv)
        self.df = pd.read_csv(self.csv_path)
        self.image_dir = pathlib.Path(image_dir)
        self.input_size = input_size
        self.training = training
        self.ids = self.df["image_id"].tolist()
        self.labels = self.df["label"].tolist()
        self.prep = get_preprocessor(input_size, training)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        image_id = self.ids[idx]
        path = self._resolve(image_id)
        img = self.prep(path)
        return img, int(self.labels[idx]), image_id

    def _resolve(self, image_id: str) -> pathlib.Path:
        p = self.image_dir / image_id
        if p.exists():
            return p
        for ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
            q = self.image_dir / (image_id + ext)
            if q.exists():
                return q
        raise FileNotFoundError(f"{image_id} not found under {self.image_dir}")


def class_weights(labels: Sequence[int] | pd.Series, num_classes: int = 5) -> torch.Tensor:
    """Inverse-frequency class weights (38.md section 8)."""
    counts = torch.tensor(
        [sum(1 for y in labels if int(y) == c) for c in range(num_classes)],
        dtype=torch.float32,
    )
    counts = counts.clamp(min=1)
    return (counts.sum() / (num_classes * counts))

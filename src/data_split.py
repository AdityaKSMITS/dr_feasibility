"""One-time stratified 70/15/15 split of APTOS into static CSVs (38.md section 7).

Usage:
    python src/data_split.py --data_dir data/aptos --output_dir splits [--force]

Output: splits/train.csv, splits/val.csv, splits/test.csv  (image_id,label)
Refuses to overwrite existing splits unless --force is given.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import pandas as pd
from sklearn.model_selection import train_test_split


def find_csv(data_dir: pathlib.Path) -> pathlib.Path:
    candidates = [data_dir / "train.csv", data_dir / "data.csv", data_dir / "APTOS2019-training.csv"]
    for c in candidates:
        if c.exists():
            return c
    csvs = [p for p in data_dir.glob("*.csv")]
    if csvs:
        return csvs[0]
    raise FileNotFoundError(f"no CSV found in {data_dir}")


def find_image_dir(data_dir: pathlib.Path) -> pathlib.Path:
    for name in ("train_images", "images", "train"):
        d = data_dir / name
        if d.is_dir() and any(d.iterdir()):
            return d
    for d in sorted(data_dir.iterdir()):
        if d.is_dir() and any(f.suffix.lower() in (".jpg", ".jpeg", ".png") for f in d.iterdir()):
            return d
    raise FileNotFoundError(f"no image directory found under {data_dir}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/aptos")
    ap.add_argument("--output_dir", default="splits")
    ap.add_argument("--test_size", type=float, default=0.15)
    ap.add_argument("--val_size_of_rest", type=float, default=0.15 / 0.85)
    ap.add_argument("--random_state", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    data_dir = pathlib.Path(args.data_dir)
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    existing = [p for p in ("train.csv", "val.csv", "test.csv") if (out_dir / p).exists()]
    if existing and not args.force:
        print(f"refusing to overwrite existing splits: {existing} (use --force to regenerate)")
        return 1

    csv_path = find_csv(data_dir)
    img_dir = find_image_dir(data_dir)
    print(f"csv:      {csv_path}")
    print(f"images:   {img_dir}")

    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    img_col = next((c for c in df.columns if "image" in c or "name" in c), None)
    label_col = next((c for c in df.columns if "level" in c or "label" in c or "class" in c or "diagnosis" in c), None)
    if img_col is None or label_col is None:
        raise SystemExit(f"could not identify image/label columns; found: {list(df.columns)}")

    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    available = {f.name for f in img_dir.iterdir() if f.suffix.lower() in exts}
    stems = {p.with_suffix("").name: p.name for p in img_dir.iterdir() if p.suffix.lower() in exts}

    def resolve(name: str) -> str:
        name = str(name)
        if name in available:
            return name
        if name in stems:
            return stems[name]
        for ext in exts:
            if name + ext in available:
                return name + ext
        return name  # keep and let it fail loudly later

    df["image_id"] = df[img_col].map(resolve)
    df["label"] = pd.to_numeric(df[label_col], errors="coerce")
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    df = df[df["image_id"].isin(available | set(stems.values()))]
    print(f"joined rows: {len(df)}")
    print("class counts (full):"); print(df["label"].value_counts().sort_index())

    tr, tmp = train_test_split(df, test_size=args.test_size, stratify=df["label"], random_state=args.random_state)
    va, te = train_test_split(tmp, test_size=0.5, stratify=tmp["label"], random_state=args.random_state)

    for name, frame in (("train", tr), ("val", va), ("test", te)):
        out = out_dir / f"{name}.csv"
        frame[["image_id", "label"]].to_csv(out, index=False)
        dist = frame["label"].value_counts().sort_index().to_dict()
        print(f"wrote {out}: n={len(frame)} classes={dist}")

    print("done. Splits are now LOCKED by convention — do not regenerate without --force.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Evaluate a trained 5-class model (38.md sections 11-14, 16, 20).

Modes:
    APTOS split:   python src/evaluate.py --model resnet50 --checkpoint checkpoints/model_a_resnet50/best.pth
                   --dataset aptos --split val
    EXTERNAL:      python src/evaluate.py --model resnet50 --checkpoint checkpoints/model_a_resnet50/best.pth
                   --dataset messidor2 --output_dir results/external
    CALIBRATION:   add --calibrate

Reads a locked threshold from <output>/threshold.json if present; else requires --threshold for binary metrics.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

torch.manual_seed(42)


def _binary_metrics(y_true: np.ndarray, p_ref: np.ndarray, threshold: float) -> dict:
    y_pred = (p_ref >= threshold).astype(int)
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1)
    npv = tn / max(tn + fn, 1)
    f1 = (2 * tp) / max(2 * tp + fp + fn, 1)
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    return {"sensitivity": round(sens, 4), "specificity": round(spec, 4),
            "ppv": round(ppv, 4), "npv": round(npv, 4),
            "f1": round(f1, 4), "accuracy": round(acc, 4),
            "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp}}


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    edges = np.linspace(0, 1, n_bins + 1)
    conf = probs.mean(axis=1)  # max-prob confidence for 5-class
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(float)
    e = 0.0
    for i in range(n_bins):
        m = (conf >= edges[i]) & (conf < edges[i + 1] + (1e-12 if i == n_bins - 1 else 0))
        if m.sum() == 0:
            continue
        e += m.sum() / len(probs) * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset", choices=["aptos", "messidor2"], default="aptos")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--split_dir", default="splits")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--calibrate", action="store_true")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    input_size = ckpt.get("input_size", 512)

    import timm
    from dataset import get_preprocessor

    model = timm.create_model(ckpt.get("model", args.model), pretrained=False, num_classes=5)
    model.load_state_dict(ckpt["state_dict"])
    model = model.cuda().bfloat16().eval()

    out_dir = pathlib.Path(args.output_dir or f"results/{ckpt.get('model', args.model)}")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == "aptos":
        image_dir = pathlib.Path(args.data_dir or "data/aptos") / "train_images"
        split_csv = pathlib.Path(args.split_dir) / f"{args.split}.csv"
        df = pd.read_csv(split_csv)
        images, labels = df["image_id"].tolist(), df["label"].tolist()
        tag = f"aptos_{args.split}"
    else:
        m_dir = pathlib.Path(args.data_dir or "data/messidor2")
        csv = m_dir / "messidor_data.csv"
        if not csv.exists():
            csvs = [p for p in m_dir.glob("*.csv")]
            if not csvs:
                raise SystemExit(f"no CSV found in {m_dir}")
            csv = csvs[0]
        raw = pd.read_csv(csv)
        raw.columns = [c.strip().lower() for c in raw.columns]
        img_col = next(c for c in raw.columns if "image" in c or "name" in c)
        lab_col = next((c for c in raw.columns if "lesion" in c or "status" in c), None)
        if lab_col is None:
            raise SystemExit(f"cannot find label column in {csv}; cols={list(raw.columns)}")
        sub = raw[[img_col, lab_col]].dropna()
        labels_full = pd.to_numeric(sub[lab_col], errors="coerce")
        # messidor: 0/1 non-referable, 2 referable, -1 ungradable
        good = labels_full.isin([0, 1, 2])
        images = sub.loc[good, img_col].astype(str).tolist()
        labels = (labels_full[good] >= 2).astype(int).tolist()
        image_dir = m_dir / "images"

    prep = get_preprocessor(input_size, training=False)

    probs_list, ids, y_true = [], [], []
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for i in range(0, len(images), 64):
            chunk_imgs = images[i:i + 64]
            chunk_lab = labels[i:i + 64]
            tensors = []
            for im in chunk_imgs:
                p = image_dir / im
                if not p.exists():
                    for ext in (".jpg", ".jpeg", ".png"):
                        q = image_dir / (im + ext)
                        if q.exists():
                            p = q
                            break
                tensors.append(prep(p))
            batch = torch.stack(tensors).cuda()
            logits = model(batch)
            probs_list.append(torch.softmax(logits.float(), dim=1).cpu())
            y_true.extend(chunk_lab)
            ids.extend(chunk_imgs)

    probs = torch.cat(probs_list, dim=0).numpy()  # N x 5
    y_true = np.array(y_true)
    print(f"evaluated {len(y_true)} images | mean class dist: {y_true.mean():.3f} (referable=1)")

    if args.dataset == "messidor2":
        # binary-only ground truth
        p_ref = probs[:, 2:].sum(axis=1)
        thr = args.threshold
        if thr is None:
            tj = out_dir / "threshold.json"
            if tj.exists():
                thr = json.loads(tj.read_text())["threshold"]
            else:
                thr = 0.5
                print("WARNING: no threshold given; using 0.5 for external metrics")
        m = _binary_metrics((y_true >= 1).astype(int), p_ref, thr)
        from sklearn.metrics import roc_auc_score
        if len(set(y_true)) > 1:
            m["auroc"] = round(float(roc_auc_score(y_true, p_ref)), 4)
        m["n"] = len(y_true)
        result = {"dataset": "messidor2_external", "threshold": thr, **m}
        out_file = out_dir / "messidor2_metrics.json"
    else:
        pred5 = probs.argmax(axis=1)
        from sklearn.metrics import confusion_matrix, f1_score, cohen_kappa_score
        cm = confusion_matrix(y_true, pred5, labels=list(range(5)))
        f1 = f1_score(y_true, pred5, average="macro", zero_division=0)
        qwk = cohen_kappa_score(y_true, pred5, weights="quadratic")
        p_ref = probs[:, 2:].sum(axis=1)
        y_bin = (y_true >= 2).astype(int)

        block = {
            "n": len(y_true),
            "confusion_5x5": cm.tolist(),
            "macro_f1_5class": round(float(f1), 4),
            "qwk_5class": round(float(qwk), 4),
            "referable": _binary_metrics(y_bin, p_ref, 0.5),
        }
        thr = args.threshold
        if thr is None:
            tj = out_dir / "threshold.json"
            if tj.exists():
                thr = json.loads(tj.read_text())["threshold"]
        if thr is not None:
            block["referable_locked_thr"] = thr
            block["referable@locked"] = _binary_metrics(y_bin, p_ref, thr)
            from sklearn.metrics import roc_auc_score
            block["auroc_referable"] = round(float(roc_auc_score(y_bin, p_ref)), 4)

        result = {"dataset": f"aptos_{args.split}", **block}
        out_file = out_dir / f"{args.split}_metrics.json"
        # save per-image probabilities (required for threshold tuning)
        pd.DataFrame({
            "image_id": ids, "y_true": y_true,
            "p0": probs[:, 0], "p1": probs[:, 1], "p2": probs[:, 2],
            "p3": probs[:, 3], "p4": probs[:, 4],
            "p_ref": p_ref,
        }).to_csv(out_dir / f"{args.split}_predictions.csv", index=False)

    if args.calibrate and args.dataset == "aptos":
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        bins = np.linspace(0, 1, 16)
        accs, confs = [], []
        for i in range(15):
            msk = (probs.max(axis=1) >= bins[i]) & (probs.max(axis=1) < bins[i + 1])
            if msk.sum() > 0:
                accs.append((probs.argmax(axis=1) == y_true)[msk].mean())
                confs.append(probs.max(axis=1)[msk].mean())
        plt.figure(figsize=(5, 5))
        plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
        plt.plot(confs, accs, "o-", color="tab:blue")
        plt.xlabel("Confidence"); plt.ylabel("Accuracy"); plt.title("Reliability diagram (5-class, val)")
        plt.tight_layout(); plt.savefig(out_dir / "calibration.png", dpi=120); plt.close()
        result["ece"] = round(ece(probs, y_true), 4)
        result["n_bins_with_data"] = len(confs)

    out_file.write_text(json.dumps(result, indent=2))
    print(f"wrote {out_file}")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

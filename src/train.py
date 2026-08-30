"""Train a 5-class DR classifier on APTOS (38.md sections 9-10).

Usage:
    python src/train.py --config configs/baseline.yaml \
        --data_dir data/aptos --split_dir splits \
        --output_dir checkpoints/model_a_resnet50
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import f1_score
from sklearn.metrics import cohen_kappa_score
from torch.nn.parallel import DataParallel
from torch.utils.data import DataLoader

from dataset import AptosDataset, class_weights

torch.manual_seed(42)


def load_cfg(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def import_model(cfg: dict, device: torch.device):
    import timm
    model = timm.create_model(cfg["model"], pretrained=True, num_classes=5)
    return model.to(device)


def group_params(model: nn.Module, cfg: dict) -> list[dict]:
    if hasattr(model, "classification_head") or hasattr(model, "head"):
        backbone = []
        head = []
        for name, p in model.named_parameters():
            # timm convention: 'head' for resnet*, 'classification_head' otherwise; efficientnet uses 'classifier'
            if any(k in name for k in ("head", "classifier", "fc")):
                head.append(p)
            else:
                backbone.append(p)
    else:
        backbone = [p for p in model.parameters()]
        head = []
    groups = [{"params": backbone, "lr": cfg["lr_backbone"]}] if backbone else []
    if head:
        groups.append({"params": head, "lr": cfg["lr_head"]})
    return groups


def freeze_backbone(model: nn.Module) -> None:
    if hasattr(model, "head"):
        for p in model.backbone.parameters():
            p.requires_grad_(False)
    elif hasattr(model, "classification_head"):
        for n, p in model.named_parameters():
            if not any(k in n for k in ("head", "classifier", "fc")):
                p.requires_grad_(False)
    else:
        for n, p in model.named_parameters():
            if not any(k in n for k in ("head", "classifier", "fc")):
                p.requires_grad_(False)


def unfreeze_all(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad_(True)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, list[int]]:
    model.eval()
    all_probs = []
    all_labels = []
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for imgs, labels, _ids in loader:
            imgs = imgs.to(device, non_blocking=True)
            logits = model(imgs)
            probs = torch.softmax(logits.float(), dim=1)
            all_probs.append(probs.cpu())
            all_labels.extend(labels.tolist())
    return torch.cat(all_probs, dim=0), all_labels


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data_dir", default="data/aptos")
    ap.add_argument("--split_dir", default="splits")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--epochs", type=int, default=None, help="override config epochs (for smoke tests)")
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_dir = None
    for name in ("train_images", "images"):
        d = pathlib.Path(args.data_dir) / name
        if d.is_dir():
            image_dir = d
            break
    if image_dir is None:
        raise SystemExit(f"image dir not found under {args.data_dir}")

    device = torch.device("cuda")
    n = cfg.get("num_classes", 5)
    seed = cfg.get("seed", 42)
    torch.manual_seed(seed)

    train_ds = AptosDataset(args.split_dir + "/train.csv", image_dir, cfg["input_size"], training=True)
    val_ds = AptosDataset(args.split_dir + "/val.csv", image_dir, cfg["input_size"], training=False)

    w = class_weights(train_ds.labels, n).to(device)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
                            num_workers=4, pin_memory=True)

    model = import_model(cfg, device)
    nparams = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    epochs = args.epochs or cfg["epochs"]
    head_only = cfg.get("head_only_epochs", 0)

    freeze_backbone(model)
    opt = torch.optim.AdamW(group_params(model, cfg), weight_decay=cfg["weight_decay"])
    crit = nn.CrossEntropyLoss(weight=w)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs - head_only, 1), eta_min=cfg["eta_min"])
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    print(f"model={cfg['model']} params={nparams:.1f}M epochs={epochs} batch={cfg['batch_size']} "
          f"head-only={head_only} in={cfg['input_size']}")
    print(f"train={len(train_ds)} val={len(val_ds)}")

    history: list[dict] = []
    best_f1 = -1.0
    best_epoch = -1
    poor = 0

    for epoch in range(epochs):
        if epoch == head_only:
            unfreeze_all(model)
            opt = torch.optim.AdamW(group_params(model, cfg), weight_decay=cfg["weight_decay"])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs - epoch, 1), eta_min=cfg["eta_min"])
            print(f">>> unfreezing backbone at epoch {epoch}")

        model.train()
        run_loss = 0.0
        n_batch = 0
        t0 = time.time()
        for imgs, labels, _ids in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(imgs)
                loss = crit(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.detach().item()
            n_batch += 1
        train_loss = run_loss / max(n_batch, 1)

        probs, y_true = evaluate(model, val_loader, device)
        y_pred = probs.argmax(1).tolist()
        vf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        vqwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")

        rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_macro_f1": round(vf1, 4),
            "val_qwk": round(vqwk, 4),
            "sec": round(time.time() - t0, 1),
        }
        history.append(rec)
        print(f"ep {epoch:02d} | loss {train_loss:.4f} | valF1 {vf1:.4f} | valQWK {vqwk:.4f} | {rec['sec']}s")

        if vf1 > best_f1:
            best_f1 = vf1
            best_epoch = epoch
            poor = 0
            torch.save({"model": cfg["model"], "input_size": cfg["input_size"],
                        "state_dict": model.state_dict(), "epoch": epoch,
                        "val_macro_f1": vf1, "val_qwk": vqwk},
                       out_dir / "best.pth")
        else:
            poor += 1
            if poor >= cfg.get("early_stop_patience", 7) and epoch >= head_only:
                print(f"early stop at epoch {epoch} (best ep {best_epoch}, F1 {best_f1:.4f})")
                break

    with open(out_dir / "history.json", "w") as f:
        json.dump({"config": {k: v for k, v in cfg.items()},
                   "best": {"epoch": best_epoch, "val_macro_f1": best_f1}}, f, indent=2)
    print(f"saved best -> {out_dir / 'best.pth'} (F1 {best_f1:.4f} @ ep {best_epoch})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

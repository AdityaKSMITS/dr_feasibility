"""Grad-CAM on IDRiD with lesion-mask IoU (38.md sections 17 + 19).

Usage:
    python src/explainability.py --model resnet50 \
        --checkpoint checkpoints/model_a_resnet50/best.pth \
        --idrid_dir data/idrid --output_dir results/explainability
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import cv2
import numpy as np
import torch
from grad_cam import GradCAM, FullGradCAM
from PIL import Image

from preprocess import FundusPreprocessor


def _find_idrid_pairs(idrid_dir: pathlib.Path, max_n: int | None = None) -> list[tuple[pathlib.Path, pathlib.Path]]:
    seg = idrid_dir / "A. Segmentation"
    if not seg.is_dir():
        candidates = [d for d in idrid_dir.iterdir() if d.is_dir() and "seg" in d.name.lower()]
        if not candidates:
            raise SystemExit(f"no 'A. Segmentation' directory under {idrid_dir}")
        seg = candidates[0]
    img_dir = next((d for d in seg.iterdir() if d.is_dir() and "original" in d.name.lower()), None)
    gt_dir = next((d for d in seg.iterdir() if d.is_dir() and ("truth" in d.name.lower() or "mask" in d.name.lower())), None)
    if img_dir is None or gt_dir is None:
        raise SystemExit(f"cannot find original/mask subdirs in {seg}; found: {[d.name for d in seg.iterdir()]}")
    pairs = []
    for f in sorted(img_dir.iterdir()):
        if f.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        g = gt_dir / f.name
        pairs.append((f, g))
        if max_n and len(pairs) >= max_n:
            break
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--idrid_dir", default="data/idrid")
    ap.add_argument("--output_dir", default="results/explainability")
    ap.add_argument("--max_n", type=int, default=None)
    args = ap.parse_args()

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    import timm
    model = timm.create_model(ckpt.get("model", args.model), pretrained=False, num_classes=5)
    model.load_state_dict(ckpt["state_dict"])
    model = model.cuda().eval()

    prep = FundusPreprocessor(input_size=ckpt.get("input_size", 512), training=False)
    pairs = _find_idrid_pairs(pathlib.Path(args.idrid_dir), args.max_n)
    print(f"IDRiD pairs: {len(pairs)}")

    # pick the last conv layer as the Grad-CAM target (38.md section 19)
    target_layer = None
    for name, m in list(model.named_modules())[::-1]:
        if isinstance(m, (torch.nn.Conv2d, torch.nn.modules.conv._ConvND)):
            target_layer = m
            target_name = name
            break
    if target_layer is None:
        # resnet fallback: last conv block
        target_layer = model.layer4[-1].conv2 if hasattr(model, "layer4") else None
        target_name = "layer4.conv2"
    print(f"target layer: {target_name} ({type(target_layer).__name__})")

    cam = GradCAM(model=model, target_layer=target_layer, use_cuda=True)

    results = []
    for idx, (img_path, mask_path) in enumerate(pairs):
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print(f"skip {img_path.name}: missing mask")
            continue
        mask = (mask > 128).astype(np.uint8)

        x = prep(img_path).float().cuda()  # 3 x H x W
        with torch.no_grad():
            logits = model(x.unsqueeze(0))
            prob = torch.softmax(logits.float(), dim=1)[0]
            pred = int(prob.argmax().item())
        ref = prob[2:].sum().item() >= 0.5

        # grad-cam on predicted class (or referable class if pred is referable)
        target_idx = pred
        heat = cam(x.unsqueeze(0), targets=[target_idx])[0]
        heat = heat.squeeze().cpu().numpy()
        heat = (heat - heat.min()) / max(heat.max() - heat.min(), 1e-8)
        heat = cv2.resize(heat, (w, h), interpolation=cv2.INTER_AREA)

        # top-30% activation region
        thr = np.quantile(heat, 0.7)
        act = (heat >= thr).astype(np.uint8)

        # IoU of activation with lesion mask
        inter = int(((act == 1) & (mask == 1)).sum())
        union = int(((act == 1) | (mask == 1)).sum())
        iou = inter / max(union, 1)

        # save heatmap + overlay
        hm = (heat * 255).astype(np.uint8)
        overlay = cv2.addWeighted(img, 0.5, cv2.applyColorMap(hm, cv2.COLORMAP_JET), 0.5, 0)
        base = f"{pred}_{'ref' if ref else 'nonref'}"
        cv2.imwrite(str(out_dir / f"{img_path.stem}_{base}_heatmap.png"), overlay)

        results.append({
            "image": img_path.name,
            "pred_class": pred,
            "ref_prob": round(float((prob[2:] + prob[3:] + prob[4:]).sum().item()), 4),
            "iou_lesion_mask": round(float(iou), 4),
        })
        if (idx + 1) % 10 == 0:
            print(f"  {idx + 1}/{len(pairs)} done; mean IoU so far = {np.mean([r['iou_lesion_mask'] for r in results]):.3f}")

    # also save on APTOS test images if provided? not requested; skip.
    summary = {
        "n": len(results),
        "mean_iou_lesion_mask": round(float(np.mean([r["iou_lesion_mask"] for r in results])), 4),
        "median_iou_lesion_mask": round(float(np.median([r["iou_lesion_mask"] for r in results])), 4),
        "results": results,
    }
    (out_dir / "idrid_gradcam_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

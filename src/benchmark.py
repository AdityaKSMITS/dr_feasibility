"""Batch-1 inference latency benchmark (38.md section 21).

    python src/benchmark.py --checkpoint checkpoints/model_a_resnet50/best.pth \
        --model resnet50 --output_dir results/benchmarks
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--output_dir", default="results/benchmarks")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    import timm
    model = timm.create_model(ckpt.get("model", args.model), pretrained=False, num_classes=5)
    model.load_state_dict(ckpt["state_dict"])
    model = model.cuda().bfloat16().eval()
    in_size = ckpt.get("input_size", 512)
    x = torch.randn(1, 3, in_size, in_size, device="cuda", dtype=torch.bfloat16)

    # warmup
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for _ in range(args.warmup):
            model(x)
    torch.cuda.synchronize()

    # measured run, per-iteration timing with sync bracket
    times = []
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for _ in range(args.iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)  # ms

    times = np.array(times)
    out = {
        "model": ckpt.get("model", args.model),
        "input_size": in_size,
        "dtype": "bfloat16",
        "warmup": args.warmup,
        "iters": args.iters,
        "mean_ms": round(float(times.mean()), 3),
        "median_ms": round(float(np.median(times)), 3),
        "p95_ms": round(float(np.percentile(times, 95)), 3),
        "max_ms": round(float(times.max()), 3),
        "throughput_fps": round(1000.0 / times.mean(), 1),
    }
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fp = out_dir / f"{out['model']}.json"
    fp.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

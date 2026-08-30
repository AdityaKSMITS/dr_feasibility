"""Orchestrator for the DR feasibility pipeline (order per 38.md section 25).

Stages:
    data      -> verify data, build splits
    train-all -> train the 3 models (baseline, strong, efficient)
    eval-all  -> val/test, threshold, messidor-2, grad-cam, calibration, benchmark
    all       -> the three above in order

Run from the repo root (dr_feasibility/):
    python run_pipeline.py <stage>
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
SRC = ROOT / "src"
PY = sys.executable

TRAIN_CONFIGS = [
    ("configs/baseline.yaml",  "checkpoints/model_a_resnet50"),
    ("configs/strong.yaml",    "checkpoints/model_b_effnetb4"),
    ("configs/efficient.yaml", "checkpoints/model_c_mobilenetv3"),
]

ALL_MODELS = [
    ("model_a_resnet50",  "resnet50",           "checkpoints/model_a_resnet50/best.pth"),
    ("model_b_effnetb4",  "efficientnet_b4",    "checkpoints/model_b_effnetb4/best.pth"),
    ("model_c_mobilenetv3","mobilenetv3_large_100", "checkpoints/model_c_mobilenetv3/best.pth"),
]


def run(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(str(c) for c in cmd)}")
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit(f"failed (rc={r.returncode}): {cmd[1] if len(cmd) > 1 else cmd}")


def stage_data() -> None:
    run([PY, str(SRC / "data_split.py"), "--data_dir", "data/aptos", "--output_dir", "splits"])


def stage_train_all() -> None:
    for cfg, out in TRAIN_CONFIGS:
        run([PY, str(SRC / "train.py"), "--config", cfg, "--data_dir", "data/aptos",
             "--split_dir", "splits", "--output_dir", out])


def pick_winner() -> tuple[str, str, str]:
    """Choose candidate model by val macro-F1 from each model's history/best."""
    best = None
    # read best.pth metadata
    for name, model, ckpt in ALL_MODELS:
        p = ROOT / ckpt
        if not p.exists():
            continue
        import torch
        ck = torch.load(p, map_location="cpu", weights_only=False)
        f1 = ck.get("val_macro_f1", -1)
        print(f"candidate {name}: val_macro_f1={f1}")
        if best is None or f1 > best[1]:
            best = (name, f1, ROOT / ckpt)
    if best is None:
        raise SystemExit("no trained checkpoints found — run `train-all` first")
    return best  # (name, f1, checkpoint_path)


def stage_eval_all() -> None:
    import json
    winner = pick_winner()
    print(f"selecting candidate: {winner[0]} (F1={winner[1]:.4f})")

    for name, model, ckpt in ALL_MODELS:
        p = ROOT / ckpt
        if not p.exists():
            print(f"skip {name}: no checkpoint")
            continue
        res = ROOT / "results" / name
        run([PY, str(SRC / "evaluate.py"), "--model", model,
             "--checkpoint", str(p), "--dataset", "aptos", "--split", "val",
             "--output_dir", str(res)])
        run([PY, str(SRC / "threshold_tuner.py"), "--results_dir", str(res)])
        run([PY, str(SRC / "evaluate.py"), "--model", model,
             "--checkpoint", str(p), "--dataset", "aptos", "--split", "test",
             "--output_dir", str(res),
             "--threshold", str(json.loads((res / "threshold.json").read_text())["threshold"])])

    # external (winner only)
    res = ROOT / "results" / winner[0]
    thr = json.loads((res / "threshold.json").read_text())["threshold"]
    run([PY, str(SRC / "evaluate.py"), "--model", winner[1].replace("model", "x"),
         "--checkpoint", str(winner[2]), "--dataset", "messidor2",
         "--data_dir", "data/messidor2", "--output_dir", str(ROOT / "results" / "external"),
         "--threshold", str(thr)])

    # explainability (winner only)
    run([PY, str(SRC / "explainability.py"), "--model", "dummy",
         "--checkpoint", str(winner[2]), "--idrid_dir", "data/idrid",
         "--output_dir", str(ROOT / "results" / "explainability")])

    # calibration on val (winner only, redo with existing preds)
    run([PY, str(SRC / "evaluate.py"), "--model", "dummy",
         "--checkpoint", str(winner[2]), "--dataset", "aptos", "--split", "val",
         "--output_dir", str(res), "--calibrate"])

    # benchmark (all 3)
    for name, model, ckpt in ALL_MODELS:
        p = ROOT / ckpt
        if not p.exists():
            continue
        run([PY, str(SRC / "benchmark.py"), "--checkpoint", str(p),
             "--output_dir", str(ROOT / "results" / "benchmarks")])


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("data", "train-all", "eval-all", "all"):
        raise SystemExit(__doc__)
    stage = sys.argv[1]
    if stage in ("data", "all"):
        stage_data()
    if stage in ("train-all", "all"):
        stage_train_all()
    if stage in ("eval-all", "all"):
        stage_eval_all()
    print("\npipeline stage(s) complete.")

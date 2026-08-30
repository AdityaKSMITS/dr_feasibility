"""Lock the referable-DR threshold STRICTLY on the validation set (38.md section 13).

Writes results/<model>/threshold.json; every downstream eval (test, Messidor-2)
reads from that file — the value is never recomputed.

Usage:
    python src/threshold_tuner.py --results_dir results/model_a_resnet50 \
        --target_specificity 0.85
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True, help="dir containing val_predictions.csv")
    ap.add_argument("--target_specificity", type=float, default=0.85)
    args = ap.parse_args()

    d = pathlib.Path(args.results_dir)
    d.mkdir(parents=True, exist_ok=True)
    pv = pd.read_csv(d / "val_predictions.csv")
    y = (pv["y_true"] >= 2).astype(int).values
    p = pv["p_ref"].values

    if not (0 < y.sum() < len(y)):
        raise SystemExit("validation set lacks both referable and non-referable samples; cannot tune")

    best_t = None
    best_sens = -1.0
    best_spec = -1.0
    # scan a fine grid (equivalent set of operating points to roc_curve)
    grid = np.unique(np.quantile(p, np.linspace(0, 1, 5000)))
    for t in grid:
        yp = (p >= t).astype(int)
        spec = float(((yp == 0) & (y == 0)).sum() / max((y == 0).sum(), 1))
        sens = float(((yp == 1) & (y == 1)).sum() / max((y == 1).sum(), 1))
        if spec < args.target_specificity - 1e-9:
            continue
        # maximize sensitivity subject to specificity >= target
        if sens > best_sens or (sens == best_sens and spec > best_spec):
            best_sens, best_spec, best_t = sens, spec, float(t)

    if best_t is None:
        # best feasible point (max sensitivity at max specificity achievable)
        cand = []
        for t in np.unique(grid):
            yp = (p >= t).astype(int)
            spec = float(((yp == 0) & (y == 0)).sum() / max((y == 0).sum(), 1))
            sens = float(((yp == 1) & (y == 1)).sum() / max((y == 1).sum(), 1))
            cand.append((t, sens, spec))
        t, sens, spec = max(cand, key=lambda c: c[1])
        flagged = True
    else:
        flagged = False

    out = {
        "threshold": round(best_t, 6),
        "val_sensitivity_at_threshold": round(best_sens, 4),
        "val_specificity_at_threshold": round(best_spec, 4),
        "target_specificity": args.target_specificity,
        "target_not_achievable": flagged,
        "lock_note": "LOCKED — read-only from this moment on (test + messidor2 use this exact value)",
    }
    fp = d / "threshold.json"
    fp.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"LOCKED -> {fp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

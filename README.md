# SIH 38 — Diabetic Retinopathy Feasibility

Run the full pipeline end-to-end (or a stage):

```bash
python run_pipeline.py data        # verify data + make splits
python run_pipeline.py train-all   # train ResNet-50, EfficientNet-B4, MobileNetV3
python run_pipeline.py eval-all    # val+test metrics, threshold, external, grad-cam, calibration, benchmark
python run_pipeline.py all         # data -> train-all -> eval-all
```

Each stage is also runnable standalone (see each `src/*.py --help`).
`run_pipeline.py` is a thin wrapper that just calls the `src/*.py` scripts in
the order prescribed by `38.md` section 25.

## Directory layout
- `configs/` — per-model hyperparameters
- `src/` — data_split, preprocess, train, evaluate, threshold_tuner, explainability, benchmark
- `splits/` — locked APTOS train/val/test CSVs (generated once)
- `checkpoints/<model>/best.pth` — trained weights (best by val macro-F1)
- `results/<model>/` — val/test metrics, threshold.json (LOCKED), predictions, calibration
- `results/external/` — Messidor-2 frozen eval
- `results/explainability/` — IDRiD Grad-CAM overlays + IoU vs lesion masks
- `results/benchmarks/` — batch-1 latency per model

## Data placement (you do this once)
See `DATA_CHECKLIST.md`.

## venv
```
source .venv/bin/activate
```

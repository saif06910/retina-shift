# Retina Shift

What happens when a retinal classifier sees the same eye in a worse photo? This experiment trains a small PyTorch model on RetinaMNIST, then blurs and darkens copies of the held-out images.

## What changed when the images got worse?

With blur and underexposure together, the model got **138 of 400** predictions wrong when it answered every time. After withholding low-confidence predictions, it got **91 of 288** answers wrong. That is **34.5% vs 31.6%** error at **72%** coverage. The remaining 112 images still need a decision. [Run measurements](results/metrics.csv)

## Why measure coverage?

An error rate can look better simply because the system skips difficult images. Coverage tells you what the lower error rate cost.

## Data

The official [RetinaMNIST 64 archive](https://zenodo.org/records/10519652) provides the train, validation and test splits. The binary target is the dataset's label for moderate diabetic retinopathy or higher. The experiment applies blur and underexposure to copies of the same validation and held-out test images. See [attribution](ATTRIBUTION.md) and the [model card](MODEL_CARD.md).

## How the experiment works

In [`retina_shift.py`](retina_shift.py), start with `run()`. It trains on clean images, calls `transform()` to create the stress conditions and fits a confidence adjustment in `calibrate()` using validation data. It fixes the deferral threshold before opening the test results. `statistics()` counts errors on the images the policy kept and computes ranking and probability metrics from all scores.

## Results table

| Condition | Images | AUROC | Always-score error | Error on scored images after deferral | Coverage after deferral | Brier before → after calibration |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 400 | 0.817 | 23.8% | 21.3% | 90.5% | 0.170 → 0.170 |
| Blur | 400 | 0.793 | 24.0% | 22.4% | 89.2% | 0.179 → 0.179 |
| Underexposure | 400 | 0.771 | 26.5% | 25.1% | 77.8% | 0.210 → 0.210 |
| Blur + underexposure | 400 | 0.732 | 34.5% | 31.6% | 72.0% | 0.236 → 0.235 |

The image conditions are paired on the same test images. The deferral column measures a selected subset in each condition. Brier and AUROC use all images. Source: [metrics.csv](results/metrics.csv).

## Errors and unanswered images

![Comparison of error rates, with the number of retained images shown for each condition.](figures/selective-error.svg)

## Limitations

Blur and darkness were simulated on one dataset. The benchmark has no external site or patient IDs to audit overlap and subgroup performance. The squared probability error (Brier score) barely moved after calibration. **Research and portfolio project only. Not a medical device and not for clinical use.** [Model card](MODEL_CARD.md)

## How to reproduce

Use Python 3.12 on Windows or Linux with the CPU PyTorch wheels. Run from the clone root.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python retina_shift.py smoke
python retina_shift.py download
python retina_shift.py run
```

The full run writes a metrics CSV, a run manifest, and an ignored TorchScript artifact for [Retina Serve](https://github.com/saif06910/retina-serve). The smoke run uses generated input and writes into a temporary directory. [Captured run configuration](results/run.json)

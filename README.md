# Retina Shift

Retina Shift trains a small PyTorch model to flag the higher diabetic-retinopathy grades in a fundus-image benchmark. It measures how controlled blur and underexposure change performance and whether deferring uncertain images reduces prediction error. **Research and portfolio project only. Not a medical device and not for clinical use.**

## Headline result

With combined blur and underexposure, the always-score baseline made errors on **34.5%** of test images. The deferral policy made errors on **31.6%** of the images it scored and scored **72%** of the test images. [Run measurements](results/metrics.csv)

## Problem and why it matters

An image classifier can appear reliable on its ordinary test set and struggle after acquisition conditions change. Reporting error alongside coverage shows both sides of deferral: the predictions it avoids and the work it leaves unresolved.

## Data

The official [RetinaMNIST 64 archive](https://zenodo.org/records/10519652) provides the train, validation and test splits. The binary target is the dataset's label for moderate diabetic retinopathy or higher. The experiment applies blur and underexposure to copies of the same validation and held-out test images. See [attribution](ATTRIBUTION.md) and the [model card](MODEL_CARD.md).

## Method

Train a small convolutional network with binary cross-entropy on the clean training split. Fit a temperature on the mixed validation conditions so confidence can be adjusted without changing the class boundary. Fix a confidence cut-off from the same validation set before evaluating test images. Compare the same network when it always scores an image, when only its probability is recalibrated, and when it also defers low-confidence outputs. Brier score is mean squared error of the predicted probability. AUROC summarizes how well scores rank positive above negative images.

## Results table

| Condition | Images | AUROC | Always-score error | Error on scored images after deferral | Coverage after deferral | Brier before → after calibration |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 400 | 0.817 | 23.8% | 21.3% | 90.5% | 0.170 → 0.170 |
| Blur | 400 | 0.793 | 24.0% | 22.4% | 89.2% | 0.179 → 0.179 |
| Underexposure | 400 | 0.771 | 26.5% | 25.1% | 77.8% | 0.210 → 0.210 |
| Blur + underexposure | 400 | 0.732 | 34.5% | 31.6% | 72.0% | 0.236 → 0.235 |

The image conditions are paired on the same test images. The deferral column measures a selected subset in each condition. Brier and AUROC use all images. Source: [metrics.csv](results/metrics.csv).

## Figures

![Prediction errors for always-score and deferral policies under each image condition.](figures/selective-error.svg)

Read the paired bars with the coverage column. The combined stress left roughly a quarter of the benchmark images without a prediction.

## Limitations

The perturbations are synthetic and the release does not contain identifiers for checking patient overlap or subgroup performance. This is a single-data-source study with no external-site test. The model still makes substantial errors among retained images under combined stress. Temperature scaling only modestly changed squared probability error in this run. See the [model card](MODEL_CARD.md) for intended use and limitations.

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

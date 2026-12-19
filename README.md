# SRR microwave sensing | V7.5 CNN, LDA and Shape36

This release contains simulated scattering data and Python code for estimating the left and right boundaries of a dielectric inclusion in a 2.5 mm by 1.2 mm window. It covers simulation and synthetic-data experiments only. It does not include phantom measurements or scanner control software.

## Quick start

Extract the archive and run all commands from the directory containing this README. Use Python 3.11 in a fresh environment. The pinned versions reflect the Windows CPU test environment (Python 3.11.14). A GPU is optional. Only load trusted PyTorch and joblib files.

    python -m venv .venv

Activate with .venv\Scripts\Activate.ps1 in Windows PowerShell or source .venv/bin/activate on Linux/macOS. Then run

    python -m pip install -r requirements.txt
    python validate.py

The validation script loads raw data, checks split membership, runs the released predictor and compares every rounded boundary and LDA route with the archived predictions. No training or synthetic data are needed.

| Metric on 294 validation samples | Expected result |
|---|---:|
| Boundary MAE | 0.081633 mm |
| Center MAE | 0.077551 mm |
| Mean interval IoU | 0.819299 |
| LDA routing accuracy | 93.88% |

The reported endpoints are rounded independently to 0.1 mm. Boundary MAE averages the two absolute endpoint errors over all samples. Center MAE uses the midpoint of each interval. IoU is the intersection length divided by the union length. The reference table distinguishes continuous (raw_) and rounded (ref_) results.

## Original simulations

The data/ directory contains 42 unmodified CSV files from 14 geometries. Each four-digit code encodes width and height in tenths of a millimeter, in that order. Preserve leading zeros.

- Squares: 0505, 0606, 0707, 0808, 0909, 1010.
- Rectangles: 0506, 0605, 0608, 0806, 0709, 0907, 0810, 1008.

Each geometry has S11, S21 and S22 files. For the last six rectangles, the file without a port suffix contains S21. Both naming conventions are supported. Group rows by delta_xx and delta_yy (mm) and align the ports by frequency. Each accepted sweep has 191 frequencies from 1 to 20 GHz in 0.1 GHz steps. Magnitudes are in dB and phases in degrees. The loader converts them to six real/imaginary channels. Use the loader and manifest for the mapping from simulation offsets to physical labels.

The simulation grid uses 0.1 mm increments. Invalid groups are retained in the source files and excluded by the loader. See reference/00_dropped_groups.csv. The 1,464 accepted samples comprise 1,170 training and 294 validation samples. The exact membership is in reference/00_split_manifest.csv.

The fixed_split function holds out all samples with left endpoint 0.4, 1.5 or 1.7 mm, plus six (left, right) intervals in mm: (0, 0.6), (0, 1.0), (0.1, 0.6), (0.1, 0.8), (0.2, 1.0) and (0.2, 1.1). Some left coordinates therefore occur in both subsets. The seed and val_fraction arguments do not change this fixed split. Training uses inverse source-count weights and replacement to balance geometries in expectation.

## Predict one sweep

    python predict_v75_fresh.py --prefix data/0505 --dx -1 --dy 0

The offsets select one simulation sweep. The predictor reports routing, continuous estimates and rounded boundaries in mm. Alternatively, pass --csv with a single combined sweep using the frequency and six port columns defined in predict_v75_fresh.py. No target labels are required.

The default models/ directory contains best_model.pt (CNN weights, normalization and configuration) and lda_priors.joblib (fitted spatial priors). Keep these files together. Paths in the checkpoint metadata and reference/summary.json have been made portable. The original validation table is reference/01_validation_predictions.csv.

## Train the CNN and LDA from scratch

    python train_v75_0606_fresh.py

Defaults read data/ and write to training_output/. Choose a new or empty directory for each run. For a short installation test, run

    python train_v75_0606_fresh.py --epochs 1 --out_dir smoke_test

To use a new checkpoint, add --run training_output to the single-sweep prediction command. The validation script always checks the released models. Retraining may vary across hardware and numerical libraries. The archived inference results are the reproducibility target.

## Fit the surrogate and evaluate synthetic spectra

    python shape36_14sources_v75_fresh.py

The generator fits on all 14 original geometries, including positions in the CNN validation split. It refits from source data on each run and needs no separate generator checkpoint. It synthesizes centered sweeps for all 36 width-height combinations from 0.5 to 1.0 mm at 0.1 mm increments. The frozen CNN and LDA then evaluate 666 synthetic positions. All 666 are generated, including those at the 14 source geometries. To analyze only the 406 samples from 22 new geometries, exclude the 14 width-height pairs listed above.

The generated/ directory receives source counts, three spectral CSVs, predictions.csv, mae.csv and heatmaps. Rerunning replaces these outputs. The sample-weighted boundary MAE across all 666 positions was approximately 0.0471 mm in the CPU test. The mean across geometries gives equal weight to each size and differs slightly. Synthetic results characterize the surrogate experiment and are separate from validation on original simulations.

## Integrity

SHA256SUMS.txt lists SHA-256 hashes for all other files in this release. From the extracted project directory on Linux, run sha256sum -c SHA256SUMS.txt to verify them.

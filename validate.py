"""Evaluate the released CNN and LDA on the archived simulation split."""
from pathlib import Path

import numpy as np
import pandas as pd

import train_v75_0606_fresh as cnn
from predict_v75_fresh import Predictor

ROOT = Path(__file__).resolve().parent


def main():
    data = ROOT / "data"
    reference = ROOT / "reference"
    samples = [s for rows, _ in cnn.read_squares(data) for s in rows]
    for spec in cnn.RECT_SPECS:
        samples.extend(cnn.load_rectangle_source(data, *spec)[0])
    train, valid, _ = cnn.fixed_split(samples, 0.2, 42)
    manifest = pd.read_csv(reference / "00_split_manifest.csv")
    for label, rows in [("train", train), ("valid", valid)]:
        expected = manifest.loc[manifest.split == label, "sample_id"]
        if sorted(expected) != sorted(s.sample_id for s in rows):
            raise ValueError(f"Unexpected {label} membership")
    pred = pd.DataFrame(Predictor().predict_features(np.stack([s.feat for s in valid])))
    ref = pd.read_csv(reference / "01_validation_predictions.csv").set_index("sample_id")
    ref = ref.loc[[s.sample_id for s in valid]].reset_index()
    left, right = pred.x_left_mm, pred.x_right_mm
    x = np.array([s.x_left for s in valid])
    y = np.array([s.x_right for s in valid])
    intersection = (np.minimum(right, y) - np.maximum(left, x)).clip(lower=0)
    union = np.maximum(right, y) - np.minimum(left, x)
    print(f"Training: {len(train)}, validation: {len(valid)}")
    print(f"Boundary MAE: {((left-x).abs() + (right-y).abs()).mean()/2:.6f} mm")
    print(f"Center MAE: {(left+right-x-y).abs().mean()/2:.6f} mm")
    print(f"Mean interval IoU: {(intersection/union).mean():.6f}")
    print(f"LDA accuracy: {(pred.route == ref.true_route).mean():.2%}")
    np.testing.assert_allclose(left, ref.ref_x_left_mm, atol=1e-6)
    np.testing.assert_allclose(right, ref.ref_x_right_mm, atol=1e-6)
    np.testing.assert_array_equal(pred.route, ref.lda_route)
    print("All rounded boundaries and LDA routes match the reference.")


if __name__ == "__main__":
    main()

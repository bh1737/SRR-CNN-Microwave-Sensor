"""Inference for trusted local V7.5 original-LDA checkpoints."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import torch
import train_v75_0606_fresh as b

RUN = Path(__file__).resolve().parent / "models"
PORTS = {"S11": [b.S11_DB, b.S11_PH], "S21": [b.S21_DB, b.S21_PH],
         "S22": [b.S22_DB, b.S22_PH]}
COLS = [b.FREQ, *sum(PORTS.values(), [])]


def read_sample(prefix, dx=None, dy=None):
    """Select one sweep from the original HFSS files by raw offsets."""
    pieces = []
    for port, cols in PORTS.items():
        path = Path(f"{prefix}_{port}.csv")
        if port == "S21" and not path.exists():
            path = Path(f"{prefix}.csv")
        df = pd.read_csv(path)
        for key, value in [(b.DX, dx), (b.DY, dy)]:
            if value is not None:
                df = df[np.isclose(df[key], value, atol=1e-7, rtol=0)]
        if len(df) != 191 or df[b.FREQ].duplicated().any():
            raise ValueError(f"{path}: expected one 191-point sweep. Check --dx and --dy.")
        pieces.append(df.set_index(b.FREQ)[cols])
    return pd.concat(pieces, axis=1).reset_index()[COLS].sort_values(b.FREQ)


class Predictor:
    def __init__(self, run=RUN):
        run = Path(run)
        ck = torch.load(run / "best_model.pt", map_location="cpu", weights_only=False)
        if ck.get("architecture_version") != "mixed-fixed-y-original-lda-v7.5":
            raise ValueError("Expected V7.5 original dual LDA checkpoint")
        self.lda = joblib.load(run / "lda_priors.joblib")
        self.threshold = ck["args"]["edge_threshold"]
        if self.lda["threshold"] != self.threshold:
            raise ValueError("Inconsistent LDA and CNN thresholds")
        self.mean, self.std = ck["feat_mean"][0], ck["feat_std"][0]
        state = ck["model_state"]
        self.net = b.XOnlyBoundaryNet(ck["field_freqs"], state["field_profiles"].numpy(),
                                      ck["position_mode"])
        self.net.load_state_dict(state)
        self.net.eval()

    def predict(self, df):
        """One sweep, units GHz, dB and degrees. No ground truth required."""
        df = df[COLS].astype(float).sort_values(b.FREQ)
        if (len(df) != 191 or not np.isfinite(df.to_numpy()).all() or
                not np.allclose(df[b.FREQ], b.EXPECTED_FREQS, atol=1e-7, rtol=0)):
            raise ValueError("Expected finite values at 1 to 20 GHz in 0.1 GHz steps")
        return self.predict_features(b._group_to_feat(df)[None])[0]

    @torch.inference_mode()
    def predict_features(self, features):
        rows = [SimpleNamespace(feat=x) for x in features]
        p = b.predict_priors(self.lda, rows)
        x = torch.as_tensor((features-self.mean)/self.std, dtype=torch.float32)
        out = self.net(x, torch.from_numpy(p["left_p"]), torch.from_numpy(p["right_p"]),
                       torch.from_numpy(p["route"]).long(), self.threshold)
        results = []
        for i, route in enumerate(p["route"]):
            l, r = out["x_left"][i].item(), out["x_right"][i].item()
            left, right = b.round_boundaries(l, r)
            results.append(dict(route=b.route_name(route), left_p=float(p["left_p"][i]),
                                right_p=float(p["right_p"][i]), raw_left_mm=l, raw_right_mm=r,
                                x_left_mm=float(left), x_right_mm=float(right),
                                length_mm=round(float(right-left), 6)))
        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", type=Path, help="One combined sweep")
    src.add_argument("--prefix", help="File prefix for three port files, e.g. 0606")
    parser.add_argument("--dx", type=float)
    parser.add_argument("--dy", type=float)
    parser.add_argument("--run", type=Path, default=RUN)
    args = parser.parse_args()
    if args.csv and (args.dx is not None or args.dy is not None):
        parser.error("--dx and --dy apply only to --prefix")
    data = pd.read_csv(args.csv) if args.csv else read_sample(args.prefix, args.dx, args.dy)
    for key, value in Predictor(args.run).predict(data).items():
        print(f"{key} = {value}")


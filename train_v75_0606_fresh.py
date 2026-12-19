#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_v75_0606_fresh.py — V7.5. Scratch training by default. ref_* denotes independent rounding.

Fixed-y = 1.2 mm x-only boundary prediction restored from the earlier
2D MaskPriorNet / field-attention workflow.

Task
----
Input:
    six-channel broadband S-parameters
    [S21_re, S21_im, S11_re, S11_im, S22_re, S22_im], 1-20 GHz / 191 points
Output:
    x_left, x_right in a 2.5 mm x-window

Key reduction from the old 2D task
----------------------------------
- y is NOT predicted.
- every target mask is a full-height vertical strip spanning y=0..1.2 mm.
- original dy / rectangle height remain only as nuisance variation in spectra.
- geometry head predicts x_length + x0 only.
- x_left = x0; x_right = x0 + x_length.

Retained ideas from the old model
---------------------------------
- six-channel 1D CNN spectral encoder
- V1 high-frequency edge probabilities from grouped out-of-fold predictions
- parametric soft mask + direct mask fusion
- E/H field-attention prior (collapsed over y to an x-profile; optional)
- 0.1 mm STE snap supervision
- independent boundary rounding

Data supported
--------------
1) 0606, 0707, 0808, 0909, 1010 each require separate S11/S21/S22 files.
2) Rectangle sources 0608 / 0806 / 0709 / 0907 / 0810 / 1008.
   The x target uses the first dimension only; rectangle y-height is treated as nuisance.
   The loader supports either:
     a) one combined CSV containing S21/S11/S22, or
     b) historical three-file format: xxxx.csv=S21, xxxx_S11.csv=S11, xxxx_S22.csv=S22.

Validation
----------
- LEFT shares all three starting positions across splits, holding out whole
  intervals. Other regions hold out whole starting positions.
- reports raw continuous and 0.1-mm rounded metrics.
- main metrics: Left MAE, Right MAE, Boundary MAE, Center MAE, Length MAE, xIoU,
  each-edge <=0.1 mm, both-edges <=0.1 mm.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from itertools import combinations, product
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import roc_auc_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


# ============================================================
# Global configuration
# ============================================================
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

GRID_NX = 26
GRID_NY = 13
PIXEL_MM = 0.1
X_MAX_MM = 2.5
FIXED_Y_MM = 1.2
EXPECTED_N_FREQ = 191
EXPECTED_FREQS = np.round(np.arange(1.0, 20.0 + 1e-12, 0.1), 8)

MIN_X_LENGTH_MM = 0.4
MAX_X_LENGTH_MM = 1.1
HF_LDA_MIN_GHZ = 17.0
HF_LDA_MAX_GHZ = 20.0

FREQ = "Freq [GHz]"
DX = "delta_xx [mm]"
DY = "delta_yy [mm]"
INITIAL = "initial"
S21_DB = "dB(St(2,1)) []"
S21_PH = "arg(St(2,1)) [deg]"
S11_DB = "dB(St(1,1)) []"
S11_PH = "arg(St(1,1)) [deg]"
S22_DB = "dB(St(2,2)) []"
S22_PH = "arg(St(2,2)) [deg]"

RECT_SPECS = [
    ("0608", 0.6, 0.8),
    ("0806", 0.8, 0.6),
    ("0709", 0.7, 0.9),
    ("0907", 0.9, 0.7),
    ("0810", 0.8, 1.0),
    ("1008", 1.0, 0.8),
    ("0505", 0.5, 0.5),
    ("0506", 0.5, 0.6),
    ("0605", 0.6, 0.5),
]


# ============================================================
# Utilities
# ============================================================
def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def db_phase_to_re_im(db, phase_deg):
    db = np.asarray(db, dtype=np.float64)
    phase = np.deg2rad(np.asarray(phase_deg, dtype=np.float64))
    amp = np.power(10.0, db / 20.0)
    return (
        (amp * np.cos(phase)).astype(np.float32),
        (amp * np.sin(phase)).astype(np.float32),
    )


def smooth_l1_custom(diff: torch.Tensor, beta: float = 0.05):
    a = torch.abs(diff)
    return torch.where(a < beta, 0.5 * a * a / beta, a - 0.5 * beta)


def interval_metrics(pl, pr, tl, tr) -> Dict[str, float]:
    inter = max(0.0, min(pr, tr) - max(pl, tl))
    pred_len = max(pr - pl, 1e-12)
    true_len = max(tr - tl, 1e-12)
    union = pred_len + true_len - inter
    iou = inter / max(union, 1e-12)
    return {
        "x_iou": float(iou),
        "left_abs": abs(pl - tl),
        "right_abs": abs(pr - tr),
        "boundary_abs": 0.5 * (abs(pl - tl) + abs(pr - tr)),
        "center_abs": abs(0.5 * (pl + pr) - 0.5 * (tl + tr)),
        "length_abs": abs((pr - pl) - (tr - tl)),
        "left_signed": pl - tl,
        "right_signed": pr - tr,
        "left_le_0p1": float(abs(pl - tl) <= 0.1000001),
        "right_le_0p1": float(abs(pr - tr) <= 0.1000001),
        "both_exact": float(max(abs(pl-tl), abs(pr-tr)) <= 1e-6),
        "both_le_0p1": float(abs(pl - tl) <= 0.1000001 and abs(pr - tr) <= 0.1000001),
    }


def dice_loss_1d(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6):
    inter = (pred * target).sum(dim=1)
    denom = pred.sum(dim=1) + target.sum(dim=1)
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


def soft_snap_loss(x: torch.Tensor, step: float = 0.1):
    x_snap = torch.round(x / step) * step
    return F.smooth_l1_loss(x, x_snap)


def ste_round_to_grid(x: torch.Tensor, step: float = 0.1):
    z = x / step
    z_round = torch.round(z)
    return ((z_round - z).detach() + z) * step


def make_hard_profile(x_left: float, x_right: float) -> np.ndarray:
    """26-column occupancy, matching the old 0.1 mm pixel convention."""
    xl = int(round(float(x_left) / PIXEL_MM))
    xr = int(round(float(x_right) / PIXEL_MM))
    xl = max(0, min(GRID_NX - 1, xl))
    xr = max(xl + 1, min(GRID_NX, xr))
    out = np.zeros((GRID_NX,), dtype=np.float32)
    out[xl:xr] = 1.0
    return out


def source_balanced_sampler(samples: Sequence["Sample"]):
    counts = Counter(s.source_name for s in samples)
    weights = [1.0 / counts[s.source_name] for s in samples]
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(samples),
        replacement=True,
    )


# ============================================================
# Sample representation and data loading
# ============================================================
@dataclass
class Sample:
    sample_id: str
    source_name: str
    geometry_type: str
    feat: np.ndarray
    freqs: np.ndarray
    width_mm: float
    height_mm: float
    x_left: float
    x_right: float
    dy_mm: float

    @property
    def x_length(self):
        return self.x_right - self.x_left

    @property
    def x_center(self):
        return 0.5 * (self.x_left + self.x_right)


def _validate_group(g: pd.DataFrame) -> Tuple[bool, str]:
    if len(g) != EXPECTED_N_FREQ:
        return False, f"n={len(g)}"
    freqs = np.round(pd.to_numeric(g[FREQ], errors="coerce").to_numpy(dtype=float), 8)
    if len(np.unique(freqs)) != EXPECTED_N_FREQ:
        return False, "duplicate_freq"
    if not np.allclose(freqs, EXPECTED_FREQS, atol=1e-7):
        return False, "freq_grid"
    vals = g[[S21_DB, S21_PH, S11_DB, S11_PH, S22_DB, S22_PH]].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        return False, "nonfinite"
    return True, "ok"


def _group_to_feat(g: pd.DataFrame) -> np.ndarray:
    g = g.sort_values(FREQ)
    s21r, s21i = db_phase_to_re_im(g[S21_DB], g[S21_PH])
    s11r, s11i = db_phase_to_re_im(g[S11_DB], g[S11_PH])
    s22r, s22i = db_phase_to_re_im(g[S22_DB], g[S22_PH])
    return np.stack([s21r, s21i, s11r, s11i, s22r, s22i], axis=0).astype(np.float32)


SQUARE_NAMES = ("0606", "0707", "0808", "0909", "1010")


def _clean_numeric(df: pd.DataFrame, cols: Sequence[str]):
    out = df[list(cols)].copy()
    for c in cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def _pick_rect_main(data_dir: Path, name: str) -> Optional[Path]:
    """Primary rectangle file. Historical naming: xxxx.csv = S21,
    or xxxx_S21.csv when no plain xxxx.csv exists."""
    if name in SQUARE_NAMES:
        return data_dir / f"{name}_S21.csv"
    exact = data_dir / f"{name}.csv"
    if exact.exists():
        return exact
    # Accept explicit _S21 / _s21 companion as the main file.
    for suffix in (f"{name}_S21.csv", f"{name}_s21.csv"):
        p = data_dir / suffix
        if p.exists():
            return p
    cands = []
    for p in data_dir.glob(f"{name}*.csv"):
        low = p.name.lower()
        if any(tag in low for tag in ("_s11", "_s22", "_s21", "result", "prediction")):
            continue
        cands.append(p)
    if not cands:
        return None
    return sorted(cands, key=lambda p: p.stat().st_mtime, reverse=True)[0]


def _pick_rect_companion(data_dir: Path, name: str, suffix: str) -> Optional[Path]:
    """Resolve xxxx_S11.csv / xxxx_S22.csv (and tolerant timestamp variants)."""
    suffix = suffix.upper()
    exact = data_dir / f"{name}_{suffix}.csv"
    if exact.exists():
        return exact
    cands = list(data_dir.glob(f"{name}_{suffix}*.csv"))
    if not cands:
        # Windows users sometimes produce lower-case suffixes.
        cands = list(data_dir.glob(f"{name}_{suffix.lower()}*.csv"))
    if not cands:
        return None
    return sorted(cands, key=lambda p: p.stat().st_mtime, reverse=True)[0]


def _pick_rect_s11(data_dir: Path, name: str) -> Optional[Path]:
    return _pick_rect_companion(data_dir, name, "S11")


def _pick_rect_s22(data_dir: Path, name: str) -> Optional[Path]:
    return _pick_rect_companion(data_dir, name, "S22")


def _prepare_rect_piece(path: Path, sig_cols: Sequence[str], label: str) -> Tuple[Optional[pd.DataFrame], Optional[dict]]:
    """Read one S-parameter component and normalize merge keys."""
    df = pd.read_csv(path)
    needed = [DX, DY, FREQ] + list(sig_cols)
    missing = [c for c in needed if c not in df.columns]
    if missing:
        return None, {
            "file": path.name,
            "reason": f"{label}_missing_columns",
            "missing": "|".join(missing),
        }
    out = _clean_numeric(df, needed)
    for c in (DX, DY, FREQ):
        out[c] = out[c].round(8)
    return out, None


def load_rectangle_source(data_dir: Path, name: str, width: float, height: float) -> Tuple[List[Sample], List[dict]]:
    """
    Load historical rectangle files.

    Preferred/actual naming used by this project:
        0608.csv       -> S21
        0608_S11.csv   -> S11
        0608_S22.csv   -> S22

    The same convention is used for 0806/0709/0907/0810/1008.
    For backward compatibility, a combined main CSV containing all six signal
    columns is also accepted; if S11 or S22 are already in the main CSV their
    companion file is not required.
    """
    main_path = _pick_rect_main(data_dir, name)
    if main_path is None:
        return [], [{"file": name, "reason": "S21_main_not_found"}]

    main_raw = pd.read_csv(main_path)
    required_keys = [DX, DY, FREQ]
    if any(c not in main_raw.columns for c in required_keys):
        return [], [{"file": main_path.name, "reason": "S21_main_missing_keys"}]

    # S21 must come from xxxx.csv in the historical three-file convention.
    s21_cols = [S21_DB, S21_PH]
    if not all(c in main_raw.columns for c in s21_cols):
        return [], [{
            "file": main_path.name,
            "reason": "S21_main_missing_columns",
            "missing": "|".join([c for c in s21_cols if c not in main_raw.columns]),
        }]

    p21, err = _prepare_rect_piece(main_path, s21_cols, "S21")
    if err is not None:
        return [], [err]
    assert p21 is not None
    merged = p21
    used_files = [main_path.name]

    # S11: use main if combined, otherwise xxxx_S11.csv.
    s11_cols = [S11_DB, S11_PH]
    if name not in SQUARE_NAMES and all(c in main_raw.columns for c in s11_cols):
        p11, err = _prepare_rect_piece(main_path, s11_cols, "S11")
    else:
        path11 = _pick_rect_s11(data_dir, name)
        if path11 is None:
            return [], [{"file": main_path.name, "reason": "S11_companion_not_found", "expected": f"{name}_S11.csv"}]
        p11, err = _prepare_rect_piece(path11, s11_cols, "S11")
        used_files.append(path11.name)
    if err is not None:
        return [], [err]
    assert p11 is not None

    # S22: use main if combined, otherwise xxxx_S22.csv.
    s22_cols = [S22_DB, S22_PH]
    if name not in SQUARE_NAMES and all(c in main_raw.columns for c in s22_cols):
        p22, err = _prepare_rect_piece(main_path, s22_cols, "S22")
    else:
        path22 = _pick_rect_s22(data_dir, name)
        if path22 is None:
            return [], [{"file": main_path.name, "reason": "S22_companion_not_found", "expected": f"{name}_S22.csv"}]
        p22, err = _prepare_rect_piece(path22, s22_cols, "S22")
        used_files.append(path22.name)
    if err is not None:
        return [], [err]
    assert p22 is not None

    try:
        merged = merged.merge(p11, on=required_keys, how="inner", validate="one_to_one")
        merged = merged.merge(p22, on=required_keys, how="inner", validate="one_to_one")
    except Exception as e:
        return [], [{
            "file": "+".join(used_files),
            "reason": "three_file_merge_failed",
            "detail": str(e),
        }]

    if len(merged) == 0:
        return [], [{"file": "+".join(used_files), "reason": "three_file_merge_empty"}]

    samples, dropped = [], []
    for (dx, dy), g in merged.groupby([DX, DY], sort=True):
        ok, why = _validate_group(g)
        if not ok:
            dropped.append({
                "file": "+".join(used_files),
                "source": name,
                "dx": dx,
                "dy": dy,
                "reason": why,
            })
            continue
        x_left = float(dx) + 1.0
        x_right = x_left + float(width)
        if x_left < -1e-6 or x_right > X_MAX_MM + 1e-6:
            dropped.append({
                "file": "+".join(used_files),
                "source": name,
                "dx": dx,
                "dy": dy,
                "reason": "x_out_of_window",
            })
            continue
        feat = _group_to_feat(g)
        samples.append(Sample(
            sample_id=f"rect{name}_x{x_left:.2f}_y{float(dy):.2f}",
            source_name=f"rect{name}",
            geometry_type="rectangle",
            feat=feat,
            freqs=EXPECTED_FREQS.astype(np.float32),
            width_mm=float(width),
            height_mm=float(height),
            x_left=x_left,
            x_right=x_right,
            dy_mm=float(dy),
        ))

    if samples:
        print(
            f"[RECT {name}] loaded {len(samples)} samples from "
            f"{', '.join(used_files)}"
        )
    return samples, dropped


def count_routes(samples):
    left = sum(int(s.x_left <= 0.2 + 1e-6) for s in samples)
    right = sum(int(s.x_left > 0.2 + 1e-6 and s.x_right >= 2.3 - 1e-6) for s in samples)
    return left, len(samples) - left - right, right


def split_by_xleft(samples: Sequence[Sample], val_fraction: float, seed: int):
    groups = defaultdict(list)
    for s in samples:
        groups[round(float(s.x_left), 6)].append(s)
    xs = sorted(groups.keys())
    if len(xs) < 5:
        raise RuntimeError(f"Too few distinct x_left values for grouped split: {len(xs)}")
    rng = np.random.default_rng(seed)
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    n_val = max(2, min(len(xs) - 2, round(len(xs) * val_fraction)))
    totals = count_routes(samples)
    counts = {x: count_routes(groups[x]) for x in xs}
    best = None
    # Keep every x_left group intact. Treat a one-sample gap as balanced.
    for choice in combinations(xs, n_val):
        sizes = tuple(map(sum, zip(*(counts[x] for x in choice))))
        if any(n == 0 or n == total for n, total in zip(sizes, totals)):
            continue
        gap = abs(sizes[0] - sizes[2])
        rank = (max(0, gap - 1), abs(sum(sizes) - len(samples) * val_fraction),
                gap, rng.random())
        if best is None or rank < best[0]:
            best = (rank, choice)
    if best is None:
        raise ValueError("Cannot cover LEFT/CENTER/RIGHT in both splits. Check data or val_fraction.")
    # Retain the baseline non-LEFT split and redistribute its LEFT quota.
    val_x = set(best[1])
    positions = (0.0, 0.1, 0.2)
    quota = sum(len(groups[x]) for x in positions if x in val_x)
    val_x.difference_update(positions)
    options = []
    for x in positions:
        widths = Counter(round(float(r.x_right) - x, 6) for r in groups[x])
        if len(widths) < 2:
            raise ValueError(f"LEFT x={x} needs at least two distinct X intervals")
        k = min(len(widths)-1, max(1, round(len(widths)*quota/totals[0])))
        options.append([(ws, sum(widths[w] for w in ws))
                        for ws in combinations(sorted(widths), k)])

    def rank_left(choice):
        sizes = [n for _, n in choice]
        coverage = len({w for ws, _ in choice for w in ws})
        return (abs(sum(sizes)-quota), -coverage, max(sizes)-min(sizes), rng.random())

    selected = min(product(*options), key=rank_left)
    held = {x: ws for x, (ws, _) in zip(positions, selected)}
    train, valid = [], []
    for x, rows in groups.items():
        if x not in held:
            (valid if x in val_x else train).extend(rows)
            continue
        for r in rows:
            width = round(float(r.x_right) - x, 6)
            (valid if width in held[x] else train).append(r)
    return train, valid, sorted(val_x)


def calc_norm(samples: Sequence[Sample]):
    x = np.stack([s.feat for s in samples], axis=0)  # [N,6,191]
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    std = np.maximum(std, 1e-7)
    return mean.astype(np.float32), std.astype(np.float32)


# ============================================================
# LDA priors
# ============================================================
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

def feature_pair(rows,idx):
    x=np.stack([s.feat for s in rows]).astype(np.float32)
    return [x[:,k:k+2,:][:,:,idx].reshape(len(x),-1) for k in (2,4)]

def fit_original(rows,threshold):
    freqs=rows[0].freqs
    idx=np.flatnonzero((freqs>=17-1e-8)&(freqs<=20+1e-8))
    if len(idx)!=31:
        raise ValueError("Expected 31 high frequency bins")
    targets=([int(s.x_left<=.2+1e-8) for s in rows],
             [int(s.x_right>=2.3-1e-8) for s in rows])
    models=[LinearDiscriminantAnalysis().fit(x,y)
            for x,y in zip(feature_pair(rows,idx),targets)]
    return dict(idx=idx,models=models,threshold=threshold,version="V1-HF")

def predict_priors(bundle,rows):
    pairs=list(zip(bundle["models"],feature_pair(rows,bundle["idx"])))
    lp,rp=[m.predict_proba(x)[:,1].astype(np.float32) for m,x in pairs]
    margins=np.column_stack([m.decision_function(x) for m,x in pairs])
    route=np.where(np.maximum(lp,rp)>=bundle["threshold"],np.where(lp>=rp,1,2),0)
    return dict(left_p=lp,right_p=rp,route=route,margins=margins)

def predict_edges(bundle,rows):
    p=predict_priors(bundle,rows)
    return p["left_p"],p["right_p"]

def labels(rows):
    return np.array([1 if r.x_left<=.200001 else 2 if r.x_right>=2.299999 else 0 for r in rows])

@threadpool_limits.wrap(limits=1)
def build_priors(train,valid,seed,out_dir,mode,threshold):
    groups=[f"{s.x_left:.5f}_{s.x_right:.5f}" for s in train]
    if set(groups)&{f"{s.x_left:.5f}_{s.x_right:.5f}" for s in valid}:
        raise ValueError("Overlapping intervals")
    fold=np.full(len(train),-1)
    train_p={}
    cv=StratifiedGroupKFold(5,shuffle=True,random_state=seed)
    for k,(i,j) in enumerate(cv.split(groups,labels(train),groups)):
        m=fit_original([train[a] for a in i],threshold)
        for key,value in predict_priors(m,[train[a] for a in j]).items():
            if key not in train_p:
                train_p[key]=np.empty((len(train),*value.shape[1:]),dtype=value.dtype)
            train_p[key][j]=value
        fold[j]=k
    assert min(fold)>=0
    path=out_dir/"lda_priors.joblib"
    joblib.dump(fit_original(train,threshold),path)
    valid_p=predict_priors(joblib.load(path),valid)
    logs=[]
    for name,rows,p in [("train_oof",train,train_p),("valid",valid,valid_p)]:
        y=labels(rows)
        pd.DataFrame(dict(sample_id=[s.sample_id for s in rows],fold=fold if name=="train_oof" else -1,
            true_route=y,route_id=p["route"],left_p=p["left_p"],right_p=p["right_p"],
            left_margin=p["margins"][:,0],right_margin=p["margins"][:,1])).to_csv(
                out_dir/f"00_{name}_priors.csv",index=False)
        logs.append(dict(split=name,n=len(y),accuracy=np.mean(p["route"]==y),
            left_auc=roc_auc_score(y==1,p["left_p"]),right_auc=roc_auc_score(y==2,p["right_p"])))
    pd.DataFrame(logs).to_csv(out_dir/"00_lda_diagnostics.csv",index=False)
    print("[LDA V1]",logs)
    return train_p,valid_p


def parse_freq_from_name(fname: str):
    m = re.search(r"_([0-9]+(?:\.[0-9]+)?)G_", fname)
    return float(m.group(1)) if m else None


def load_single_field_map(filepath: str) -> np.ndarray:
    arr = np.loadtxt(filepath, skiprows=2)
    xyz = arr[:, :3]
    fx = arr[:, 3] + 1j * arr[:, 4]
    fy = arr[:, 5] + 1j * arr[:, 6]
    fz = arr[:, 7] + 1j * arr[:, 8]
    mag = np.sqrt(np.abs(fx) ** 2 + np.abs(fy) ** 2 + np.abs(fz) ** 2)
    xs, ys = xyz[:, 0], xyz[:, 1]
    xu, yu = np.sort(np.unique(xs)), np.sort(np.unique(ys))
    if len(xu) != GRID_NX or len(yu) != GRID_NY:
        raise ValueError(f"{os.path.basename(filepath)} grid={len(xu)}x{len(yu)}, expected 26x13")
    xi = {x: i for i, x in enumerate(xu)}
    yi = {y: i for i, y in enumerate(yu)}
    grid = np.zeros((GRID_NY, GRID_NX), np.float32)
    for row, m in zip(xyz, mag):
        grid[yi[row[1]], xi[row[0]]] = float(m)
    lo, hi = float(grid.min()), float(grid.max())
    if hi > lo:
        grid = (grid - lo) / (hi - lo)
    else:
        grid[:] = 0.0
    return grid


def load_field_x_profiles(field_dir: Path, fixed_json: Optional[Path] = None):
    if not field_dir.exists():
        print(f"[FIELD] {field_dir} not found -> zero prior")
        return np.array([0.0], np.float32), np.zeros((2, GRID_NX), np.float32)
    e_files, h_files = [], []
    for f in os.listdir(field_dir):
        p = field_dir / f
        if f.startswith("E_mag_") and f.endswith("_gland"):
            fr = parse_freq_from_name(f)
            if fr is not None: e_files.append((fr, p))
        elif f.startswith("H_mag_") and f.endswith("_gland"):
            fr = parse_freq_from_name(f)
            if fr is not None: h_files.append((fr, p))
    e_files.sort(); h_files.sort()
    if not e_files or not h_files:
        print("[FIELD] no E/H gland maps -> zero prior")
        return np.array([0.0], np.float32), np.zeros((2, GRID_NX), np.float32)
    ed = {float(f): p for f, p in e_files}
    hd = {float(f): p for f, p in h_files}
    common = sorted(set(ed).intersection(hd))
    if fixed_json is not None and fixed_json.exists():
        obj = json.loads(fixed_json.read_text(encoding="utf-8"))
        selected = obj.get("selected_freqs", obj.get("topk_freqs", obj if isinstance(obj, list) else []))
        selected = [float(x) for x in selected]
        common = [f for f in selected if f in ed and f in hd]
        print(f"[FIELD] fixed selected frequencies: {len(common)}")
    eprof, hprof = [], []
    for fr in common:
        em = load_single_field_map(str(ed[fr]))
        hm = load_single_field_map(str(hd[fr]))
        # fixed-y reduction: collapse y; keep only x sensitivity
        eprof.append(em.mean(axis=0))
        hprof.append(hm.mean(axis=0))
    if not eprof:
        return np.array([0.0], np.float32), np.zeros((2, GRID_NX), np.float32)
    eprof = np.stack(eprof).astype(np.float32)
    hprof = np.stack(hprof).astype(np.float32)
    return np.asarray(common, np.float32), np.concatenate([eprof, hprof], axis=0)


# ============================================================
# Dataset
# ============================================================
class XOnlyDataset(Dataset):
    def __init__(self, samples, feat_mean, feat_std, prior):
        self.samples = list(samples)
        self.mean = feat_mean
        self.std = feat_std
        self.prior = prior

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        x = (s.feat - self.mean[0]) / self.std[0]
        profile = make_hard_profile(s.x_left, s.x_right)
        return {
            "feat": torch.tensor(x, dtype=torch.float32),
            "profile": torch.tensor(profile, dtype=torch.float32),
            "x_left": torch.tensor([s.x_left], dtype=torch.float32),
            "x_right": torch.tensor([s.x_right], dtype=torch.float32),
            "x_length": torch.tensor([s.x_length], dtype=torch.float32),
            "x_center": torch.tensor([s.x_center], dtype=torch.float32),
            "left_p": torch.tensor([self.prior["left_p"][i]],dtype=torch.float32),
            "right_p": torch.tensor([self.prior["right_p"][i]],dtype=torch.float32),
            "route": torch.tensor(self.prior["route"][i],dtype=torch.long),
            "margins": torch.tensor(self.prior["margins"][i],dtype=torch.float32),
            "sample_id": s.sample_id,
            "source_name": s.source_name,
            "geometry_type": s.geometry_type,
            "true_height_mm": torch.tensor([s.height_mm], dtype=torch.float32),
            "dy_mm": torch.tensor([s.dy_mm], dtype=torch.float32),
        }


# ============================================================
# Model
# ============================================================
class ConvBlock1D(nn.Module):
    def __init__(self, c_in, c_out, k=5, p=2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(c_in, c_out, k, padding=p), nn.BatchNorm1d(c_out), nn.GELU(),
            nn.Conv1d(c_out, c_out, k, padding=p), nn.BatchNorm1d(c_out), nn.GELU(),
        )
    def forward(self, x): return self.block(x)


class SoftStripRenderer(nn.Module):
    def __init__(self, k=40.0):
        super().__init__()
        self.k = k
        xs = torch.arange(GRID_NX).float() * PIXEL_MM
        self.register_buffer("x", xs[None, :])

    def forward(self, x_left: torch.Tensor, x_length: torch.Tensor):
        x_right = x_left + x_length
        return torch.sigmoid(self.k * (self.x - x_left)) * torch.sigmoid(self.k * (x_right - self.x))


class XOnlyBoundaryNet(nn.Module):
    """
    V7.5 uses two high-frequency edge probabilities. Pass the V1 route explicitly;
    omitting route uses the same 0.5 threshold by default.
    """
    ROUTE_CENTER = 0
    ROUTE_LEFT = 1
    ROUTE_RIGHT = 2

    def __init__(self, field_freqs: np.ndarray, field_profiles: np.ndarray, position_mode="regional"):
        super().__init__()
        self.n_field_freq = max(1, int(len(field_freqs)))
        if field_profiles.shape[0] != 2 * self.n_field_freq:
            raise ValueError(f"field_profiles shape {field_profiles.shape} inconsistent with F={self.n_field_freq}")
        self.register_buffer("field_profiles", torch.tensor(field_profiles, dtype=torch.float32))

        self.enc1 = ConvBlock1D(6, 32)
        self.pool1 = nn.MaxPool1d(2)
        self.enc2 = ConvBlock1D(32, 64)
        self.pool2 = nn.MaxPool1d(2)
        self.enc3 = ConvBlock1D(64, 128)
        self.pool3 = nn.AdaptiveAvgPool1d(16)

        # The two independent high-frequency edge probabilities are
        # still available as explicit spatial features, but ROUTING is now the
        # core hard physical use of LDA.
        self.fc = nn.Sequential(
            nn.Linear(128 * 16 + 2, 256), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(256, 128), nn.GELU(),
        )

        self.position_mode = position_mode
        if position_mode == "shared":
            # Exact V7.4 head for ablations.
            self.param_head = nn.Sequential(nn.Linear(128,64), nn.GELU(), nn.Linear(64,4))
        elif position_mode == "regional":
            def regression_head():
                return nn.Sequential(nn.Linear(128,64), nn.GELU(), nn.Linear(64,1))
            self.param_head = nn.ModuleDict({
                "length": regression_head(),
                "center": regression_head(),
                "left": regression_head(),
                "right": regression_head(),
            })
        else:
            raise ValueError(position_mode)
        self.mask_head = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, GRID_NX))

        self.field_attn_e = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, self.n_field_freq))
        self.field_attn_h = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, self.n_field_freq))
        self.field_gamma = nn.Sequential(nn.Linear(128, 32), nn.GELU(), nn.Linear(32, 1))
        self.fusion_gate = nn.Sequential(nn.Linear(128, 32), nn.GELU(), nn.Linear(32, 1))

        # Neural route correction head: trained to predict the true 3-class route
        # from the latent features for auxiliary supervision only.
        self.neural_route_head = nn.Sequential(
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(0.10),
            nn.Linear(64, 3),
        )

        self.renderer = SoftStripRenderer(k=40.0)
        left_bias = np.zeros((GRID_NX,), np.float32); left_bias[:3] = 1.0
        right_bias = np.zeros((GRID_NX,), np.float32); right_bias[-3:] = 1.0
        self.register_buffer("left_bias", torch.tensor(left_bias)[None, :])
        self.register_buffer("right_bias", torch.tensor(right_bias)[None, :])

    def decode_region(self, x_length, u_x, route_id):
        rid = route_id.long()
        lm = (rid == self.ROUTE_LEFT).to(x_length.dtype)
        cm = (rid == self.ROUTE_CENTER).to(x_length.dtype)
        rm = (rid == self.ROUTE_RIGHT).to(x_length.dtype)

        # LEFT: x_left in [0, 0.2]
        x_left_left = 0.2 * u_x

        # CENTER: x_left in [0.2, 2.3 - length]
        cmin = torch.full_like(x_length, 0.2)
        cmax = torch.maximum(cmin, torch.full_like(x_length, 2.3) - x_length)
        x_left_center = cmin + (cmax - cmin) * u_x

        # RIGHT: x_right in [2.3, 2.5]
        x_right_right = 2.3 + 0.2 * u_x
        x_left_right = x_right_right - x_length

        x_left = lm * x_left_left + cm * x_left_center + rm * x_left_right
        legal_span = (X_MAX_MM - x_length).clamp(min=0.0)
        x_left = torch.minimum(torch.maximum(x_left, torch.zeros_like(x_left)), legal_span)
        x_right = x_left + x_length
        return x_left, x_right

    def forward(self, feat, left_p, right_p, route=None, threshold=0.5):
        left_p,right_p=left_p.reshape(-1,1),right_p.reshape(-1,1)
        prior=torch.cat([left_p,right_p],dim=1)
        if route is None:
            peak,edge=prior.max(1)
            route=torch.where(peak>=threshold,edge+1,0)
        x = self.pool1(self.enc1(feat))
        x = self.pool2(self.enc2(x))
        x = self.pool3(self.enc3(x)).flatten(1)
        z = self.fc(torch.cat([x, prior], dim=1))

        route_id = route.reshape(-1,1).long()
        if self.position_mode == "regional":
            raw_len = self.param_head["length"](z)
            # Route IDs 0,1,2 correspond to CENTER, LEFT, RIGHT.
            positions = torch.cat([self.param_head[k](z) for k in ("center","left","right")], dim=1)
            raw_u = positions.gather(1,route_id)
        else:
            raw = self.param_head(z)
            raw_len, raw_u = raw[:, 0:1], raw[:, 1:2]
        x_length = MIN_X_LENGTH_MM + (MAX_X_LENGTH_MM - MIN_X_LENGTH_MM) * torch.sigmoid(raw_len)
        u_x = torch.sigmoid(raw_u)

        lda_route_id = route_id
        # CENTER support is a diagnostic score, not a calibrated third probability.
        support=torch.cat([1-prior.max(1,keepdim=True).values,prior],dim=1)
        route_conf=support.gather(1,route_id)
        route_conflict=(left_p>=threshold)&(right_p>=threshold)
        neural_logits = self.neural_route_head(z)  # auxiliary supervision only
        x0, x_right = self.decode_region(x_length, u_x, route_id)

        param_profile = self.renderer(x0, x_length)
        snap_len = ste_round_to_grid(x_length, 0.1).clamp(MIN_X_LENGTH_MM, MAX_X_LENGTH_MM)
        snap_x0 = ste_round_to_grid(x0, 0.1)
        snap_x0 = torch.minimum(torch.maximum(snap_x0, torch.zeros_like(snap_x0)), (X_MAX_MM - snap_len).clamp(min=0.0))
        snap_profile = self.renderer(snap_x0, snap_len)

        # Preserve the mixed fixed-y direct mask / field branch.
        direct_logits = self.mask_head(z)
        Ff = self.n_field_freq
        e_stack = self.field_profiles[:Ff]
        h_stack = self.field_profiles[Ff:]
        ae = torch.softmax(self.field_attn_e(z), dim=1)
        ah = torch.softmax(self.field_attn_h(z), dim=1)
        eprof = (ae[:, :, None] * e_stack[None, :, :]).sum(dim=1)
        hprof = (ah[:, :, None] * h_stack[None, :, :]).sum(dim=1)
        field_prof = eprof + hprof
        gamma = self.field_gamma(z)

        # Keep the old profile-level LDA edge bias as part of mixed fixed-y.
        # The geometry itself is now controlled by the hard LDA router above.
        lda_bias = 2.0 * left_p * self.left_bias + 2.0 * right_p * self.right_bias
        direct_prob = torch.sigmoid(direct_logits + gamma * field_prof + lda_bias)
        mix = torch.sigmoid(self.fusion_gate(z))
        final_profile = mix * direct_prob + (1.0 - mix) * param_profile

        return {
            "latent": z,
            "x_left": x0,
            "x_right": x_right,
            "x_length": x_length,
            "u_x": u_x,
            "route_id": route_id,
            "lda_route_id": lda_route_id,
            "neural_route_logits": neural_logits,
            "route_confidence": route_conf,
            "route_conflict": route_conflict,
            "snap_x_left": snap_x0,
            "snap_x_length": snap_len,
            "param_profile": param_profile,
            "snap_profile": snap_profile,
            "direct_prob": direct_prob,
            "final_profile": final_profile,
            "attn_e": ae,
            "attn_h": ah,
        }


def partial_warm_start(model: nn.Module, path: Optional[str]):
    """Only load an explicitly selected, trusted checkpoint."""
    if not path or path.strip().lower() in {"none", "null", "auto"}:
        print("[V7.5] Training from scratch. Automatic checkpoint lookup disabled.")
        return None
    resolved = Path(path).expanduser().resolve(strict=True)
    print(f"[WARM START] using: {resolved}")
    ckpt = torch.load(resolved, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state", ckpt) if isinstance(ckpt, dict) else ckpt
    own = model.state_dict()
    kept = {}
    skipped = []
    for k, v in state.items():
        if k in own and tuple(own[k].shape) == tuple(v.shape):
            kept[k] = v
        else:
            skipped.append(k)
    if not kept: raise ValueError("No compatible checkpoint tensors")
    msg = model.load_state_dict(kept, strict=False)
    print(f"[WARM START] loaded compatible tensors={len(kept)}, skipped={len(skipped)}")
    print(f"[WARM START] missing after partial load={len(msg.missing_keys)}")



    return str(resolved)


def true_route_and_u_target(gt_l, gt_r, gt_len):
    """V3.5-compatible true region and normalized within-region coordinate."""
    left = gt_l <= 0.2 + 1e-6
    right = (~left) & (gt_r >= 2.3 - 1e-6)
    route = torch.full_like(gt_l, XOnlyBoundaryNet.ROUTE_CENTER, dtype=torch.long)
    route = torch.where(left, torch.full_like(route, XOnlyBoundaryNet.ROUTE_LEFT), route)
    route = torch.where(right, torch.full_like(route, XOnlyBoundaryNet.ROUTE_RIGHT), route)

    u_left = (gt_l / 0.2).clamp(0.0, 1.0)
    denom = (2.3 - gt_len - 0.2).clamp(min=1e-6)
    u_center = ((gt_l - 0.2) / denom).clamp(0.0, 1.0)
    u_right = ((gt_r - 2.3) / 0.2).clamp(0.0, 1.0)

    lm = (route == XOnlyBoundaryNet.ROUTE_LEFT).to(gt_l.dtype)
    cm = (route == XOnlyBoundaryNet.ROUTE_CENTER).to(gt_l.dtype)
    rm = (route == XOnlyBoundaryNet.ROUTE_RIGHT).to(gt_l.dtype)
    u = lm * u_left + cm * u_center + rm * u_right
    return route, u


def route_name(route_id: int) -> str:
    return {0: "CENTER", 1: "LEFT", 2: "RIGHT"}.get(int(route_id), "UNKNOWN")


# ============================================================
# Loss
# ============================================================
def boundary_weighted_bce_1d(pred, target, boundary_weight=0.5):
    pred = pred.clamp(1e-5, 1.0 - 1e-5)
    loss = F.binary_cross_entropy(pred, target, reduction="none")
    # Emphasize columns adjacent to occupancy transitions.
    left_shift = F.pad(target[:, :-1], (1, 0), value=0.0)
    right_shift = F.pad(target[:, 1:], (0, 1), value=0.0)
    ring = ((target != left_shift) | (target != right_shift)).float()
    weights = torch.ones_like(target) + boundary_weight * ring
    return (loss * weights).mean()


def asymmetric_length_loss(pred, gt, under_weight=1.3, over_weight=0.9):
    diff = pred - gt
    w = torch.where(diff < 0, torch.full_like(diff, under_weight), torch.full_like(diff, over_weight))
    # End-of-range lengths sit near sigmoid saturation and need stronger
    # supervision. Use a wider band (±0.15 mm from each boundary) so that
    # 0.6 mm and 0.9 mm widths also receive the boost.
    edge_len = ((gt <= MIN_X_LENGTH_MM + 0.15) | (gt >= MAX_X_LENGTH_MM - 0.15)).float()
    w = w * (1.0 + 0.8 * edge_len)
    return (w * smooth_l1_custom(diff)).mean()


def compute_loss(batch, out, args):
    gt_profile = batch["profile"]
    gt_l = batch["x_left"]
    gt_r = batch["x_right"]
    gt_len = batch["x_length"]

    l_bce = boundary_weighted_bce_1d(out["final_profile"], gt_profile, args.boundary_weight)
    l_dice = dice_loss_1d(out["final_profile"], gt_profile)
    l_len = asymmetric_length_loss(out["x_length"], gt_len, args.length_under_weight, args.length_over_weight)
    # x_left/x_right supervision lives ONLY in l_edges below; the previous
    # extra l_x0 term double-supervised x_left with a different smooth-L1 beta
    # and pulled the two gradients apart.
    l_param = args.length_param_weight * l_len

    l_edges = 0.5 * (
        smooth_l1_custom(out["x_left"] - gt_l).mean() +
        smooth_l1_custom(out["x_right"] - gt_r).mean()
    )

    # Direct supervision for the single within-region coordinate u_x.
    # For narrow strips (<=0.65 mm) the u_x error dominates boundary MAE,
    # so we double the weight on those samples.
    _, u_target = true_route_and_u_target(gt_l, gt_r, gt_len)
    u_diff = smooth_l1_custom(out["u_x"] - u_target)
    narrow_mask = (gt_len <= 0.65).float()
    u_weight = 1.0 + narrow_mask  # 2x for narrow, 1x otherwise
    l_region_u = (u_diff * u_weight).mean()

    # Neural route head classification loss against the true route label.
    true_route_cls, _ = true_route_and_u_target(gt_l, gt_r, gt_len)
    l_neural_route = F.cross_entropy(out["neural_route_logits"], true_route_cls.squeeze(1), label_smoothing=args.label_smoothing)

    # snap_mask supervision is downweighted: its raw BCE+dice value (~2.1)
    # was dominating the total loss at w=0.08, conflicting with the continuous
    # param_head gradients. Halving it restores balance.
    l_snap_param = soft_snap_loss(out["x_length"], 0.1) + soft_snap_loss(out["x_left"], 0.1)
    l_snap_mask = boundary_weighted_bce_1d(out["snap_profile"], gt_profile, args.boundary_weight) + dice_loss_1d(out["snap_profile"], gt_profile)

    edge_mask = edge_samples(gt_l, gt_r).float()
    l_edge_anchor = ((torch.abs(out["x_left"] - gt_l) * edge_mask).sum() / edge_mask.sum().clamp(min=1.0))

    parts = dict(bce=l_bce, dice=l_dice, param=l_param, edges=l_edges,
                 region_u=l_region_u, edge_anchor=l_edge_anchor,
                 snap_param=l_snap_param, snap_mask=l_snap_mask, neural_route=l_neural_route)
    total = weighted_loss(parts, args)
    return total, {k: float(v.detach()) for k, v in parts.items()}


def weighted_loss(parts, args):
    return (args.w_mask_bce * parts["bce"] + args.w_mask_dice * parts["dice"]
            + args.w_param * parts["param"] + args.w_boundary * parts["edges"]
            + args.w_region_u * parts["region_u"] + args.w_edge_anchor * parts["edge_anchor"]
            + args.w_snap_param * parts["snap_param"] + args.w_snap_mask * parts["snap_mask"]
            + args.w_neural_route * parts["neural_route"])


def edge_samples(left, right):
    return (left <= 0.2 + 1e-6) | (right >= 2.3 - 1e-6)


def loss_record(batch, detail):
    left, right = batch["x_left"], batch["x_right"]
    return len(left), int(edge_samples(left, right).sum()), detail


def epoch_losses(records, args):
    # Each raw component uses its own denominator, even for a short last batch.
    sums, counts = defaultdict(float), Counter()
    for size, edges, detail in records:
        for key, value in detail.items():
            count = edges if key == "edge_anchor" else size
            sums[key] += count * value
            counts[key] += count
    parts = {k: v / max(1, counts[k]) for k, v in sums.items()}
    return {"loss": weighted_loss(parts, args), **parts}


# ============================================================
# Evaluation. Keep ref_* column names for compatibility with previous runs.
def round_boundaries(left: float, right: float):
    return round(left, 1), round(right, 1)


@torch.no_grad()
def evaluate(model, loader, args):
    model.eval()
    rows, losses = [], []
    for batch in loader:
        gpu = {k: (v.to(DEVICE) if torch.is_tensor(v) else v) for k, v in batch.items()}
        # Inference uses the fused route without ground truth.
        out = model(gpu["feat"], gpu["left_p"], gpu["right_p"], gpu["route"], args.edge_threshold)
        _, detail = compute_loss(gpu, out, args)
        losses.append(loss_record(batch, detail))

        raw_l = out["x_left"].cpu().numpy()[:, 0]
        raw_r = out["x_right"].cpu().numpy()[:, 0]
        lp,rp = batch["left_p"].numpy().ravel(),batch["right_p"].numpy().ravel()
        lda_route = out["lda_route_id"].cpu().numpy()[:, 0]
        final_route = out["route_id"].cpu().numpy()[:, 0]
        neural_pred = out["neural_route_logits"].cpu().numpy().argmax(axis=1)
        route_conf = out["route_confidence"].cpu().numpy()[:, 0]
        route_conflict = out["route_conflict"].cpu().numpy()[:, 0]
        ux = out["u_x"].cpu().numpy()[:, 0]

        true_route_t, true_u_t = true_route_and_u_target(
            batch["x_left"], batch["x_right"], batch["x_length"]
        )
        true_route = true_route_t.numpy()[:, 0]
        true_u = true_u_t.numpy()[:, 0]

        for i in range(len(raw_l)):
            tl = float(batch["x_left"][i, 0]); tr = float(batch["x_right"][i, 0])
            rl = float(raw_l[i]); rr = float(raw_r[i])
            fl, fr = round_boundaries(rl, rr)
            m_raw = interval_metrics(rl, rr, tl, tr)
            m_ref = interval_metrics(fl, fr, tl, tr)
            row = {
                "sample_id": batch["sample_id"][i],
                "source_name": batch["source_name"][i],
                "geometry_type": batch["geometry_type"][i],
                "true_height_mm": float(batch["true_height_mm"][i, 0]),
                "dy_mm": float(batch["dy_mm"][i, 0]),
                "true_x_left_mm": tl,
                "true_x_right_mm": tr,
                "true_x_length_mm": tr - tl,
                "raw_x_left_mm": rl,
                "raw_x_right_mm": rr,
                "ref_x_left_mm": fl,
                "ref_x_right_mm": fr,
                "left_p": float(lp[i]), "right_p": float(rp[i]),
                "left_margin": float(batch["margins"][i,0]),
                "right_margin": float(batch["margins"][i,1]),
                "left_lda_prob": float(lp[i]),
                "right_lda_prob": float(rp[i]),
                "true_route_id": int(true_route[i]),
                "true_route": route_name(true_route[i]),
                "lda_route_id": int(lda_route[i]),
                "lda_route": route_name(lda_route[i]),
                "neural_route_id": int(neural_pred[i]),
                "neural_route": route_name(neural_pred[i]),
                "final_route_id": int(final_route[i]),
                "final_route": route_name(final_route[i]),
                "route_correct": float(int(true_route[i]) == int(final_route[i])),
                "route_confidence": float(route_conf[i]),
                "route_conflict": float(route_conflict[i]),
                "pred_u_x": float(ux[i]),
                "true_u_x": float(true_u[i]),
                "u_abs_error": float(abs(ux[i] - true_u[i])),
            }
            for k, v in m_raw.items(): row[f"raw_{k}"] = v
            for k, v in m_ref.items(): row[f"ref_{k}"] = v
            rows.append(row)

    df = pd.DataFrame(rows)
    metrics = {**epoch_losses(losses, args), "n": int(len(df))}
    for pref in ["raw", "ref"]:
        for k in ["x_iou", "left_abs", "right_abs", "boundary_abs", "center_abs", "length_abs", "left_le_0p1", "right_le_0p1", "both_le_0p1", "both_exact"]:
            metrics[f"{pref}_{k}"] = float(df[f"{pref}_{k}"].mean())
    metrics["lda_route_acc"] = float((df["lda_route_id"] == df["true_route_id"]).mean())
    metrics["neural_route_acc"] = float((df["neural_route_id"] == df["true_route_id"]).mean())
    metrics["final_route_acc"] = float((df["final_route_id"] == df["true_route_id"]).mean())
    metrics["u_abs_error"] = float(df["u_abs_error"].mean())
    metrics["route_confidence_mean"] = float(df["route_confidence"].mean())
    metrics["route_conflict_rate"] = float(df["route_conflict"].mean())
    for rid, nm in [(0, "center"), (1, "left"), (2, "right")]:
        z = df[df["true_route_id"] == rid]
        metrics[f"lda_route_acc_{nm}"] = float((z["lda_route_id"] == z["true_route_id"]).mean()) if len(z) else float("nan")
    return metrics, df


def selection_score(m: dict):
    # Raise both_le_0p1 weight from 0.20 to 0.50 so the checkpoint selected
    # by early stopping is the one with the best discrete accuracy, not just
    # the smallest continuous boundary MAE.  This matches the user's evaluation
    # priority.
    return (
        m["ref_x_iou"]
        - 0.80 * m["ref_boundary_abs"]
        - 0.15 * m["ref_center_abs"]
        - 0.10 * m["ref_length_abs"]
        + 0.50 * m["ref_both_le_0p1"]
    )


def summarize_predictions(df: pd.DataFrame, out_dir: Path):
    keys = ["source_name", "geometry_type", "true_x_length_mm"]
    summary = (
        df.groupby(keys, as_index=False)
        .agg(
            n=("sample_id", "size"),
            left_mae_mm=("ref_left_abs", "mean"),
            right_mae_mm=("ref_right_abs", "mean"),
            boundary_mae_mm=("ref_boundary_abs", "mean"),
            center_mae_mm=("ref_center_abs", "mean"),
            length_mae_mm=("ref_length_abs", "mean"),
            x_iou=("ref_x_iou", "mean"),
            both_edges_le_0p1=("ref_both_le_0p1", "mean"),
            raw_boundary_mae_mm=("raw_boundary_abs", "mean"),
        )
        .sort_values(["true_x_length_mm", "source_name"])
    )
    summary.to_csv(out_dir / "02_validation_source_width_summary.csv", index=False, encoding="utf-8-sig")

    by_x = (
        df.groupby(["true_x_left_mm", "true_x_right_mm"], as_index=False)
        .agg(
            n=("sample_id", "size"),
            left_mae_mm=("ref_left_abs", "mean"),
            right_mae_mm=("ref_right_abs", "mean"),
            boundary_mae_mm=("ref_boundary_abs", "mean"),
            x_iou=("ref_x_iou", "mean"),
            both_edges_le_0p1=("ref_both_le_0p1", "mean"),
        )
    )
    by_x.to_csv(out_dir / "03_validation_by_xinterval.csv", index=False, encoding="utf-8-sig")

    # y-invariance: same source + same true x interval, prediction variation across dy
    inv = (
        df.groupby(["source_name", "true_x_left_mm", "true_x_right_mm"], as_index=False)
        .agg(
            n_y=("sample_id", "size"),
            pred_left_std_y=("ref_x_left_mm", "std"),
            pred_right_std_y=("ref_x_right_mm", "std"),
            boundary_mae_mm=("ref_boundary_abs", "mean"),
        )
    )
    inv.to_csv(out_dir / "04_validation_y_invariance.csv", index=False, encoding="utf-8-sig")

    route_summary = (
        df.groupby(["true_route", "lda_route"], as_index=False)
        .agg(n=("sample_id", "size"), boundary_mae_mm=("ref_boundary_abs", "mean"), center_mae_mm=("ref_center_abs", "mean"))
        .sort_values(["true_route", "lda_route"])
    )
    route_summary.to_csv(out_dir / "05_lda_route_summary.csv", index=False, encoding="utf-8-sig")

    # plots
    plot_dir = out_dir / "plots"; plot_dir.mkdir(exist_ok=True)
    for true_col, pred_col, fname, title in [
        ("true_x_left_mm", "ref_x_left_mm", "true_vs_pred_left.png", "x-left"),
        ("true_x_right_mm", "ref_x_right_mm", "true_vs_pred_right.png", "x-right"),
    ]:
        fig, ax = plt.subplots(figsize=(5.5, 5.2))
        ax.scatter(df[true_col], df[pred_col], alpha=0.65)
        ax.plot([0, X_MAX_MM], [0, X_MAX_MM], linestyle="--")
        ax.set_xlabel("True (mm)"); ax.set_ylabel("Predicted (mm)"); ax.set_title(title)
        ax.grid(alpha=0.25); fig.tight_layout(); fig.savefig(plot_dir / fname, dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.0, 4.8))
    tmp = df.groupby("true_x_length_mm", as_index=False)["ref_boundary_abs"].mean()
    ax.plot(tmp["true_x_length_mm"], tmp["ref_boundary_abs"], marker="o")
    ax.set_xlabel("True x length (mm)"); ax.set_ylabel("Boundary MAE (mm)"); ax.set_title("Boundary MAE vs x length")
    ax.grid(alpha=0.25); fig.tight_layout(); fig.savefig(plot_dir / "boundary_mae_vs_length.png", dpi=180); plt.close(fig)


def export_geometry_and_boundary_visualizations(df: pd.DataFrame, out_dir: Path, max_samples: int = 0):
    """
    Strong-contrast validation visualization inspired by the old 2D
    unit_field_attention workflow:

      RED    = ground-truth geometry
      GREEN  = predicted x strip
      YELLOW = overlap between GT and prediction
      BLACK  = background

    Because the present task is x-only / fixed-y, prediction is visualized as
    a full-height vertical strip over y=0..1.2 mm, while GT keeps its actual
    rectangle/square dy and height.
    """
    vis_dir = out_dir / "visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)
    sample_dir = vis_dir / "sample_pngs"
    sample_dir.mkdir(parents=True, exist_ok=True)

    if max_samples and max_samples > 0:
        df_plot = df.head(int(max_samples)).copy()
    else:
        df_plot = df.copy()

    # Strong colors matching the original overlay semantics.
    GT_RED = "#E53935"
    PRED_GREEN = "#00A651"
    OVERLAP_YELLOW = "#FFD600"
    WINDOW_GRAY = "#444444"

    def _setup_window(ax, title: str):
        ax.add_patch(Rectangle((0.0, 0.0), X_MAX_MM, FIXED_Y_MM,
                               fill=False, edgecolor=WINDOW_GRAY, linewidth=1.6))
        ax.set_xlim(-0.05, X_MAX_MM + 0.05)
        ax.set_ylim(-0.05, FIXED_Y_MM + 0.05)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('x (mm)')
        ax.set_ylabel('y (mm)')
        ax.set_title(title)
        ax.set_xticks(np.arange(0.0, X_MAX_MM + 1e-9, 0.5))
        ax.set_yticks(np.arange(0.0, FIXED_Y_MM + 1e-9, 0.2))
        ax.grid(alpha=0.18)

    def _plot_distribution(sub_df: pd.DataFrame, out_png: Path, title: str):
        fig, ax = plt.subplots(figsize=(8.4, 4.8))
        _setup_window(ax, title)
        for _, r in sub_df.iterrows():
            x0 = float(r['true_x_left_mm'])
            y0 = float(r['dy_mm'])
            w = float(r['true_x_length_mm'])
            h = float(r['true_height_mm'])
            ax.add_patch(Rectangle((x0, y0), w, h,
                                   facecolor=GT_RED, edgecolor=GT_RED,
                                   alpha=0.16, linewidth=1.0))
            # Rounded predicted boundaries for a compact overview.
            ax.plot([float(r['ref_x_left_mm'])] * 2, [0.0, FIXED_Y_MM],
                    color=PRED_GREEN, alpha=0.14, linewidth=0.9)
            ax.plot([float(r['ref_x_right_mm'])] * 2, [0.0, FIXED_Y_MM],
                    color=PRED_GREEN, alpha=0.14, linewidth=0.9)
        ax.text(0.02, 0.98, 'RED=true geometry   GREEN=predicted x boundaries',
                transform=ax.transAxes, va='top', ha='left', fontsize=9,
                bbox=dict(facecolor='white', alpha=0.80, edgecolor='none'))
        fig.tight_layout()
        fig.savefig(out_png, dpi=200)
        plt.close(fig)

    _plot_distribution(df_plot, vis_dir / 'validation_geometry_distribution_all.png',
                       'Validation geometry + predicted x-boundaries (all)')
    rect_df = df_plot[df_plot['geometry_type'].astype(str).str.lower() == 'rectangle'].copy()
    sq_df = df_plot[df_plot['geometry_type'].astype(str).str.lower() == 'square'].copy()
    if len(rect_df):
        _plot_distribution(rect_df, vis_dir / 'validation_geometry_distribution_rectangles.png',
                           'Validation rectangles + predicted x-boundaries')
    if len(sq_df):
        _plot_distribution(sq_df, vis_dir / 'validation_geometry_distribution_squares.png',
                           'Validation squares + predicted x-boundaries')

    def _overlay_image(r, pred_left: float, pred_right: float, nx: int = 501, ny: int = 241):
        xs = np.linspace(0.0, X_MAX_MM, nx)
        ys = np.linspace(0.0, FIXED_Y_MM, ny)
        X, Y = np.meshgrid(xs, ys)
        gt = (
            (X >= float(r['true_x_left_mm'])) &
            (X <= float(r['true_x_right_mm'])) &
            (Y >= float(r['dy_mm'])) &
            (Y <= float(r['dy_mm']) + float(r['true_height_mm']))
        )
        pred = (X >= pred_left) & (X <= pred_right)
        rgb = np.zeros((ny, nx, 3), dtype=np.float32)
        # Exact original semantics: GT -> red channel, prediction -> green channel.
        # Overlap therefore becomes yellow.
        rgb[..., 0] = gt.astype(np.float32)
        rgb[..., 1] = pred.astype(np.float32)
        return rgb

    def _draw_geometry_panel(ax, r):
        _setup_window(ax, 'Geometry + boundaries')
        x0 = float(r['true_x_left_mm'])
        y0 = float(r['dy_mm'])
        w = float(r['true_x_length_mm'])
        h = float(r['true_height_mm'])
        ax.add_patch(Rectangle((x0, y0), w, h,
                               facecolor=GT_RED, edgecolor=GT_RED,
                               alpha=0.30, linewidth=2.2))
        # True x boundaries: red solid.
        ax.plot([x0, x0], [0.0, FIXED_Y_MM], color=GT_RED, linewidth=2.0)
        ax.plot([x0 + w, x0 + w], [0.0, FIXED_Y_MM], color=GT_RED, linewidth=2.0)
        # Raw prediction: green dashed.
        ax.plot([float(r['raw_x_left_mm'])] * 2, [0.0, FIXED_Y_MM],
                color=PRED_GREEN, linestyle='--', linewidth=2.0)
        ax.plot([float(r['raw_x_right_mm'])] * 2, [0.0, FIXED_Y_MM],
                color=PRED_GREEN, linestyle='--', linewidth=2.0)
        # Rounded prediction: yellow dash-dot, only as secondary boundary display.
        ax.plot([float(r['ref_x_left_mm'])] * 2, [0.0, FIXED_Y_MM],
                color=OVERLAP_YELLOW, linestyle='-.', linewidth=2.2)
        ax.plot([float(r['ref_x_right_mm'])] * 2, [0.0, FIXED_Y_MM],
                color=OVERLAP_YELLOW, linestyle='-.', linewidth=2.2)
        ax.text(0.02, 0.98,
                'RED=true rectangle\nGREEN dashed=raw boundary\nYELLOW dash-dot=rounded boundary',
                transform=ax.transAxes, va='top', ha='left', fontsize=8.5,
                bbox=dict(facecolor='white', alpha=0.82, edgecolor='none'))

    def _draw_overlay_panel(ax, r, pred_left: float, pred_right: float, title: str):
        rgb = _overlay_image(r, pred_left, pred_right)
        ax.imshow(rgb, origin='lower', extent=[0.0, X_MAX_MM, 0.0, FIXED_Y_MM],
                  interpolation='nearest', aspect='equal')
        ax.add_patch(Rectangle((0.0, 0.0), X_MAX_MM, FIXED_Y_MM,
                               fill=False, edgecolor='white', linewidth=1.2))
        ax.set_xlim(0.0, X_MAX_MM)
        ax.set_ylim(0.0, FIXED_Y_MM)
        ax.set_xlabel('x (mm)')
        ax.set_ylabel('y (mm)')
        ax.set_title(title)
        ax.set_xticks(np.arange(0.0, X_MAX_MM + 1e-9, 0.5))
        ax.set_yticks(np.arange(0.0, FIXED_Y_MM + 1e-9, 0.2))
        # Exact boundary markers on top of overlay.
        ax.plot([float(r['true_x_left_mm'])] * 2, [0.0, FIXED_Y_MM], color='white', linewidth=1.0, alpha=0.85)
        ax.plot([float(r['true_x_right_mm'])] * 2, [0.0, FIXED_Y_MM], color='white', linewidth=1.0, alpha=0.85)
        ax.plot([pred_left] * 2, [0.0, FIXED_Y_MM], color=PRED_GREEN, linestyle='--', linewidth=1.8)
        ax.plot([pred_right] * 2, [0.0, FIXED_Y_MM], color=PRED_GREEN, linestyle='--', linewidth=1.8)
        ax.text(0.02, 0.98, 'RED=GT  GREEN=Pred  YELLOW=Overlap',
                transform=ax.transAxes, color='white', va='top', ha='left', fontsize=8.5,
                bbox=dict(facecolor='black', alpha=0.55, edgecolor='none'))

    def _draw_sample_figure(r, page_num: int):
        fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.6))
        _draw_geometry_panel(axes[0], r)
        _draw_overlay_panel(axes[1], r, float(r['raw_x_left_mm']), float(r['raw_x_right_mm']), 'RAW x-range overlay')
        _draw_overlay_panel(axes[2], r, float(r['ref_x_left_mm']), float(r['ref_x_right_mm']), 'ROUNDED x-range overlay')

        fig.suptitle(
            f"[{page_num:03d}] {r['sample_id']} | {r['source_name']} | "
            f"true route={r['true_route']} -> LDA={r['lda_route']} | final={r['final_route']} correct={int(float(r['route_correct']))}",
            fontsize=11
        )
        info = (
            f"GT x=({float(r['true_x_left_mm']):.3f}, {float(r['true_x_right_mm']):.3f}) mm | "
            f"dy={float(r['dy_mm']):.2f}, h={float(r['true_height_mm']):.2f} mm   ||   "
            f"RAW x=({float(r['raw_x_left_mm']):.3f}, {float(r['raw_x_right_mm']):.3f}), "
            f"BMAE={float(r['raw_boundary_abs']):.4f}, xIoU={float(r['raw_x_iou']):.4f}   ||   "
            f"ROUNDED x=({float(r['ref_x_left_mm']):.3f}, {float(r['ref_x_right_mm']):.3f}), "
            f"BMAE={float(r['ref_boundary_abs']):.4f}, xIoU={float(r['ref_x_iou']):.4f}\n"
            f"LDA pLeft={float(r['left_lda_prob']):.4f}, pRight={float(r['right_lda_prob']):.4f}, "
            f"u={float(r['pred_u_x']):.4f}, u_error={float(r['u_abs_error']):.4f}"
        )
        fig.text(0.5, 0.015, info, ha='center', va='bottom', fontsize=9)
        fig.tight_layout(rect=[0.0, 0.075, 1.0, 0.93])
        return fig

    ordered = df_plot.sort_values(['source_name', 'true_x_left_mm', 'dy_mm', 'true_height_mm', 'sample_id']).reset_index(drop=True)

    # PDF export removed: PNG-only output for faster review


    index_rows = []
    for i, (_, r) in enumerate(ordered.iterrows(), start=1):
        fig = _draw_sample_figure(r, i)
        png_name = f"{i:03d}_{r['sample_id']}.png"
        fig.savefig(sample_dir / png_name, dpi=190, bbox_inches='tight')
        plt.close(fig)
        index_rows.append({
            'page_num': i,
            'sample_id': r['sample_id'],
            'source_name': r['source_name'],
            'geometry_type': r['geometry_type'],
            'dy_mm': r['dy_mm'],
            'true_height_mm': r['true_height_mm'],
            'true_x_left_mm': r['true_x_left_mm'],
            'true_x_right_mm': r['true_x_right_mm'],
            'raw_x_left_mm': r['raw_x_left_mm'],
            'raw_x_right_mm': r['raw_x_right_mm'],
            'ref_x_left_mm': r['ref_x_left_mm'],
            'ref_x_right_mm': r['ref_x_right_mm'],
            'raw_boundary_abs_mm': r['raw_boundary_abs'],
            'ref_boundary_abs_mm': r['ref_boundary_abs'],
            'true_route': r['true_route'],
            'lda_route': r['lda_route'],
            'route_correct': r['route_correct'],
            'png_file': png_name,
        })
    pd.DataFrame(index_rows).to_csv(vis_dir / 'validation_plot_index.csv', index=False, encoding='utf-8-sig')


# ============================================================
# Training
# ============================================================
def train_one_epoch(model, loader, optimizer, args):
    model.train(); logs = []
    for batch in loader:
        gpu = {k: (v.to(DEVICE) if torch.is_tensor(v) else v) for k, v in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        # Teacher routing only selects a head and its geometry during training.
        # Both feature and mask branches always receive held-out LDA probabilities.
        train_route = gpu["route"]
        if args.train_route == "true":
            train_route, _ = true_route_and_u_target(gpu["x_left"],gpu["x_right"],gpu["x_length"])
        out = model(gpu["feat"], gpu["left_p"], gpu["right_p"], train_route, args.edge_threshold)
        loss, detail = compute_loss(gpu, out, args)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        logs.append(loss_record(batch, detail))
    return epoch_losses(logs, args)


def save_checkpoint(path, model, feat_mean, feat_std, metrics, args, field_freqs):
    torch.save({
        "version": "7.5",
        "model_state": model.state_dict(),
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "metrics": metrics,
        "args": vars(args),
        "field_freqs": [float(x) for x in field_freqs],
        "position_mode": args.position_mode,
        "architecture_version": "mixed-fixed-y-original-lda-v7.5",
        "task": "x_left/x_right; mixed fixed-y features + V1 high-frequency router",
    }, path)


def run_training(train_samples, valid_samples, field_freqs, field_profiles, lda, feat_mean, feat_std, args, out_dir):
    train_ds = XOnlyDataset(train_samples, feat_mean, feat_std, lda[0])
    valid_ds = XOnlyDataset(valid_samples, feat_mean, feat_std, lda[1])

    if args.source_balance:
        sampler = source_balanced_sampler(train_samples)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0)
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = XOnlyBoundaryNet(field_freqs, field_profiles, args.position_mode).to(DEVICE)
    args.loaded_checkpoint = None
    
    # Differential LR: preserve the strong mixed fixed-y spectral encoder while
    # allowing the unified regional position head to adapt faster.
    encoder_params = list(model.enc1.parameters()) + list(model.enc2.parameters()) + list(model.enc3.parameters())
    head_params = list(model.param_head.parameters())
    other_ids = {id(p) for p in encoder_params + head_params}
    other_params = [p for p in model.parameters() if id(p) not in other_ids]
    optimizer = torch.optim.AdamW([
        {"params": encoder_params, "lr": args.encoder_lr},
        {"params": other_params, "lr": args.lr},
        {"params": head_params, "lr": args.head_lr},
    ], weight_decay=args.weight_decay)

    # PyTorch reduces after num_bad_epochs > patience.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=args.lr_factor, patience=args.lr_patience - 1,
        threshold=1e-6, threshold_mode="abs")
    best_score = -1e18; wait = 0; history = []; best_path = out_dir / "best_model.pt"
    best = {}
    for epoch in range(1, args.epochs + 1):
        tr = train_one_epoch(model, train_loader, optimizer, args)
        va, pred = evaluate(model, valid_loader, args)
        score = selection_score(va)
        history.append({"epoch": epoch, **{f"tr_{k}": v for k, v in tr.items()}, **{f"va_{k}": v for k, v in va.items()}, "va_score": score})
        rates = [group["lr"] for group in optimizer.param_groups]
        history[-1].update(zip(("encoder_lr", "lr", "head_lr"), rates))
        scheduler.step(score)
        va["epoch"] = epoch
        for name, key, sign in [
            ("val_loss", "loss", -1),
            ("both_accuracy", "ref_both_le_0p1", 1),
            ("exact", "ref_both_exact", 1),
            ("boundary_mae", "ref_boundary_abs", -1),
            ("iou", "ref_x_iou", 1),
        ]:
            value = va[key]
            if name not in best or sign * value > sign * best[name]["value"]:
                best[name] = {"epoch": epoch, "metric": key, "value": value}
                save_checkpoint(out_dir / f"best_{name}.pt", model, feat_mean, feat_std, va, args, field_freqs)
        improved = score > best_score + 1e-6
        if improved:
            best_score = score; wait = 0
            best["model"] = {"epoch": epoch, "metric": "score", "value": score}
            save_checkpoint(best_path, model, feat_mean, feat_std, va, args, field_freqs)
            pred.to_csv(out_dir / "best_validation_predictions.csv", index=False, encoding="utf-8-sig")
        else:
            wait += 1
        if epoch == 1 or epoch % 10 == 0 or improved:
            print(
                f"[ep {epoch:03d}] loss={tr['loss']:.4f} val_loss={va['loss']:.4f} lr={rates[1]:.2g} "
                f"rawB={va['raw_boundary_abs']:.4f} refB={va['ref_boundary_abs']:.4f} "
                f"L={va['ref_left_abs']:.4f} R={va['ref_right_abs']:.4f} "
                f"xIoU={va['ref_x_iou']:.4f} both<=0.1={va['ref_both_le_0p1']:.3f} "
                f"exact={va['ref_both_exact']:.3f} final={va['final_route_acc']:.3f} lda={va['lda_route_acc']:.3f} uMAE={va['u_abs_error']:.3f} score={score:.4f}"
            )
        if wait >= args.patience:
            print(f"[EarlyStop] epoch={epoch}, best_score={best_score:.4f}")
            break

    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False, encoding="utf-8-sig")
    ckpt = torch.load(best_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    final_metrics, final_pred = evaluate(model, valid_loader, args)
    final_pred.to_csv(out_dir / "01_validation_predictions.csv", index=False, encoding="utf-8-sig")
    final_pred.groupby("true_route").agg(
        n=("sample_id", "size"), both_exact=("ref_both_exact", "mean"),
        both_le_0p1=("ref_both_le_0p1", "mean"), boundary_mae_mm=("ref_boundary_abs", "mean"),
        x_iou=("ref_x_iou", "mean"), final_route_acc=("route_correct", "mean")
    ).to_csv(out_dir / "06_by_true_route.csv", encoding="utf-8-sig")
    summarize_predictions(final_pred, out_dir)
    export_geometry_and_boundary_visualizations(final_pred, out_dir, max_samples=getattr(args, "plot_max_samples", 0))
    return model, final_metrics, final_pred, best


# ============================================================
# CLI / main
# ============================================================
def build_args():
    p = argparse.ArgumentParser(description="Mixed fixed-y x-only predictor with V1 high-frequency LEFT/CENTER/RIGHT routing")
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--out_dir", type=str, default="training_output")
    p.add_argument("--include_squares", type=int, default=1, choices=[0, 1])
    p.add_argument("--include_rectangles", type=int, default=1, choices=[0, 1])
    p.add_argument("--field_dir", type=str, default="map")
    p.add_argument("--use_field_prior", type=int, default=0, choices=[0, 1])
    p.add_argument("--fixed_topk_json", type=str, default="selected_topk_freqs.json")
    p.add_argument("--init_checkpoint", choices=["none"], default="none")

    p.add_argument("--val_fraction", type=float, default=0.20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.0001)
    p.add_argument("--encoder_lr", type=float, default=2e-05)
    p.add_argument("--head_lr", type=float, default=0.0003)
    p.add_argument("--weight_decay", type=float, default=0.0005)
    p.add_argument("--patience", type=int, default=45)
    p.add_argument("--source_balance", type=int, default=1, choices=[0, 1])

    p.add_argument("--boundary_weight", type=float, default=0.50)
    p.add_argument("--length_under_weight", type=float, default=2.0)
    p.add_argument("--length_over_weight", type=float, default=0.7)
    p.add_argument("--length_param_weight", type=float, default=0.9)
    p.add_argument("--w_mask_bce", type=float, default=0.5)
    p.add_argument("--w_mask_dice", type=float, default=0.5)
    p.add_argument("--w_param", type=float, default=0.7)
    p.add_argument("--w_boundary", type=float, default=2.0)
    p.add_argument("--w_region_u", type=float, default=0.5)
    p.add_argument("--w_edge_anchor", type=float, default=0.40)
    p.add_argument("--w_snap_param", type=float, default=0.12)
    p.add_argument("--w_snap_mask", type=float, default=0.04)
    p.add_argument("--w_neural_route", type=float, default=0.3)
    # Accept old command lines without enabling grid search.
    p.add_argument("--refine_x_radius", "--refine_len_radius", type=int,
                   action="append", dest="ignored_radii", help=argparse.SUPPRESS)
    p.add_argument("--plot_max_samples", type=int, default=0,
                   help="0 exports plots for all validation samples; >0 exports only the first N ordered samples")
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--lr_patience", type=int, default=15, help="Reduce LR after this many epochs without a better validation score")
    p.add_argument("--lr_factor", type=float, default=0.5)
    p.add_argument("--position_mode", choices=["regional","shared"], default="regional")
    p.add_argument("--train_route", choices=["true","oof"], default="true")
    p.add_argument("--route_mode",choices=["dual"],default="dual")
    p.add_argument("--edge_threshold",type=float,default=.5)
    args = p.parse_args()
    if not 0 < args.edge_threshold < 1:
        p.error("edge_threshold must be in (0,1)")
    if not (0 <= args.label_smoothing < 1 and 0 < args.lr_factor < 1 and args.lr_patience >= 1):
        p.error("Check label_smoothing, lr_factor and lr_patience")
    if args.ignored_radii:
        print("Grid search disabled. Ignoring legacy search radii.")
    del args.ignored_radii
    return args


def read_squares(root):
    for name in SQUARE_NAMES:
        k = int(name[:2])
        for port in ('S11','S21','S22'):
            path=root/f"{name}_{port}.csv"
            if not path.is_file():
                raise FileNotFoundError(path)
        rows,dropped=load_rectangle_source(root,name,k*.1,k*.1)
        if not rows:
            raise ValueError((name,dropped[:2]))
        for s in rows:
            s.source_name=name
            s.geometry_type='square'
            s.sample_id=f"{name}_x{s.x_left:.2f}_y{s.dy_mm:.2f}"
        yield rows,dropped

def fixed_split(samples,val_fraction,seed):
    # Use the original V7.5 validation intervals even when group sizes change.
    keys={(0.,.6),(0.,1.),(.1,.6),(.1,.8),(.2,1.),(.2,1.1)}
    held=[.4,1.5,1.7]
    groups=defaultdict(list)
    for s in samples:
        groups[round(s.x_left,6)].append(s)
    t,v=[],[]
    for x,rows in groups.items():
        for s in rows:
            (v if (round(x,5),round(s.x_right,5)) in keys or x in held else t).append(s)
    return t,v,held

def main():
    args = build_args(); seed_everything(args.seed)
    if Path(args.out_dir).exists() and any(Path(args.out_dir).iterdir()):
        raise ValueError("Choose a new or empty --out_dir for fresh training")
    data_dir = Path(args.data_dir); out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    print(f"DEVICE={DEVICE}")
    print(f"V7.5 position={args.position_mode} train={args.train_route} inference={args.route_mode}")

    samples: List[Sample] = []; dropped: List[dict] = []
    if args.include_squares:
        for ss,dd in read_squares(data_dir):
            samples.extend(ss); dropped.extend(dd)
    if args.include_rectangles:
        for name, w, h in RECT_SPECS:
            ss, dd = load_rectangle_source(data_dir, name, w, h)
            samples.extend(ss); dropped.extend(dd)
            if ss:
                print(f"[RECT {name}] valid={len(ss)} ({w:.1f}x{h:.1f})")
            else:
                raise ValueError(f"[RECT {name}] not loaded: {dd[:1]}")

    if not samples:
        raise RuntimeError("No valid samples loaded.")
    pd.DataFrame(dropped).to_csv(out_dir / "00_dropped_groups.csv", index=False, encoding="utf-8-sig")

    src_counts = Counter(s.source_name for s in samples)
    print("[ALL source counts]", dict(src_counts))
    args.square_files=[str((data_dir/f"{n}_{port}.csv")) for n in SQUARE_NAMES
                       for port in ("S11","S21","S22")] if args.include_squares else []
    args.split_source="V7.5 fixed intervals embedded in fixed_split"
    train_samples, valid_samples, heldout_x = fixed_split(samples, args.val_fraction, args.seed)
    route_counts = {
        name: dict(zip(("LEFT", "CENTER", "RIGHT"), count_routes(rows)))
        for name, rows in (("train", train_samples), ("valid", valid_samples))
    }
    print("[SPLIT] route counts:", route_counts)
    left_split = {}
    for x in (0.0, 0.1, 0.2):
        left_split[str(x)] = {}
        for name, rows in (("train", train_samples), ("valid", valid_samples)):
            rights = [round(float(r.x_right), 6) for r in rows if round(float(r.x_left), 6) == x]
            left_split[str(x)][name] = {"n": len(rights), "x_right_mm": sorted(set(rights))}
    print("[SPLIT] LEFT:", left_split)
    print(f"[SPLIT] train={len(train_samples)}, valid={len(valid_samples)}, heldout x_left={heldout_x}")
    split_rows = []
    for split_name, ss in [("train", train_samples), ("valid", valid_samples)]:
        for s in ss:
            split_rows.append({
                "split": split_name, "sample_id": s.sample_id, "source_name": s.source_name,
                "geometry_type": s.geometry_type, "x_left_mm": s.x_left, "x_right_mm": s.x_right,
                "x_length_mm": s.x_length, "true_height_mm": s.height_mm, "dy_mm": s.dy_mm,
            })
    pd.DataFrame(split_rows).to_csv(out_dir / "00_split_manifest.csv", index=False, encoding="utf-8-sig")

    lda = build_priors(train_samples,valid_samples,args.seed,out_dir,args.route_mode,args.edge_threshold)
    seed_everything(args.seed)
    feat_mean, feat_std = calc_norm(train_samples)

    if args.use_field_prior:
        fixed_json = Path(args.fixed_topk_json) if args.fixed_topk_json else None
        field_freqs, field_profiles = load_field_x_profiles(Path(args.field_dir), fixed_json)
    else:
        field_freqs = np.array([0.0], np.float32)
        field_profiles = np.zeros((2, GRID_NX), np.float32)
    print(f"[FIELD] freqs={len(field_freqs)}, profiles={field_profiles.shape}")

    model, metrics, pred, best = run_training(
        train_samples, valid_samples, field_freqs, field_profiles, lda, feat_mean, feat_std, args, out_dir
    )

    summary = {
        "version": "7.5",
        "args": vars(args),
        "best_checkpoints": best,
        "lda_rule": "V1 S11/S22 17-20 GHz", "lda_oof": "5 grouped by interval",
        "architecture": "mixed-fixed-y-original-lda-v7.5",
        "fixed_y_mm": FIXED_Y_MM,
        "n_all": len(samples), "n_train": len(train_samples), "n_valid": len(valid_samples),
        "heldout_x_left_mm": heldout_x,
        "left_interval_split": left_split,
        "route_counts": route_counts,
        "postprocessing": "independent_boundary_rounding_0.1mm",
        "source_counts": dict(src_counts),
        "validation": metrics,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== BEST VALIDATION ===")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Outputs -> {out_dir.resolve()}")


if __name__ == "__main__":
    main()


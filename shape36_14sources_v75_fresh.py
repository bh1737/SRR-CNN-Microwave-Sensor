"""Fit Shape36 on fourteen HFSS sources, export centered spectra and score with frozen V7.5."""
from __future__ import annotations
import argparse
from dataclasses import dataclass
from typing import List, Dict, Tuple
import math
from pathlib import Path
import numpy as np, pandas as pd
import train_v75_0606_fresh as v
from predict_v75_fresh import Predictor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------
WINDOW_W_MM = 2.5
WINDOW_H_MM = 1.2
GRID_MM = 0.1
SHAPE_VALUES = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
SOURCE_SPECS = [
    ("0505", 0.5, 0.5),
    ("0506", 0.5, 0.6),
    ("0605", 0.6, 0.5),
    *((f"{i:02d}{i:02d}", i/10, i/10) for i in range(6,11)),
    ("0608", 0.6, 0.8),
    ("0806", 0.8, 0.6),
    ("0709", 0.7, 0.9),
    ("0907", 0.9, 0.7),
    ("0810", 0.8, 1.0),
    ("1008", 1.0, 0.8),
]
def shape_code(w: float, h: float):
    return f"{int(round(w * 10)):02d}{int(round(h * 10)):02d}"


def pos_key(dx, dy):
    return (round(float(dx), 8), round(float(dy), 8))


def complex_to_db_phase(z):
    z = np.asarray(z, np.complex128)
    db = 20.0 * np.log10(np.maximum(np.abs(z), 1e-15))
    ph = np.rad2deg(np.angle(z))
    return db, ph


@dataclass
class PairSample:
    dx: float
    dy: float
    width: float
    height: float
    s21: np.ndarray
    s11: np.ndarray
    source_name: str


@dataclass
class S22Sample:
    dx: float
    dy: float
    width: float
    height: float
    s22: np.ndarray
    source_name: str


@dataclass
class GeneratorBundle:
    pair_scaler: StandardScaler
    pair_pca: PCA
    s21_model: Pipeline
    s11_model: ExtraTreesRegressor
    s22_scaler: StandardScaler
    s22_pca: PCA
    s22_model: ExtraTreesRegressor
    pair_pca_explained: float
    s22_pca_explained: float
    source_shape_ids: List[str]


# -----------------------------------------------------------------------------
# Load fourteen real HFSS sources through the CURRENT CNN loader
# -----------------------------------------------------------------------------
def load_generator_sources(cnn, data_dir: Path):
    pair_samples: List[PairSample] = []
    s22_samples: List[S22Sample] = []
    real_samples_by_source: Dict[str, list] = {}
    qc_rows = []

    for name, w, h in SOURCE_SPECS:
        ss, dropped = cnn.load_rectangle_source(data_dir, name, w, h)
        if not ss:
            raise RuntimeError(
                f"Generator source {name} ({w:.1f}x{h:.1f}) could not be loaded. "
                f"First loader diagnostic: {dropped[:1]}"
            )
        real_samples_by_source[name] = ss
        for s in ss:
            feat = np.asarray(s.feat, np.float64)
            s21 = feat[0] + 1j * feat[1]
            s11 = feat[2] + 1j * feat[3]
            s22 = feat[4] + 1j * feat[5]
            dx = float(s.x_left) - 1.0
            dy = float(s.dy_mm)
            pair_samples.append(PairSample(dx, dy, w, h, s21, s11, name))
            s22_samples.append(S22Sample(dx, dy, w, h, s22, name))

        qc_rows.append({
            "source_name": name,
            "width_mm": w,
            "height_mm": h,
            "n_positions": len(ss),
            "x_left_min_mm": min(float(s.x_left) for s in ss),
            "x_left_max_mm": max(float(s.x_left) for s in ss),
            "dy_min_mm": min(float(s.dy_mm) for s in ss),
            "dy_max_mm": max(float(s.dy_mm) for s in ss),
        })
    return pair_samples, s22_samples, real_samples_by_source, pd.DataFrame(qc_rows)


def pair_vector(s: PairSample):
    return np.concatenate([
        np.real(s.s21), np.imag(s.s21),
        np.real(s.s11), np.imag(s.s11),
    ]).astype(np.float64)


def s22_vector(s: S22Sample):
    return np.concatenate([np.real(s.s22), np.imag(s.s22)]).astype(np.float64)


def geometry_features(dx, dy, width, height):
    return np.asarray([float(dx), float(dy), float(width), float(height)], float)


def reflection_features(dx, dy, width, height):
    dx = float(dx); dy = float(dy); w = float(width); h = float(height)
    xl = dx + 1.0
    xr = xl + w
    xc = 0.5 * (xl + xr)
    left_gap = xl
    right_gap = WINDOW_W_MM - xr
    y_bottom = dy
    y_top = dy + h
    y_center = dy + 0.5 * h
    bottom_gap = y_bottom
    top_gap = WINDOW_H_MM - y_top
    area = w * h
    aspect = w / max(h, 1e-12)
    return np.asarray([
        dx, dy, w, h,
        xl, xr, xc,
        left_gap, right_gap,
        y_bottom, y_top, y_center, bottom_gap, top_gap,
        area, aspect,
        abs(dx), abs(dy), abs(left_gap), abs(right_gap),
        dx * dy, w * h, xl * dy, xr * dy, xc * h,
    ], dtype=np.float64)


# -----------------------------------------------------------------------------
# Fit / predict generator (kept consistent with previous multi-shape generator)
# -----------------------------------------------------------------------------
def fit_generator(pair_samples, s22_samples, args, seed_offset=0):
    Y_pair = np.stack([pair_vector(s) for s in pair_samples], axis=0)
    pair_scaler = StandardScaler()
    Y_pair_s = pair_scaler.fit_transform(Y_pair)
    ncomp_pair = min(int(args.n_pca), Y_pair_s.shape[0] - 1, Y_pair_s.shape[1])
    if ncomp_pair < 1:
        raise RuntimeError("Insufficient samples for pair PCA")
    pair_pca = PCA(n_components=ncomp_pair, random_state=args.seed + seed_offset + 1)
    Z_pair = pair_pca.fit_transform(Y_pair_s)

    X_geom = np.stack([geometry_features(s.dx, s.dy, s.width, s.height) for s in pair_samples])
    s21_model = Pipeline([
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("scale", StandardScaler()),
        ("ridge", Ridge(alpha=float(args.ridge_alpha))),
    ])
    s21_model.fit(X_geom, Z_pair)

    X_reflect = np.stack([reflection_features(s.dx, s.dy, s.width, s.height) for s in pair_samples])
    s11_model = ExtraTreesRegressor(
        n_estimators=int(args.et_estimators),
        min_samples_leaf=int(args.reflection_et_min_leaf),
        max_features=1.0,
        random_state=args.seed + seed_offset + 2,
        n_jobs=-1,
    )
    s11_model.fit(X_reflect, Z_pair)

    Y22 = np.stack([s22_vector(s) for s in s22_samples], axis=0)
    s22_scaler = StandardScaler()
    Y22_s = s22_scaler.fit_transform(Y22)
    ncomp22 = min(int(args.n_pca), Y22_s.shape[0] - 1, Y22_s.shape[1])
    if ncomp22 < 1:
        raise RuntimeError("Insufficient samples for S22 PCA")
    s22_pca = PCA(n_components=ncomp22, random_state=args.seed + seed_offset + 3)
    Z22 = s22_pca.fit_transform(Y22_s)

    X22 = np.stack([reflection_features(s.dx, s.dy, s.width, s.height) for s in s22_samples])
    s22_model = ExtraTreesRegressor(
        n_estimators=int(args.et_estimators),
        min_samples_leaf=int(args.reflection_et_min_leaf),
        max_features=1.0,
        random_state=args.seed + seed_offset + 4,
        n_jobs=-1,
    )
    s22_model.fit(X22, Z22)

    return GeneratorBundle(
        pair_scaler=pair_scaler,
        pair_pca=pair_pca,
        s21_model=s21_model,
        s11_model=s11_model,
        s22_scaler=s22_scaler,
        s22_pca=s22_pca,
        s22_model=s22_model,
        pair_pca_explained=float(np.sum(pair_pca.explained_variance_ratio_)),
        s22_pca_explained=float(np.sum(s22_pca.explained_variance_ratio_)),
        source_shape_ids=sorted({s.source_name for s in pair_samples}),
    )


def inverse_pair_latent(bundle, Z):
    return bundle.pair_scaler.inverse_transform(bundle.pair_pca.inverse_transform(Z))


def inverse_s22_latent(bundle, Z):
    return bundle.s22_scaler.inverse_transform(bundle.s22_pca.inverse_transform(Z))


def split_pair_vector(v, n_freq):
    v = np.asarray(v, float)
    if len(v) != 4 * n_freq:
        raise ValueError(f"Pair vector expected {4*n_freq}, got {len(v)}")
    s21 = v[0:n_freq] + 1j * v[n_freq:2*n_freq]
    s11 = v[2*n_freq:3*n_freq] + 1j * v[3*n_freq:4*n_freq]
    return s21, s11


def split_s22_vector(v, n_freq):
    v = np.asarray(v, float)
    if len(v) != 2 * n_freq:
        raise ValueError(f"S22 vector expected {2*n_freq}, got {len(v)}")
    return v[:n_freq] + 1j * v[n_freq:]


def predict_generator(bundle, positions, width, height, n_freq):
    Xg = np.stack([geometry_features(dx, dy, width, height) for dx, dy in positions])
    Xr = np.stack([reflection_features(dx, dy, width, height) for dx, dy in positions])

    V_geom = inverse_pair_latent(bundle, bundle.s21_model.predict(Xg))
    V_reflect = inverse_pair_latent(bundle, bundle.s11_model.predict(Xr))
    V22 = inverse_s22_latent(bundle, bundle.s22_model.predict(Xr))

    pair_map, s22_map = {}, {}
    for (dx, dy), vg, vr, v22 in zip(positions, V_geom, V_reflect, V22):
        s21_g, _ = split_pair_vector(vg, n_freq)
        _, s11_r = split_pair_vector(vr, n_freq)
        s22_r = split_s22_vector(v22, n_freq)
        k = pos_key(dx, dy)
        pair_map[k] = PairSample(dx, dy, width, height, s21_g, s11_r, "MULTISHAPE_GENERATED")
        s22_map[k] = S22Sample(dx, dy, width, height, s22_r, "MULTISHAPE_GENERATED")
    return pair_map, s22_map


# -----------------------------------------------------------------------------
# Generated geometry and conversion to current CNN Sample
# -----------------------------------------------------------------------------
def centered_shape_positions(width, height):
    y0 = round((WINDOW_H_MM - float(height)) / 2.0, 8)
    max_left = WINDOW_W_MM - float(width)
    n = int(round(max_left / GRID_MM))
    x_lefts = [round(i * GRID_MM, 8) for i in range(n + 1)]
    return [(round(xl - 1.0, 8), y0) for xl in x_lefts]


def append_generated_long(rows21, rows11, rows22, cnn, case_id, width, height, pair_map, s22_map):
    freqs = np.asarray(cnn.EXPECTED_FREQS, float)
    for dx, dy in sorted(set(pair_map) & set(s22_map)):
        p = pair_map[(dx, dy)]
        z = s22_map[(dx, dy)]
        db21, ph21 = complex_to_db_phase(p.s21)
        db11, ph11 = complex_to_db_phase(p.s11)
        db22, ph22 = complex_to_db_phase(z.s22)
        for i, freq in enumerate(freqs):
            common = {
                "case_id": case_id,
                "width_mm": float(width),
                "height_mm": float(height),
                cnn.DX: float(dx),
                cnn.DY: float(dy),
                cnn.FREQ: float(freq),
            }
            rows21.append({**common, cnn.S21_DB: float(db21[i]), cnn.S21_PH: float(ph21[i])})
            rows11.append({**common, cnn.S11_DB: float(db11[i]), cnn.S11_PH: float(ph11[i])})
            rows22.append({**common, cnn.S22_DB: float(db22[i]), cnn.S22_PH: float(ph22[i])})


src = root / "generated"

def generate():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n_pca", type=int, default=40)
    p.add_argument("--ridge_alpha", type=float, default=0.01)
    p.add_argument("--et_estimators", type=int, default=500)
    p.add_argument("--reflection_et_min_leaf", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)

    options = p.parse_args()
    src.mkdir(exist_ok=True)
    pair, s22, _, qc = load_generator_sources(v, root / "data")
    assert len(qc) == 14 and len(pair) == len(s22)
    qc.to_csv(src / "00_source_shape_qc.csv", index=False)
    print(qc[["source_name","n_positions"]], len(pair))
    generator = fit_generator(pair, s22, options)
    spectra = [[], [], []]
    for h in SHAPE_VALUES:
        for w in SHAPE_VALUES:
            positions = centered_shape_positions(w, h)
            maps = predict_generator(generator, positions, w, h, len(v.EXPECTED_FREQS))
            append_generated_long(*spectra, v, shape_code(w, h), w, h, *maps)
    for i, (name, records) in enumerate(zip(("S21","S11","S22"), spectra), 1):
        pd.DataFrame(records).to_csv(src / f"0{i}_generated_shape36_{name}.csv", index=False, encoding="utf-8-sig")

def evaluate():
    p = src
    predictor = Predictor()
    keys=['case_id','width_mm','height_mm',v.DX,v.DY,v.FREQ]
    parts=[pd.read_csv(src/f'0{i}_generated_shape36_{s}.csv',dtype={'case_id':str}).set_index(keys) for i,s in enumerate(['S21','S11','S22'],1)]
    assert all(part.index.is_unique for part in parts)
    data=pd.concat(parts,axis=1).sort_index().reset_index()
    assert len(data)==666*191
    rows=[]
    for (name,w,h,dx,dy),g in data.groupby(keys[:-1]):
        ok,why=v._validate_group(g)
        assert ok,why
        x=round(dx+1,8)
        assert np.isclose(dy,(1.2-h)/2) and name==f'{round(w*10):02d}{round(h*10):02d}'
        rows.append(v.Sample(f'{name}_x{x:.2f}',name,'rectangle',v._group_to_feat(g),v.EXPECTED_FREQS.astype(np.float32),w,h,x,x+w,dy))
    assert {(s.width_mm,s.height_mm,s.x_left) for s in rows}=={(i/10,j/10,k/10) for i in range(5,11) for j in range(5,11) for k in range(26-i)}
    predictions = predictor.predict_features(np.stack([s.feat for s in rows]))
    records = []
    for sample, pred in zip(rows, predictions, strict=True):
        left, right = pred['x_left_mm'], pred['x_right_mm']
        metrics = v.interval_metrics(left, right, sample.x_left, sample.x_right)
        records.append(dict(sample_id=sample.sample_id, width=sample.width_mm, height=sample.height_mm,
            y_bottom=sample.dy_mm, true_x_left_mm=sample.x_left, true_x_right_mm=sample.x_right,
            ref_center_abs=metrics['center_abs'], ref_boundary_abs=metrics['boundary_abs'], **pred))
    d = pd.DataFrame(records)
    l = d.x_left_mm - d.true_x_left_mm
    r = d.x_right_mm - d.true_x_right_mm
    assert np.allclose(abs(l+r)/2,d.ref_center_abs) and np.allclose((abs(l)+abs(r))/2,d.ref_boundary_abs)
    d.to_csv(p/'predictions.csv',index=False)
    a=d.groupby(['width','height']).agg(n=('sample_id','size'),center_mae_mm=('ref_center_abs','mean'),boundary_mae_mm=('ref_boundary_abs','mean')).reset_index()
    a.to_csv(p/'mae.csv',index=False)
    print(a.mean(),d[['ref_center_abs','ref_boundary_abs']].mean(),a.sort_values('boundary_mae_mm').iloc[[0,-2,-1]])
    fig,axes=plt.subplots(1,2,figsize=(14,6.6),layout='constrained')
    for ax,k in zip(axes,['center','boundary']):
        z=a.pivot(index='height',columns='width',values=k+'_mae_mm')
        im=ax.imshow(z,origin='lower',cmap='magma_r',vmin=0,vmax=a.boundary_mae_mm.max())
        ax.set(xticks=range(6),yticks=range(6),xticklabels=z.columns,yticklabels=z.index,xlabel='Width (mm)',ylabel='Height (mm)')
        ax.set_title(f'{k.title()} MAE   |   {z.values.mean():.4f} mm across sizes',pad=14,weight='bold')
        for (i,j),val in np.ndenumerate(z.values):
            ax.text(j,i,f'{val:.4f}',ha='center',va='center',color='white' if im.norm(val)>.46 else '#191529',fontsize=11)
    fig.colorbar(im,ax=axes,shrink=.82,label='MAE (mm)')
    fig.suptitle('V7.5    /    Shape36  /  14 training sizes    •    666 positions    •    Centered Y',fontsize=16)
    fig.savefig(p/'heatmap.png',dpi=200)
    fig.savefig(p/'preview.png',dpi=65)


    plt.close(fig)

if __name__ == "__main__":
    generate()
    evaluate()


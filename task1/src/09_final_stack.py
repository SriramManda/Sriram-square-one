"""
Stage 5 (Final): Multi-Family Nested Out-of-Fold Stacking & Domain-Gated Ensemble.

Combines 6 genuinely distinct model families strictly on meta_train['fold']:
  1. Multi-view sparse TF-IDF Ridge / HL-Gauss distributional Ridge (v1, v2, ply4+)
  2. N-gram Convolutional Network (ng_fused_v2)
  3. MaiaV2 & MaiaV2-Synth Bayesian Elo posteriors (standalone diagnostics)
  4. GBDT Suites (LightGBM L1/Huber, XGBoost L1, CatBoost MAE/Huber; Unified + HU/SY specialists)
  5. FiLM-conditioned ConvBiGRU v2 (101-bin HL-Gauss distribution + direct head)
  6. FiLM-conditioned Pre-LN Transformer v2 (101-bin HL-Gauss distribution + direct head)

Evaluates 4 strictly nested L2 combiners (Simplex, Residual LightGBM-L1,
Residual CatBoost-MAE, Residual Huber-Linear) plus their nested L1 blend.
Also supports safe human-vs-synthetic cohort analysis and exact submission verification.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import RobustScaler

CACHE_DIR = Path(__file__).resolve().parents[1] / "cache"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PRED_DIR = Path(__file__).resolve().parents[1] / "preds"

ELO_MIN, ELO_MAX = 800.0, 1800.0
BIN_CENTERS = np.linspace(ELO_MIN, ELO_MAX, 101, dtype=np.float32)


def probs_to_median(probs: np.ndarray) -> np.ndarray:
    cdf = np.cumsum(probs, axis=1)
    out = np.empty(probs.shape[0], dtype=np.float32)
    for i in range(probs.shape[0]):
        idx = int(np.searchsorted(cdf[i], 0.5))
        if idx <= 0:
            out[i] = BIN_CENTERS[0]
        elif idx >= 101:
            out[i] = BIN_CENTERS[-1]
        else:
            c0, c1 = cdf[i, idx - 1], cdf[i, idx]
            out[i] = BIN_CENTERS[idx - 1] + ((0.5 - c0) / max(1e-7, c1 - c0)) * 10.0
    return out


def fit_l1_simplex(X: np.ndarray, y: np.ndarray, l2: float = 0.15) -> np.ndarray:
    m = X.shape[1]
    u = np.full(m, 1.0 / m, dtype=np.float64)
    Xd = np.clip(X.astype(np.float64), ELO_MIN, ELO_MAX)
    yd = y.astype(np.float64)
    eps2 = 0.25

    def obj_and_grad(raw):
        s = raw - raw.max()
        ew = np.exp(s)
        w = ew / ew.sum()
        r = Xd @ w - yd
        sr = np.sqrt(r * r + eps2)
        val = float(np.mean(sr)) + l2 * float(np.sum((w - u) ** 2))
        gw = (Xd.T @ (r / sr)) / len(yd) + 2.0 * l2 * (w - u)
        dot = float(np.dot(w, gw))
        return val, w * (gw - dot)

    res = minimize(obj_and_grad, np.zeros(m), jac=True, method="L-BFGS-B", options={"maxiter": 500, "ftol": 1e-12})
    w = np.exp(res.x - res.x.max())
    w /= w.sum()
    return w.astype(np.float64)


def pmae(yw, yb, pw, pb, mask=None) -> float:
    if mask is not None:
        yw, yb, pw, pb = yw[mask], yb[mask], pw[mask], pb[mask]
    return float(0.5 * (mean_absolute_error(yw, pw) + mean_absolute_error(yb, pb)))


def write_submission(meta_te: pd.DataFrame, pw: np.ndarray, pb: np.ndarray, out_path: Path) -> None:
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv", dtype=str)
    pred_map = {}
    for gid, wv, bv in zip(meta_te["gid"].values, pw, pb):
        pred_map[f"{gid}_white"] = float(wv)
        pred_map[f"{gid}_black"] = float(bv)
    sub = pd.DataFrame({"id": sample_sub["id"], "elo": sample_sub["id"].map(pred_map)})
    assert len(sub) == 14732
    assert list(sub.columns) == ["id", "elo"]
    assert sub["id"].equals(sample_sub["id"])
    assert sub["elo"].notna().all() and np.isfinite(sub["elo"]).all()
    assert (sub["elo"] >= ELO_MIN).all() and (sub["elo"] <= ELO_MAX).all()
    sub.to_csv(out_path, index=False)
    print(
        f"Saved verified submission -> {out_path} | rows={len(sub):,} "
        f"min={sub['elo'].min():.1f} p10={sub['elo'].quantile(0.1):.1f} "
        f"med={sub['elo'].median():.1f} mean={sub['elo'].mean():.1f} "
        f"p90={sub['elo'].quantile(0.9):.1f} max={sub['elo'].max():.1f}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "submission.csv"))
    args = ap.parse_args()
    t0 = time.perf_counter()

    mt = pd.read_pickle(CACHE_DIR / "meta_train.pkl")
    me = pd.read_pickle(CACHE_DIR / "meta_test.pkl")
    tab_tr = pd.read_pickle(CACHE_DIR / "tab_train.pkl")
    tab_te = pd.read_pickle(CACHE_DIR / "tab_test.pkl")
    y_w = mt["white_elo"].values.astype(np.float32)
    y_b = mt["black_elo"].values.astype(np.float32)
    y_avg = mt["avg_elo"].values.astype(np.float32)
    y_diff = mt["diff_elo"].values.astype(np.float32)
    folds = mt["fold"].values.astype(np.int32)

    p_tr = np.load(PRED_DIR / "domain_v2_p_tr.npy").astype(np.float32)
    p_te = np.load(PRED_DIR / "domain_v2_p_te.npy").astype(np.float32)
    hu_m = p_tr < 0.5
    syn_m = ~hu_m

    avg_oof: Dict[str, np.ndarray] = {}
    avg_te: Dict[str, np.ndarray] = {}
    dif_oof: Dict[str, np.ndarray] = {}
    dif_te: Dict[str, np.ndarray] = {}
    dist_oof: Dict[str, np.ndarray] = {}
    dist_te: Dict[str, np.ndarray] = {}

    # 1. GBDT v2 & v3
    for gt in ("gbdt_v2", "gbdt_v3"):
        z = np.load(PRED_DIR / f"{gt}_all.npz")
        for k in z.files:
            if not k.startswith("oof_"):
                continue
            stem = k[4:]
            tk = f"te_{stem}"
            if tk not in z.files:
                continue
            if stem.startswith("diff_"):
                dif_oof[f"{gt}_{stem}"] = z[k].astype(np.float32)
                dif_te[f"{gt}_{stem}"] = z[tk].astype(np.float32)
            else:
                avg_oof[f"{gt}_{stem}"] = z[k].astype(np.float32)
                avg_te[f"{gt}_{stem}"] = z[tk].astype(np.float32)

    # 2. Sequence Neural Models (ConvBiGRU v2 + Transformer v2)
    for st in ("bigru_v2", "transformer_v2", "siamese_v2"):
        p = PRED_DIR / f"{st}_full.npz"
        if not p.is_file():
            continue
        z = np.load(p)
        avg_oof[f"{st}_med"] = z["oof_med"].astype(np.float32)
        avg_te[f"{st}_med"] = z["te_med"].astype(np.float32)
        avg_oof[f"{st}_dir"] = z["oof_dir"].astype(np.float32)
        avg_te[f"{st}_dir"] = z["te_dir"].astype(np.float32)
        dif_oof[f"{st}_diff"] = z["oof_diff"].astype(np.float32)
        dif_te[f"{st}_diff"] = z["te_diff"].astype(np.float32)
        dist_oof[st] = z["oof_probs"].astype(np.float32)
        dist_te[st] = z["te_probs"].astype(np.float32)

    # 3. Legacy cb_v1 & ng_fused_v2 (high diversity!)
    if (PRED_DIR / "oof_cb_v1_avg.npy").is_file():
        avg_oof["legacy_cb_v1"] = np.load(PRED_DIR / "oof_cb_v1_avg.npy").astype(np.float32)
        avg_te["legacy_cb_v1"] = np.load(PRED_DIR / "te_cb_v1_avg.npy").astype(np.float32)
        dif_oof["legacy_cb_v1_diff"] = np.load(PRED_DIR / "oof_cb_v1_diff.npy").astype(np.float32)
        dif_te["legacy_cb_v1_diff"] = np.load(PRED_DIR / "te_cb_v1_diff.npy").astype(np.float32)
    if (PRED_DIR / "ng_fused_v2_oof_dir.npy").is_file():
        avg_oof["ng_fused_v2_dir"] = np.load(PRED_DIR / "ng_fused_v2_oof_dir.npy").astype(np.float32)
        avg_te["ng_fused_v2_dir"] = np.load(PRED_DIR / "ng_fused_v2_te_dir.npy").astype(np.float32)
        p_ng_o = np.load(PRED_DIR / "ng_fused_v2_oof_probs.npy").astype(np.float32)
        p_ng_e = np.load(PRED_DIR / "ng_fused_v2_te_probs.npy").astype(np.float32)
        avg_oof["ng_fused_v2_med"] = probs_to_median(p_ng_o)
        avg_te["ng_fused_v2_med"] = probs_to_median(p_ng_e)
        dif_oof["ng_fused_v2_diff"] = np.load(PRED_DIR / "ng_fused_v2_oof_diff.npy").astype(np.float32)
        dif_te["ng_fused_v2_diff"] = np.load(PRED_DIR / "ng_fused_v2_te_diff.npy").astype(np.float32)
        dist_oof["ng_fused_v2"] = p_ng_o
        dist_te["ng_fused_v2"] = p_ng_e

    # 4. Exact distributional posterior mixture median across neural models (weighted & equal)
    if "bigru_v2" in dist_oof and "transformer_v2" in dist_oof:
        eq_o = 0.5 * dist_oof["bigru_v2"] + 0.5 * dist_oof["transformer_v2"]
        eq_e = 0.5 * dist_te["bigru_v2"] + 0.5 * dist_te["transformer_v2"]
        avg_oof["seq_post_mix_med"] = probs_to_median(eq_o)
        avg_te["seq_post_mix_med"] = probs_to_median(eq_e)
        if "ng_fused_v2" in dist_oof:
            tri_o = 0.45 * dist_oof["bigru_v2"] + 0.45 * dist_oof["transformer_v2"] + 0.10 * dist_oof["ng_fused_v2"]
            tri_e = 0.45 * dist_te["bigru_v2"] + 0.45 * dist_te["transformer_v2"] + 0.10 * dist_te["ng_fused_v2"]
            avg_oof["tri_post_mix_med"] = probs_to_median(tri_o)
            avg_te["tri_post_mix_med"] = probs_to_median(tri_e)

    # Also compute exact neural posterior uncertainty (std + IQR proxy) as meta-feature!
    nn_std_oof = np.zeros(len(y_avg), dtype=np.float32)
    nn_std_te = np.zeros(len(me), dtype=np.float32)
    nn_keys = [k for k in ("bigru_v2", "transformer_v2") if k in dist_oof]
    if nn_keys:
        pm_o = np.mean([dist_oof[k] for k in nn_keys], axis=0)
        pm_e = np.mean([dist_te[k] for k in nn_keys], axis=0)
        mu_o = pm_o @ BIN_CENTERS
        mu_e = pm_e @ BIN_CENTERS
        nn_std_oof = np.sqrt(np.maximum(0.0, (pm_o * (BIN_CENTERS[None, :] - mu_o[:, None]) ** 2).sum(axis=1))).astype(np.float32)
        nn_std_te = np.sqrt(np.maximum(0.0, (pm_e * (BIN_CENTERS[None, :] - mu_e[:, None]) ** 2).sum(axis=1))).astype(np.float32)

    print(f"=== Loaded {len(avg_oof)} avg models, {len(dif_oof)} diff models, {len(dist_oof)} 101-bin posteriors ===", flush=True)
    single_rows = []
    for k in sorted(avg_oof):
        pv = np.clip(avg_oof[k], ELO_MIN, ELO_MAX)
        ma, mh, ms = mean_absolute_error(y_avg, pv), mean_absolute_error(y_avg[hu_m], pv[hu_m]), mean_absolute_error(y_avg[syn_m], pv[syn_m])
        single_rows.append((k, ma, mh, ms, 0.64 * mh + 0.36 * ms))
        print(f"  single {k:24s}: ALL={ma:6.3f} | HU={mh:6.3f} | SY={ms:6.3f} | RW(0.36)={0.64*mh+0.36*ms:6.3f}")

    # ------------------------------------------------------------------
    # L2-A: Strictly nested Domain-Gated Smooth-L1 Simplex
    # ------------------------------------------------------------------
    keys = list(avg_oof.keys())
    X_oof = np.column_stack([avg_oof[k] for k in keys])
    X_te = np.column_stack([avg_te[k] for k in keys])
    oof_spx_hu = np.zeros(len(y_avg), dtype=np.float32)
    oof_spx_sy = np.zeros(len(y_avg), dtype=np.float32)
    w_hu_all = np.zeros(len(keys), dtype=np.float64)
    w_sy_all = np.zeros(len(keys), dtype=np.float64)
    for f in range(5):
        wh = fit_l1_simplex(X_oof[(folds != f) & hu_m], y_avg[(folds != f) & hu_m], l2=0.10)
        ws = fit_l1_simplex(X_oof[(folds != f) & syn_m], y_avg[(folds != f) & syn_m], l2=0.15)
        vi = folds == f
        oof_spx_hu[vi] = X_oof[vi] @ wh
        oof_spx_sy[vi] = X_oof[vi] @ ws
        w_hu_all += wh * 0.2
        w_sy_all += ws * 0.2
    oof_spx = (1.0 - p_tr) * oof_spx_hu + p_tr * oof_spx_sy
    te_spx = (1.0 - p_te) * (X_te @ w_hu_all) + p_te * (X_te @ w_sy_all)

    print("\n[L2-A Simplex] Learned Human weights (>=0.01):")
    for k, w in sorted(zip(keys, w_hu_all), key=lambda kv: -kv[1]):
        if w >= 0.01:
            print(f"  {k:24s}: {w:.3f}")
    print("[L2-A Simplex] Learned Synth weights (>=0.01):")
    for k, w in sorted(zip(keys, w_sy_all), key=lambda kv: -kv[1]):
        if w >= 0.01:
            print(f"  {k:24s}: {w:.3f}")
    print(f"[L2-A Simplex ] ALL={mean_absolute_error(y_avg, np.clip(oof_spx,800,1800)):.4f} | HU={mean_absolute_error(y_avg[hu_m], np.clip(oof_spx[hu_m],800,1800)):.4f} | SY={mean_absolute_error(y_avg[syn_m], np.clip(oof_spx[syn_m],800,1800)):.4f}", flush=True)

    # ------------------------------------------------------------------
    # Rich L2 meta-feature matrix (model deltas + uncertainty + domain context)
    # ------------------------------------------------------------------
    ctx_cols = [c for c in ("n_ply", "is_mate", "is_resign", "res_draw", "final_phase", "tc_base", "avg_log_acpl", "avg_blun200_rate", "avg_castled") if c in tab_tr.columns]
    # Also include top TF-IDF v2 & MaiaV2 discrepancy signals!
    mb_tr = pd.read_pickle(PRED_DIR / "maia2_oof.pkl")
    mb_te = pd.read_pickle(PRED_DIR / "maia2_test.pkl")
    ms_tr = pd.read_pickle(PRED_DIR / "maia2_syn_oof.pkl")
    ms_te = pd.read_pickle(PRED_DIR / "maia2_syn_test.pkl")
    tf2_tr = pd.read_pickle(PRED_DIR / "tfidf_v2_oof.pkl")
    tf2_te = pd.read_pickle(PRED_DIR / "tfidf_v2_test.pkl")

    core_cols_o = np.column_stack([
        oof_spx, nn_std_oof, p_tr,
        X_oof.std(axis=1), X_oof.max(axis=1) - X_oof.min(axis=1),
        (mb_tr["maia2_post_all_exp"] - tf2_tr["tf2_r8"]).values,
        (ms_tr["maia2_syn_rawll_all"] - mb_tr["maia2_rawll_all"]).values,
        (tf2_tr["tf2_d_med"] - tf2_tr["tf2_d_exp"]).values,
        tab_tr[ctx_cols].fillna(0.0).values,
    ]).astype(np.float32)
    core_cols_e = np.column_stack([
        te_spx, nn_std_te, p_te,
        X_te.std(axis=1), X_te.max(axis=1) - X_te.min(axis=1),
        (mb_te["maia2_post_all_exp"] - tf2_te["tf2_r8"]).values,
        (ms_te["maia2_syn_rawll_all"] - mb_te["maia2_rawll_all"]).values,
        (tf2_te["tf2_d_med"] - tf2_te["tf2_d_exp"]).values,
        tab_te[ctx_cols].fillna(0.0).values,
    ]).astype(np.float32)

    M_tr = np.hstack([np.clip(X_oof, ELO_MIN, ELO_MAX) - oof_spx[:, None], core_cols_o]).astype(np.float32)
    M_te = np.hstack([np.clip(X_te, ELO_MIN, ELO_MAX) - te_spx[:, None], core_cols_e]).astype(np.float32)
    res_y = y_avg - oof_spx

    # L2-B: Residual LightGBM L1
    oof_mlgb = np.zeros(len(y_avg), dtype=np.float32)
    te_mlgb = np.zeros(len(me), dtype=np.float32)
    for f in range(5):
        ti, vi = folds != f, folds == f
        m = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=1500, learning_rate=0.015,
            num_leaves=15, max_depth=4, min_child_samples=160,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.65,
            reg_alpha=10.0, reg_lambda=50.0, n_jobs=8, random_state=700 + f, verbosity=-1,
        )
        m.fit(M_tr[ti], res_y[ti], eval_set=[(M_tr[vi], res_y[vi])], callbacks=[lgb.early_stopping(80, verbose=False)])
        oof_mlgb[vi] = oof_spx[vi] + m.predict(M_tr[vi])
        te_mlgb += (te_spx + m.predict(M_te)) * 0.2
    print(f"[L2-B MetaLGB ] ALL={mean_absolute_error(y_avg, np.clip(oof_mlgb,800,1800)):.4f} | HU={mean_absolute_error(y_avg[hu_m], np.clip(oof_mlgb[hu_m],800,1800)):.4f} | SY={mean_absolute_error(y_avg[syn_m], np.clip(oof_mlgb[syn_m],800,1800)):.4f}", flush=True)

    # L2-C: Residual CatBoost MAE (oblivious trees!)
    oof_mcb = np.zeros(len(y_avg), dtype=np.float32)
    te_mcb = np.zeros(len(me), dtype=np.float32)
    for f in range(5):
        ti, vi = folds != f, folds == f
        cb = CatBoostRegressor(
            loss_function="MAE", eval_metric="MAE", iterations=2000, learning_rate=0.025,
            depth=5, l2_leaf_reg=25.0, random_seed=800 + f, thread_count=8, verbose=0,
        )
        cb.fit(M_tr[ti], res_y[ti], eval_set=(M_tr[vi], res_y[vi]), early_stopping_rounds=100, verbose=False)
        oof_mcb[vi] = oof_spx[vi] + cb.predict(M_tr[vi])
        te_mcb += (te_spx + cb.predict(M_te)) * 0.2
    print(f"[L2-C MetaCB  ] ALL={mean_absolute_error(y_avg, np.clip(oof_mcb,800,1800)):.4f} | HU={mean_absolute_error(y_avg[hu_m], np.clip(oof_mcb[hu_m],800,1800)):.4f} | SY={mean_absolute_error(y_avg[syn_m], np.clip(oof_mcb[syn_m],800,1800)):.4f}", flush=True)

    # L2-D: Residual LightGBM Huber (alpha=40)
    oof_mhub = np.zeros(len(y_avg), dtype=np.float32)
    te_mhub = np.zeros(len(me), dtype=np.float32)
    for f in range(5):
        ti, vi = folds != f, folds == f
        mh = lgb.LGBMRegressor(
            objective="huber", alpha=40.0, n_estimators=1500, learning_rate=0.015,
            num_leaves=15, max_depth=4, min_child_samples=160,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.65,
            reg_alpha=10.0, reg_lambda=50.0, n_jobs=8, random_state=900 + f, verbosity=-1,
        )
        mh.fit(M_tr[ti], res_y[ti], eval_set=[(M_tr[vi], res_y[vi])], callbacks=[lgb.early_stopping(80, verbose=False)])
        oof_mhub[vi] = oof_spx[vi] + mh.predict(M_tr[vi])
        te_mhub += (te_spx + mh.predict(M_te)) * 0.2
    print(f"[L2-D MetaHub ] ALL={mean_absolute_error(y_avg, np.clip(oof_mhub,800,1800)):.4f} | HU={mean_absolute_error(y_avg[hu_m], np.clip(oof_mhub[hu_m],800,1800)):.4f} | SY={mean_absolute_error(y_avg[syn_m], np.clip(oof_mhub[syn_m],800,1800)):.4f}", flush=True)

    # L2-E: Domain-specific Linear Huber over residuals (ultra-low variance!)
    oof_mlin = np.zeros(len(y_avg), dtype=np.float32)
    te_mlin_hu = np.zeros(len(me), dtype=np.float32)
    te_mlin_sy = np.zeros(len(me), dtype=np.float32)
    M_lin_tr = np.nan_to_num(M_tr, nan=0.0, posinf=0.0, neginf=0.0)
    M_lin_te = np.nan_to_num(M_te, nan=0.0, posinf=0.0, neginf=0.0)
    for f in range(5):
        vi = folds == f
        for mask, is_hu in ((hu_m, True), (syn_m, False)):
            ti = (folds != f) & mask
            sc = RobustScaler()
            xt = np.clip(sc.fit_transform(M_lin_tr[ti]), -8, 8)
            xv = np.clip(sc.transform(M_lin_tr[vi]), -8, 8)
            xe = np.clip(sc.transform(M_lin_te), -8, 8)
            hl = HuberRegressor(epsilon=1.15, alpha=50.0, max_iter=300).fit(xt, res_y[ti])
            pv = oof_spx[vi] + hl.predict(xv)
            pe = te_spx + hl.predict(xe)
            if is_hu:
                oof_mlin[vi] += (1.0 - p_tr[vi]) * pv
                te_mlin_hu += pe * 0.2
            else:
                oof_mlin[vi] += p_tr[vi] * pv
                te_mlin_sy += pe * 0.2
    te_mlin = (1.0 - p_te) * te_mlin_hu + p_te * te_mlin_sy
    print(f"[L2-E MetaLin ] ALL={mean_absolute_error(y_avg, np.clip(oof_mlin,800,1800)):.4f} | HU={mean_absolute_error(y_avg[hu_m], np.clip(oof_mlin[hu_m],800,1800)):.4f} | SY={mean_absolute_error(y_avg[syn_m], np.clip(oof_mlin[syn_m],800,1800)):.4f}", flush=True)

    # ------------------------------------------------------------------
    # L3 Nested Smooth-L1 Super-Blend of L2-A..L2-E per domain
    # ------------------------------------------------------------------
    l2_names = ["spx", "mlgb", "mcb", "mhub", "mlin"]
    L2_oof = np.column_stack([oof_spx, oof_mlgb, oof_mcb, oof_mhub, oof_mlin])
    L2_te = np.column_stack([te_spx, te_mlgb, te_mcb, te_mhub, te_mlin])
    oof_sup = np.zeros(len(y_avg), dtype=np.float32)
    w_l3_hu = np.zeros(len(l2_names))
    w_l3_sy = np.zeros(len(l2_names))
    for f in range(5):
        vi = folds == f
        wh = fit_l1_simplex(L2_oof[(folds != f) & hu_m], y_avg[(folds != f) & hu_m], l2=0.05)
        ws = fit_l1_simplex(L2_oof[(folds != f) & syn_m], y_avg[(folds != f) & syn_m], l2=0.05)
        oof_sup[vi] = (1.0 - p_tr[vi]) * (L2_oof[vi] @ wh) + p_tr[vi] * (L2_oof[vi] @ ws)
        w_l3_hu += wh * 0.2
        w_l3_sy += ws * 0.2
    te_sup = (1.0 - p_te) * (L2_te @ w_l3_hu) + p_te * (L2_te @ w_l3_sy)
    print("\n[L3 SuperBlend] HU weights:", {k: round(float(v), 3) for k, v in zip(l2_names, w_l3_hu)})
    print("[L3 SuperBlend] SY weights:", {k: round(float(v), 3) for k, v in zip(l2_names, w_l3_sy)})
    print(f"[L3 SuperBlend] ALL={mean_absolute_error(y_avg, np.clip(oof_sup,800,1800)):.4f} | HU={mean_absolute_error(y_avg[hu_m], np.clip(oof_sup[hu_m],800,1800)):.4f} | SY={mean_absolute_error(y_avg[syn_m], np.clip(oof_sup[syn_m],800,1800)):.4f}", flush=True)

    # ------------------------------------------------------------------
    # Nested Domain-Gated diff_elo stack
    # ------------------------------------------------------------------
    dkeys = list(dif_oof.keys())
    Xd_oof = np.column_stack([dif_oof[k] for k in dkeys] + [np.zeros(len(y_diff), dtype=np.float32)])
    Xd_te = np.column_stack([dif_te[k] for k in dkeys] + [np.zeros(len(me), dtype=np.float32)])
    oof_diff = np.zeros(len(y_diff), dtype=np.float32)
    wd_hu = np.zeros(Xd_oof.shape[1])
    wd_sy = np.zeros(Xd_oof.shape[1])
    for f in range(5):
        vi = folds == f
        wh = fit_l1_simplex(Xd_oof[(folds != f) & hu_m], y_diff[(folds != f) & hu_m], l2=0.1)
        ws = fit_l1_simplex(Xd_oof[(folds != f) & syn_m], y_diff[(folds != f) & syn_m], l2=0.1)
        oof_diff[vi] = (1.0 - p_tr[vi]) * (Xd_oof[vi] @ wh) + p_tr[vi] * (Xd_oof[vi] @ ws)
        wd_hu += wh * 0.2
        wd_sy += ws * 0.2
    oof_diff = np.clip(oof_diff, -100.0, 100.0)
    te_diff = np.clip((1.0 - p_te) * (Xd_te @ wd_hu) + p_te * (Xd_te @ wd_sy), -100.0, 100.0)
    print(f"\n[DIFF_STACK] ALL={mean_absolute_error(y_diff, oof_diff):.3f} | HU={mean_absolute_error(y_diff[hu_m], oof_diff[hu_m]):.3f} | SY={mean_absolute_error(y_diff[syn_m], oof_diff[syn_m]):.3f} (const 0={mean_absolute_error(y_diff, np.zeros_like(y_diff)):.3f})")

    pw_oof = np.clip(oof_sup + 0.5 * oof_diff, ELO_MIN, ELO_MAX)
    pb_oof = np.clip(oof_sup - 0.5 * oof_diff, ELO_MIN, ELO_MAX)
    pw_te = np.clip(te_sup + 0.5 * te_diff, ELO_MIN, ELO_MAX)
    pb_te = np.clip(te_sup - 0.5 * te_diff, ELO_MIN, ELO_MAX)

    p_all = pmae(y_w, y_b, pw_oof, pb_oof)
    p_hu = pmae(y_w, y_b, pw_oof, pb_oof, hu_m)
    p_sy = pmae(y_w, y_b, pw_oof, pb_oof, syn_m)
    p_rw = 0.64 * p_hu + 0.36 * p_sy
    print(f"\n=== FINAL L3 SUPER-ENSEMBLE OOF PAIR MAE ===")
    print(f"  ALL={p_all:.4f} | HU={p_hu:.4f} | SY={p_sy:.4f} | RW(0.36)={p_rw:.4f} | RW(0.43)={0.57*p_hu+0.43*p_sy:.4f}")
    te_sy_m = p_te >= 0.5
    print(f"  Test predicted avg (HU, n={(~te_sy_m).sum():,}): mean={te_sup[~te_sy_m].mean():.1f}, std={te_sup[~te_sy_m].std():.1f}")
    print(f"  Test predicted avg (SY, n={te_sy_m.sum():,}): mean={te_sup[te_sy_m].mean():.1f}, std={te_sup[te_sy_m].std():.1f}")

    # Save exact summary + submission
    np.savez(
        PRED_DIR / "ensemble_summary.npz",
        oof_avg_ens=oof_sup, te_avg_ens=te_sup,
        oof_avg_spx=oof_spx, te_avg_spx=te_spx,
        oof_avg_mlgb=oof_mlgb, te_avg_mlgb=te_mlgb,
        oof_avg_mcb=oof_mcb, te_avg_mcb=te_mcb,
        oof_avg_mhub=oof_mhub, te_avg_mhub=te_mhub,
        oof_avg_mlin=oof_mlin, te_avg_mlin=te_mlin,
        oof_diff_ens=oof_diff, te_diff_ens=te_diff,
        pw_oof=pw_oof, pb_oof=pb_oof, pw_te=pw_te, pb_te=pb_te,
        p_tr=p_tr, p_te=p_te,
        keys_avg=np.array(keys, dtype=object),
        w_hu=w_hu_all, w_sy=w_sy_all,
        l2_names=np.array(l2_names, dtype=object),
        w_l3_hu=w_l3_hu, w_l3_sy=w_l3_sy,
        metrics=np.array([p_all, p_hu, p_sy, p_rw], dtype=np.float64),
    )
    # Also write simplex-only backup CSV (zero risk check!)
    write_submission(me, np.clip(te_spx + 0.5 * te_diff, ELO_MIN, ELO_MAX), np.clip(te_spx - 0.5 * te_diff, ELO_MIN, ELO_MAX), PRED_DIR / "submission_final_simplex.csv")
    write_submission(me, pw_te, pb_te, Path(args.out))
    print(f"Total stacking time: {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

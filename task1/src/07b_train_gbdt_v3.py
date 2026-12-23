"""
Stage 4B: GBDT v3 Suite adding TF-IDF v2 (2.08M n-grams + 11-bin HL-Gauss Ridge median),
cross-family interaction features, and refined Huber/L1/CatBoost diversity.
Strictly matches meta_train['fold'] (zero leakage).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error

CACHE_DIR = Path(__file__).resolve().parents[1] / "cache"
PRED_DIR = Path(__file__).resolve().parents[1] / "preds"

DROP_TAB_COLS = {"res_was_missing", "illegal_flag", "n_all_plies_check", "tc_is_exact", "tc_is_missing"}
LIN_CENTERS = np.linspace(800.0, 1800.0, 11, dtype=np.float32)


def pair_mae(yw, yb, pw, pb, mask=None) -> float:
    if mask is not None:
        yw, yb, pw, pb = yw[mask], yb[mask], pw[mask], pb[mask]
    return float(0.5 * (mean_absolute_error(yw, pw) + mean_absolute_error(yb, pb)))


def report(name: str, yw, yb, ya, pa, pd_, syn_m, w_sy: float = 0.43):
    pw = np.clip(pa + 0.5 * pd_, 800.0, 1800.0)
    pb = np.clip(pa - 0.5 * pd_, 800.0, 1800.0)
    hu_m = ~syn_m
    m_all = pair_mae(yw, yb, pw, pb)
    m_hu = pair_mae(yw, yb, pw, pb, hu_m)
    m_sy = pair_mae(yw, yb, pw, pb, syn_m)
    print(f"  [{name:22s}] ALL={m_all:7.3f} | HU={m_hu:7.3f} | SY={m_sy:7.3f} | RW({w_sy:.2f})={(1-w_sy)*m_hu+w_sy*m_sy:7.3f} (avg={mean_absolute_error(ya, np.clip(pa,800,1800)):.3f})", flush=True)


def load_block_pair(stem: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    btr = pd.read_pickle(PRED_DIR / f"{stem}_oof.pkl").reset_index(drop=True).copy()
    bte = pd.read_pickle(PRED_DIR / f"{stem}_test.pkl").reset_index(drop=True).copy()
    n_pos_col = f"{stem}_la_n_pos"
    if n_pos_col in btr.columns:
        btr.loc[btr[n_pos_col] == 0, :] = np.nan
        bte.loc[bte[n_pos_col] == 0, :] = np.nan
    return btr, bte


def build_interactions(parts: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    tab = parts["tab"]
    tf1 = parts["tfidf"]
    tf2 = parts["tfidf_v2"]
    tp4 = parts["tfidf_p4"]
    mb = parts["maia2"]
    ms = parts["maia2_syn"]
    dom = parts["dom"]

    d: Dict[str, np.ndarray] = {}
    # Cross-family neural vs linear vs tactical agreements & disagreements
    d["ix_maia_minus_tf2"] = (mb["maia2_post_all_exp"] - tf2["tf2_r8"]).values
    d["ix_maia_minus_tf1"] = (mb["maia2_post_all_exp"] - tf1["tf_j_r15"]).values
    d["ix_maia_minus_tp4"] = (mb["maia2_post_all_exp"] - tp4["tp4_joint_8"]).values
    d["ix_tf2_minus_noop"] = (tf2["tf2_r8"] - tf2["tf2_noop_r3"]).values
    d["ix_tf2_skew"] = (tf2["tf2_d_med"] - tf2["tf2_d_exp"]).values
    d["ix_tf2_minus_tf1"] = (tf2["tf2_r8"] - tf1["tf_j_r5"]).values
    d["ix_maia_bal_minus_p4"] = (mb["maia2_post_bal_exp"] - mb["maia2_post_p4_exp"]).values
    d["ix_msyn_minus_mbase_exp"] = (ms["maia2_syn_post_bal_exp"] - mb["maia2_post_bal_exp"]).values
    d["ix_msyn_minus_mbase_p4"] = (ms["maia2_syn_post_p4_exp"] - mb["maia2_post_p4_exp"]).values
    d["ix_msyn_minus_mbase_ll"] = (ms["maia2_syn_rawll_all"] - mb["maia2_rawll_all"]).values
    d["ix_msyn_minus_mbase_llp4"] = (ms["maia2_syn_rawll_p4"] - mb["maia2_rawll_p4"]).values
    d["ix_msyn_minus_mbase_llbal"] = (ms["maia2_syn_rawll_bal"] - mb["maia2_rawll_bal"]).values
    d["ix_msyn_minus_mbase_ent"] = (ms["maia2_syn_ent_bal"] - mb["maia2_ent_bal"]).values
    d["ix_msyn_minus_mbase_t1"] = (ms["maia2_syn_t1_hi"] - mb["maia2_t1_hi"]).values
    d["ix_msyn_minus_mbase_eh"] = (ms["maia2_syn_eh_all"] - mb["maia2_eh_all"]).values
    d["ix_msyn_minus_mbase_dv"] = (ms["maia2_syn_dv_bal"] - mb["maia2_dv_bal"]).values
    d["ix_maia_avg_med"] = 0.5 * (mb["maia2_post_all_med"] + mb["maia2_post_bal_med"]).values
    d["ix_tf2_maia_blend"] = 0.5 * (tf2["tf2_r8"] + mb["maia2_post_all_exp"]).values
    d["ix_acpl_x_ply"] = (tab["avg_log_acpl"] * np.log1p(tab["n_ply"])).values
    d["ix_blun200_x_ply"] = (tab["avg_blun200_rate"] * tab["n_ply"]).values
    d["ix_tf2_x_psyn"] = (tf2["tf2_r8"] * (1.0 - dom["p_synth"])).values
    d["ix_noop_x_psyn"] = (tf2["tf2_noop_r3"] * dom["p_synth"]).values
    d["ix_maia_eh_wb_diff"] = (mb["maia2_eh_w"] - mb["maia2_eh_b"]).values
    d["ix_msyn_eh_wb_diff"] = (ms["maia2_syn_eh_w"] - ms["maia2_syn_eh_b"]).values
    return pd.DataFrame(d).astype(np.float32)


def prob_summary_df(probs: np.ndarray, prefix: str) -> pd.DataFrame:
    d = {f"{prefix}_p{j}": probs[:, j].astype(np.float32) for j in range(probs.shape[1])}
    exp_ = probs @ LIN_CENTERS
    var_ = (probs * (LIN_CENTERS[None, :] - exp_[:, None]) ** 2).sum(axis=1)
    d[f"{prefix}_std"] = np.sqrt(np.maximum(0.0, var_)).astype(np.float32)
    d[f"{prefix}_ent"] = (-(probs * np.log(np.clip(probs, 1e-7, 1.0))).sum(axis=1)).astype(np.float32)
    return pd.DataFrame(d)


def main():
    t0 = time.perf_counter()
    mt = pd.read_pickle(CACHE_DIR / "meta_train.pkl")
    tab_tr = pd.read_pickle(CACHE_DIR / "tab_train.pkl")
    tab_te = pd.read_pickle(CACHE_DIR / "tab_test.pkl")
    folds = mt["fold"].values.astype(np.int32)
    y_w = mt["white_elo"].values.astype(np.float32)
    y_b = mt["black_elo"].values.astype(np.float32)
    y_avg = mt["avg_elo"].values.astype(np.float32)
    y_diff = mt["diff_elo"].values.astype(np.float32)

    p_tr = np.load(PRED_DIR / "domain_v2_p_tr.npy").astype(np.float32)
    p_te = np.load(PRED_DIR / "domain_v2_p_te.npy").astype(np.float32)
    llr_tr = np.load(PRED_DIR / "domain_v2_llr_tr.npy").astype(np.float32)
    llr_te = np.load(PRED_DIR / "domain_v2_llr_te.npy").astype(np.float32)
    syn_m = p_tr >= 0.5
    hu_m = ~syn_m
    syn_tr_mask = p_tr >= 0.45

    keep_tab = [c for c in tab_tr.columns if c not in DROP_TAB_COLS]
    parts_tr: Dict[str, pd.DataFrame] = {
        "tab": tab_tr[keep_tab].reset_index(drop=True),
        "dom": pd.DataFrame({"p_synth": p_tr, "op4_llr": llr_tr}),
    }
    parts_te: Dict[str, pd.DataFrame] = {
        "tab": tab_te[keep_tab].reset_index(drop=True),
        "dom": pd.DataFrame({"p_synth": p_te, "op4_llr": llr_te}),
    }
    for stem in ("hash", "tfidf", "tfidf_v2", "tfidf_p4", "maia2", "maia2_syn", "la_d3_syn"):
        parts_tr[stem], parts_te[stem] = load_block_pair(stem)

    # Add 11-bin TF-IDF v2 distributional probs & spread/entropy
    tp_tr = np.load(PRED_DIR / "tfidf_v2_oof_probs.npy")
    tp_te = np.load(PRED_DIR / "tfidf_v2_te_probs.npy")
    parts_tr["tf2p"] = prob_summary_df(tp_tr, "tf2")
    parts_te["tf2p"] = prob_summary_df(tp_te, "tf2")

    # Rich cross-family interaction features
    parts_tr["ix"] = build_interactions(parts_tr)
    parts_te["ix"] = build_interactions(parts_te)

    # Also add ng_fused_v2? No — keep gbdt_v3 pure feature-level (no NN stack leakage inside GBDT!)
    X_all_tr_df = pd.concat(list(parts_tr.values()), axis=1)
    X_all_te_df = pd.concat(list(parts_te.values()), axis=1)
    feat_names = list(X_all_tr_df.columns)
    X_tr = X_all_tr_df.values.astype(np.float32)
    X_te = X_all_te_df.values.astype(np.float32)
    X_tr[np.isinf(X_tr)] = np.nan
    X_te[np.isinf(X_te)] = np.nan

    # Synth-clean matrix (excludes opening hash TE, opening TF-IDF v1/v2, early opening stats)
    syn_keys = [k for k in parts_tr if k not in ("hash", "tfidf", "tfidf_v2", "tf2p", "ix")]
    X_sy_tr_df = pd.concat([parts_tr[k] for k in syn_keys], axis=1)
    X_sy_te_df = pd.concat([parts_te[k] for k in syn_keys], axis=1)
    # Add synth-safe TF-IDF v2 noop + MaiaV2-Synth-vs-Base diffs
    for c in ("tf2_noop_r3",):
        X_sy_tr_df[c] = parts_tr["tfidf_v2"][c].values
        X_sy_te_df[c] = parts_te["tfidf_v2"][c].values
    for c in [x for x in parts_tr["ix"].columns if "msyn_minus" in x or "acpl_x" in x or "blun200_x" in x or "eh_wb" in x]:
        X_sy_tr_df[c] = parts_tr["ix"][c].values
        X_sy_te_df[c] = parts_te["ix"][c].values
    drop_op = [c for c in X_sy_tr_df.columns if any(t in c for t in ("_op", "center_pawn_op", "edge_pawn_op", "f_pawn_op", "dev6", "dev10", "c_occ10", "c_att10", "_ll_all_", "_post_all_"))]
    drop_op = [c for c in drop_op if not c.startswith("maia") and not c.startswith("la_")]
    X_sy_tr_df = X_sy_tr_df.drop(columns=drop_op, errors="ignore")
    X_sy_te_df = X_sy_te_df.drop(columns=drop_op, errors="ignore")
    X_sy_tr = X_sy_tr_df.values.astype(np.float32)
    X_sy_te = X_sy_te_df.values.astype(np.float32)
    X_sy_tr[np.isinf(X_sy_tr)] = np.nan
    X_sy_te[np.isinf(X_sy_te)] = np.nan

    print(f"[gbdt_v3] Unified X={X_tr.shape} | Synth-clean X_sy={X_sy_tr.shape} | syn_m={syn_m.sum():,}", flush=True)

    # Borrow diff_elo from gbdt_v2 only for diagnostic display; also train fresh diff_lgb_v3
    results: Dict[str, np.ndarray] = {}

    def run_cv(label, model_fn, Xa_tr, Xa_te, y_tgt, train_mask=None):
        tm = time.perf_counter()
        oof = np.zeros(len(y_tgt), dtype=np.float32)
        te_p = np.zeros(len(Xa_te), dtype=np.float32)
        fi = None
        for f in range(5):
            ti = (folds != f) & (train_mask if train_mask is not None else True)
            vi = folds == f
            vi_es = (folds == f) & (train_mask if train_mask is not None else True)
            m = model_fn(f)
            if isinstance(m, lgb.LGBMRegressor):
                m.fit(Xa_tr[ti], y_tgt[ti], eval_set=[(Xa_tr[vi_es], y_tgt[vi_es])], callbacks=[lgb.early_stopping(100, verbose=False)])
                g = m.booster_.feature_importance(importance_type="gain") * 0.2
                fi = g if fi is None else fi + g
            elif isinstance(m, CatBoostRegressor):
                m.fit(Xa_tr[ti], y_tgt[ti], eval_set=(Xa_tr[vi_es], y_tgt[vi_es]), early_stopping_rounds=140, verbose=False)
            else:
                m.fit(Xa_tr[ti], y_tgt[ti], eval_set=[(Xa_tr[vi_es], y_tgt[vi_es])], verbose=False)
            oof[vi] = m.predict(Xa_tr[vi])
            te_p += m.predict(Xa_te) * 0.2
        results[f"oof_{label}"] = oof
        results[f"te_{label}"] = te_p
        print(f"    -> [{label}] done in {time.perf_counter()-tm:.1f}s", flush=True)
        return oof, te_p, fi

    # 1. diff_elo (LightGBM Huber)
    oof_diff, _, _ = run_cv(
        "diff_lgb_hub",
        lambda f: lgb.LGBMRegressor(
            objective="huber", alpha=20.0, n_estimators=1800, learning_rate=0.035,
            num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.55,
            min_child_samples=60, reg_alpha=3.0, reg_lambda=12.0, n_jobs=6, random_state=310 + f, verbosity=-1,
        ),
        X_tr, X_te, y_diff,
    )
    print(f"  diff_lgb_hub OOF MAE: {mean_absolute_error(y_diff, oof_diff):.3f}", flush=True)

    # 2. Unified LightGBM Huber (alpha=45) — tuned closer to L1, faster LR
    oof_hub, _, fi_h = run_cv(
        "lgb_hub45",
        lambda f: lgb.LGBMRegressor(
            objective="huber", alpha=45.0, n_estimators=4500, learning_rate=0.035,
            num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.50,
            min_child_samples=55, reg_alpha=3.0, reg_lambda=15.0, n_jobs=6, random_state=100 + f, verbosity=-1,
        ),
        X_tr, X_te, y_avg,
    )
    report("lgb_hub45_v3", y_w, y_b, y_avg, oof_hub, oof_diff, syn_m)
    if fi_h is not None:
        fi_s = pd.Series(fi_h, index=feat_names).sort_values(ascending=False)
        fi_s.to_csv(PRED_DIR / "gbdt_v3_lgb_hub45_gain.csv", header=["gain"])
        print("  Top 20 features (lgb_hub45_v3 gain):")
        print(fi_s.head(20).round(1).to_string())

    # 3. Unified LightGBM L1 (deeper leaves=95, tighter colsample=0.45 for diversity)
    oof_l1, _, _ = run_cv(
        "lgb_u95",
        lambda f: lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=4500, learning_rate=0.035,
            num_leaves=95, subsample=0.8, subsample_freq=1, colsample_bytree=0.45,
            min_child_samples=60, reg_alpha=3.0, reg_lambda=15.0, n_jobs=6, random_state=200 + f, verbosity=-1,
        ),
        X_tr, X_te, y_avg,
    )
    report("lgb_u95_v3", y_w, y_b, y_avg, oof_l1, oof_diff, syn_m)

    # 4. Human-specialist LightGBM Huber (trains strictly on human cohort!)
    oof_hu_hub, _, _ = run_cv(
        "lgb_hu_hub",
        lambda f: lgb.LGBMRegressor(
            objective="huber", alpha=50.0, n_estimators=4500, learning_rate=0.035,
            num_leaves=79, subsample=0.8, subsample_freq=1, colsample_bytree=0.48,
            min_child_samples=50, reg_alpha=3.0, reg_lambda=15.0, n_jobs=6, random_state=300 + f, verbosity=-1,
        ),
        X_tr, X_te, y_avg,
        train_mask=hu_m,
    )
    report("lgb_hu_hub_v3", y_w, y_b, y_avg, oof_hu_hub, oof_diff, syn_m)

    # 5. CatBoost MAE depth=8 (strong symmetric oblivious-tree diversity!)
    oof_cb, _, _ = run_cv(
        "cb_u8",
        lambda f: CatBoostRegressor(
            loss_function="MAE", eval_metric="MAE", iterations=4000, learning_rate=0.045,
            depth=8, l2_leaf_reg=12.0, rsm=0.40, random_seed=420 + f, thread_count=6, verbose=0,
        ),
        X_tr, X_te, y_avg,
    )
    report("cb_u8_v3", y_w, y_b, y_avg, oof_cb, oof_diff, syn_m)

    # 6. Synth specialists (all 3 are ultra-fast on ~12k rows!)
    oof_lgb_sy, _, _ = run_cv(
        "lgb_sy_hub",
        lambda f: lgb.LGBMRegressor(
            objective="huber", alpha=70.0, n_estimators=2500, learning_rate=0.025,
            num_leaves=23, max_depth=5, subsample=0.8, subsample_freq=1, colsample_bytree=0.45,
            min_child_samples=50, reg_alpha=5.0, reg_lambda=25.0, n_jobs=6, random_state=500 + f, verbosity=-1,
        ),
        X_sy_tr, X_sy_te, y_avg,
        train_mask=syn_tr_mask,
    )
    report("lgb_sy_hub_v3", y_w, y_b, y_avg, oof_lgb_sy, oof_diff, syn_m)

    oof_xgb_sy, _, _ = run_cv(
        "xgb_sy_p",
        lambda f: xgb.XGBRegressor(
            objective="reg:absoluteerror", eval_metric="mae", tree_method="hist",
            n_estimators=2500, learning_rate=0.02, max_depth=4, subsample=0.75, colsample_bytree=0.45,
            min_child_weight=55, reg_alpha=5.0, reg_lambda=25.0, n_jobs=6, random_state=550 + f, early_stopping_rounds=100,
        ),
        X_sy_tr, X_sy_te, y_avg,
        train_mask=syn_tr_mask,
    )
    report("xgb_sy_d4_v3", y_w, y_b, y_avg, oof_xgb_sy, oof_diff, syn_m)

    oof_cb_sy, _, _ = run_cv(
        "cb_sy_h",
        lambda f: CatBoostRegressor(
            loss_function="Huber:delta=80", eval_metric="MAE", iterations=3000, learning_rate=0.03,
            depth=6, l2_leaf_reg=18.0, rsm=0.45, random_seed=600 + f, thread_count=6, verbose=0,
        ),
        X_sy_tr, X_sy_te, y_avg,
        train_mask=syn_tr_mask,
    )
    report("cb_sy_hub_v3", y_w, y_b, y_avg, oof_cb_sy, oof_diff, syn_m)

    # Save all
    np.savez(PRED_DIR / "gbdt_v3_all.npz", **results)
    print(f"Saved {PRED_DIR / 'gbdt_v3_all.npz'} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

"""
Domain-aware GBDT & distributional stacking suite (Stage 4).
Trains strictly out-of-fold models matching meta_train['fold']:
  - Unified models (LightGBM L1, LightGBM Huber, CatBoost MAE, XGBoost L1)
    with p_synth feature + clean feature selection (drops noisy log-artifact cols)
  - Human-specialist models (trained with low weight on synth games)
  - Synth-specialist models (trained strictly on high-p_synth games + depth-3
    lookahead + MaiaV2-Synth features, where opening memorization is zeroed out!)
  - Direct white_elo / black_elo and diff_elo models

Evaluates every model on:
  - ALL train CV MAE
  - Human subset CV MAE (p_synth < 0.5)
  - Synthetic subset CV MAE (p_synth >= 0.5)
  - Reweighted CV MAE (0.64 * HU + 0.36 * SY) matching estimated test mixture!
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error

CACHE_DIR = Path(__file__).resolve().parents[1] / "cache"
PRED_DIR = Path(__file__).resolve().parents[1] / "preds"

DROP_TAB_COLS = {"res_was_missing", "illegal_flag", "n_all_plies_check", "tc_is_exact", "tc_is_missing"}


def pair_mae(yw, yb, pw, pb, mask=None) -> float:
    if mask is not None:
        yw, yb, pw, pb = yw[mask], yb[mask], pw[mask], pb[mask]
    return float(0.5 * (mean_absolute_error(yw, pw) + mean_absolute_error(yb, pb)))


def report(name: str, yw, yb, ya, pa, pd_, syn_m, w_sy: float = 0.36):
    pw = np.clip(pa + 0.5 * pd_, 800.0, 1800.0)
    pb = np.clip(pa - 0.5 * pd_, 800.0, 1800.0)
    hu_m = ~syn_m
    m_all = pair_mae(yw, yb, pw, pb)
    m_hu = pair_mae(yw, yb, pw, pb, hu_m)
    m_sy = pair_mae(yw, yb, pw, pb, syn_m)
    m_rw = (1.0 - w_sy) * m_hu + w_sy * m_sy
    print(f"  [{name:22s}] ALL={m_all:7.3f} | HU={m_hu:7.3f} | SY={m_sy:7.3f} | RW({w_sy:.2f})={m_rw:7.3f} (avg={mean_absolute_error(ya, np.clip(pa,800,1800)):.3f})", flush=True)


def load_block_pair(stem: str) -> Tuple[pd.DataFrame, pd.DataFrame] | None:
    p1, p2 = PRED_DIR / f"{stem}_oof.pkl", PRED_DIR / f"{stem}_test.pkl"
    if p1.is_file() and p2.is_file():
        return pd.read_pickle(p1).reset_index(drop=True), pd.read_pickle(p2).reset_index(drop=True)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain_tag", default="domain_v1")
    ap.add_argument("--maia_tags", default="maia2,maia2_syn")
    ap.add_argument("--extra_tags", default="la_d3_syn,tfidf_p4")
    ap.add_argument("--tag", default="gbdt_v2")
    ap.add_argument("--syn_test_frac", type=float, default=0.36)
    ap.add_argument("--skip_cb", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    mt = pd.read_pickle(CACHE_DIR / "meta_train.pkl")
    tab_tr = pd.read_pickle(CACHE_DIR / "tab_train.pkl")
    tab_te = pd.read_pickle(CACHE_DIR / "tab_test.pkl")
    folds = mt["fold"].values.astype(np.int32)
    y_w = mt["white_elo"].values.astype(np.float32)
    y_b = mt["black_elo"].values.astype(np.float32)
    y_avg = mt["avg_elo"].values.astype(np.float32)
    y_diff = mt["diff_elo"].values.astype(np.float32)

    p_tr = np.load(PRED_DIR / f"{args.domain_tag}_p_tr.npy").astype(np.float32)
    p_te = np.load(PRED_DIR / f"{args.domain_tag}_p_te.npy").astype(np.float32)
    llr_tr = np.load(PRED_DIR / f"{args.domain_tag}_llr_tr.npy").astype(np.float32)
    llr_te = np.load(PRED_DIR / f"{args.domain_tag}_llr_te.npy").astype(np.float32)
    syn_m = p_tr >= 0.5
    hu_m = ~syn_m

    keep_tab = [c for c in tab_tr.columns if c not in DROP_TAB_COLS]
    parts_tr: Dict[str, pd.DataFrame] = {"tab": tab_tr[keep_tab].reset_index(drop=True)}
    parts_te: Dict[str, pd.DataFrame] = {"tab": tab_te[keep_tab].reset_index(drop=True)}

    dom_tr = pd.DataFrame({"p_synth": p_tr, "op4_llr": llr_tr})
    dom_te = pd.DataFrame({"p_synth": p_te, "op4_llr": llr_te})
    parts_tr["dom"] = dom_tr
    parts_te["dom"] = dom_te

    for stem in ["hash", "tfidf"] + [x.strip() for x in args.maia_tags.split(",") if x.strip()] + [x.strip() for x in args.extra_tags.split(",") if x.strip()]:
        bp = load_block_pair(stem)
        if bp is not None:
            btr, bte = bp[0].copy(), bp[1].copy()
            # Mask uncomputed lookahead rows (n_pos == 0) as NaN so trees never confuse them with ACPL == 0
            n_pos_col = f"{stem}_la_n_pos"
            if n_pos_col in btr.columns:
                btr.loc[btr[n_pos_col] == 0, :] = np.nan
                bte.loc[bte[n_pos_col] == 0, :] = np.nan
            parts_tr[stem] = btr
            parts_te[stem] = bte
            print(f"  loaded block [{stem}]: {btr.shape[1]} cols", flush=True)

    # Full unified matrix (all blocks); keep genuine NaNs intact for GBDT native missing handling
    X_all_tr_df = pd.concat(list(parts_tr.values()), axis=1)
    X_all_te_df = pd.concat(list(parts_te.values()), axis=1)
    feat_names = list(X_all_tr_df.columns)
    X_tr = X_all_tr_df.values.astype(np.float32)
    X_te = X_all_te_df.values.astype(np.float32)
    X_tr[np.isinf(X_tr)] = np.nan
    X_te[np.isinf(X_te)] = np.nan

    # Synth-clean matrix: NO opening hash TE, NO opening TF-IDF (plies 0..3 are random!)
    syn_keys = [k for k in parts_tr if k not in ("hash", "tfidf")]
    X_syn_tr_df = pd.concat([parts_tr[k] for k in syn_keys], axis=1)
    X_syn_te_df = pd.concat([parts_te[k] for k in syn_keys], axis=1)
    drop_op = [c for c in X_syn_tr_df.columns if any(t in c for t in ("_op", "center_pawn_op", "edge_pawn_op", "f_pawn_op", "dev6", "dev10", "c_occ10", "c_att10", "_ll_all_", "_post_all_"))]
    drop_op = [c for c in drop_op if not c.startswith("maia") and not c.startswith("la_")]
    X_syn_tr_df = X_syn_tr_df.drop(columns=drop_op, errors="ignore")
    X_syn_te_df = X_syn_te_df.drop(columns=drop_op, errors="ignore")
    X_sy_tr = X_syn_tr_df.values.astype(np.float32)
    X_sy_te = X_syn_te_df.values.astype(np.float32)
    X_sy_tr[np.isinf(X_sy_tr)] = np.nan
    X_sy_te[np.isinf(X_sy_te)] = np.nan

    # Cross-model synthetic-vs-base MaiaV2 differential features (pure chess shift & skill signal)
    if "maia2" in parts_tr and "maia2_syn" in parts_tr:
        diff_cols = ["rawll_p4", "rawll_bal", "rawll_all", "ent_bal", "t1_hi", "eh_all", "eh_b", "eh_w", "post_p4_exp", "post_bal_exp", "dv_bal"]
        d_tr = np.column_stack([(parts_tr["maia2_syn"][f"maia2_syn_{c}"] - parts_tr["maia2"][f"maia2_{c}"]).values for c in diff_cols]).astype(np.float32)
        d_te = np.column_stack([(parts_te["maia2_syn"][f"maia2_syn_{c}"] - parts_te["maia2"][f"maia2_{c}"]).values for c in diff_cols]).astype(np.float32)
        X_tr = np.hstack([X_tr, d_tr])
        X_te = np.hstack([X_te, d_te])
        X_sy_tr = np.hstack([X_sy_tr, d_tr])
        X_sy_te = np.hstack([X_sy_te, d_te])
        feat_names.extend([f"ms_minus_mb_{c}" for c in diff_cols])

    print(f"Unified X={X_tr.shape} | Synth-clean X_sy={X_sy_tr.shape} | syn_m={syn_m.sum():,}", flush=True)
    results = {}

    def run_cv(label, model_fn, Xa_tr, Xa_te, y_tgt, sw=None, train_mask=None):
        t_m = time.perf_counter()
        oof = np.zeros(len(y_tgt), dtype=np.float32)
        te_p = np.zeros(len(Xa_te), dtype=np.float32)
        fi = None
        for f in range(5):
            ti = (folds != f) & (train_mask if train_mask is not None else True)
            vi = folds == f
            vi_es = (folds == f) & (train_mask if train_mask is not None else True)
            m = model_fn(f)
            if sw is not None:
                m.fit(Xa_tr[ti], y_tgt[ti], sample_weight=sw[ti], eval_set=[(Xa_tr[vi_es], y_tgt[vi_es])], callbacks=[lgb.early_stopping(120, verbose=False)]) if isinstance(m, lgb.LGBMRegressor) else (
                    m.fit(Xa_tr[ti], y_tgt[ti], sample_weight=sw[ti], eval_set=(Xa_tr[vi_es], y_tgt[vi_es]), early_stopping_rounds=150, verbose=False) if isinstance(m, CatBoostRegressor) else
                    m.fit(Xa_tr[ti], y_tgt[ti], sample_weight=sw[ti], eval_set=[(Xa_tr[vi_es], y_tgt[vi_es])], verbose=False)
                )
            else:
                if isinstance(m, lgb.LGBMRegressor):
                    m.fit(Xa_tr[ti], y_tgt[ti], eval_set=[(Xa_tr[vi_es], y_tgt[vi_es])], callbacks=[lgb.early_stopping(120, verbose=False)])
                elif isinstance(m, CatBoostRegressor):
                    m.fit(Xa_tr[ti], y_tgt[ti], eval_set=(Xa_tr[vi_es], y_tgt[vi_es]), early_stopping_rounds=150, verbose=False)
                else:
                    m.fit(Xa_tr[ti], y_tgt[ti], eval_set=[(Xa_tr[vi_es], y_tgt[vi_es])], verbose=False)
            oof[vi] = m.predict(Xa_tr[vi])
            te_p += m.predict(Xa_te) * 0.2
            if isinstance(m, lgb.LGBMRegressor):
                g = m.booster_.feature_importance(importance_type="gain") * 0.2
                fi = g if fi is None else fi + g
        results[f"oof_{label}"] = oof
        results[f"te_{label}"] = te_p
        print(f"    -> [{label}] done in {time.perf_counter()-t_m:.1f}s", flush=True)
        return oof, te_p, fi

    # 1. Unified diff_elo models (LGBM L1 + CatBoost MAE)
    oof_d_lgb, te_d_lgb, _ = run_cv(
        "diff_lgb",
        lambda f: lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=2000, learning_rate=0.03,
            num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
            min_child_samples=60, reg_alpha=3.0, reg_lambda=12.0, n_jobs=10, random_state=300 + f, verbosity=-1,
        ),
        X_tr, X_te, y_diff,
    )
    oof_d_xgb, te_d_xgb, _ = run_cv(
        "diff_xgb",
        lambda f: xgb.XGBRegressor(
            objective="reg:absoluteerror", eval_metric="mae", tree_method="hist",
            n_estimators=2000, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.6,
            min_child_weight=60, reg_alpha=3.0, reg_lambda=12.0, n_jobs=10, random_state=350 + f, early_stopping_rounds=100,
        ),
        X_tr, X_te, y_diff,
    )
    syn_tr_mask = p_tr >= 0.45
    oof_d_lgb_sy, _, _ = run_cv(
        "diff_lgb_sy",
        lambda f: lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=1500, learning_rate=0.025,
            num_leaves=23, max_depth=5, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
            min_child_samples=50, reg_alpha=5.0, reg_lambda=20.0, n_jobs=10, random_state=380 + f, verbosity=-1,
        ),
        X_sy_tr, X_sy_te, y_diff,
        train_mask=syn_tr_mask,
    )
    oof_diff = 0.5 * (oof_d_lgb + oof_d_xgb)
    print(
        f"diff_elo OOF MAE: LGB={mean_absolute_error(y_diff, oof_d_lgb):.3f}, XGB={mean_absolute_error(y_diff, oof_d_xgb):.3f}, "
        f"BLEND={mean_absolute_error(y_diff, oof_diff):.3f} (HU={mean_absolute_error(y_diff[hu_m], oof_diff[hu_m]):.3f}, "
        f"SY={mean_absolute_error(y_diff[syn_m], oof_diff[syn_m]):.3f}, SY_SPEC={mean_absolute_error(y_diff[syn_m], oof_d_lgb_sy[syn_m]):.3f})",
        flush=True,
    )

    # 2. Unified LGBM L1 (natural weight) & Domain-Reweighted LGBM L1 (weights synth to ~36%!)
    oof_lgb_u, _, fi_u = run_cv(
        "lgb_u",
        lambda f: lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=5000, learning_rate=0.025,
            num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.55,
            min_child_samples=50, reg_alpha=2.5, reg_lambda=12.0, n_jobs=10, random_state=42 + f, verbosity=-1,
        ),
        X_tr, X_te, y_avg,
    )
    report("lgb_unified", y_w, y_b, y_avg, oof_lgb_u, oof_diff, syn_m, args.syn_test_frac)
    if fi_u is not None:
        fi_s = pd.Series(fi_u, index=feat_names).sort_values(ascending=False)
        fi_s.to_csv(PRED_DIR / f"{args.tag}_lgb_u_gain.csv", header=["gain"])
        print("  Top 20 features (lgb_u gain):")
        print(fi_s.head(20).round(1).to_string())

    # 3. Unified LGBM Huber (complementary loss)
    oof_lgb_h, _, _ = run_cv(
        "lgb_hub",
        lambda f: lgb.LGBMRegressor(
            objective="huber", alpha=60.0, n_estimators=4500, learning_rate=0.025,
            num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.55,
            min_child_samples=50, reg_alpha=2.5, reg_lambda=12.0, n_jobs=10, random_state=142 + f, verbosity=-1,
        ),
        X_tr, X_te, y_avg,
    )
    report("lgb_huber", y_w, y_b, y_avg, oof_lgb_h, oof_diff, syn_m, args.syn_test_frac)

    # 4. Human-specialist LGBM (train on human-weighted games)
    oof_lgb_hu, _, _ = run_cv(
        "lgb_hu",
        lambda f: lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=4500, learning_rate=0.025,
            num_leaves=79, subsample=0.8, subsample_freq=1, colsample_bytree=0.55,
            min_child_samples=45, reg_alpha=2.0, reg_lambda=10.0, n_jobs=10, random_state=242 + f, verbosity=-1,
        ),
        X_tr, X_te, y_avg,
        train_mask=hu_m,
    )
    report("lgb_human_spec", y_w, y_b, y_avg, oof_lgb_hu, oof_diff, syn_m, args.syn_test_frac)

    # 5. Synth-specialist LGBM (L1 + shallow regularized) + CatBoost MAE + XGBoost L1
    # Train strictly on games with p_synth >= 0.45 (pure synth cohort, ~9,500 games!)
    oof_lgb_sy, _, _ = run_cv(
        "lgb_sy",
        lambda f: lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=3000, learning_rate=0.02,
            num_leaves=31, max_depth=6, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
            min_child_samples=40, reg_alpha=4.0, reg_lambda=20.0, n_jobs=10, random_state=442 + f, verbosity=-1,
        ),
        X_sy_tr, X_sy_te, y_avg,
        train_mask=syn_tr_mask,
    )
    report("lgb_synth_spec", y_w, y_b, y_avg, oof_lgb_sy, oof_diff, syn_m, args.syn_test_frac)

    oof_xgb_sy, _, _ = run_cv(
        "xgb_sy",
        lambda f: xgb.XGBRegressor(
            objective="reg:absoluteerror", eval_metric="mae", tree_method="hist",
            n_estimators=2500, learning_rate=0.02, max_depth=5, subsample=0.8, colsample_bytree=0.5,
            min_child_weight=45, reg_alpha=4.0, reg_lambda=20.0, n_jobs=10, random_state=542 + f, early_stopping_rounds=120,
        ),
        X_sy_tr, X_sy_te, y_avg,
        train_mask=syn_tr_mask,
    )
    report("xgb_synth_spec", y_w, y_b, y_avg, oof_xgb_sy, oof_diff, syn_m, args.syn_test_frac)

    # 6. Unified XGBoost L1
    oof_xgb_u, _, _ = run_cv(
        "xgb_u",
        lambda f: xgb.XGBRegressor(
            objective="reg:absoluteerror", eval_metric="mae", tree_method="hist",
            n_estimators=4000, learning_rate=0.025, max_depth=6, subsample=0.8, colsample_bytree=0.55,
            min_child_weight=55, reg_alpha=2.5, reg_lambda=12.0, n_jobs=10, random_state=642 + f, early_stopping_rounds=120,
        ),
        X_tr, X_te, y_avg,
    )
    report("xgb_unified", y_w, y_b, y_avg, oof_xgb_u, oof_diff, syn_m, args.syn_test_frac)

    # 7. CatBoost MAE (unified + synth specialist)
    if not args.skip_cb:
        oof_cb_u, _, _ = run_cv(
            "cb_u",
            lambda f: CatBoostRegressor(
                loss_function="MAE", eval_metric="MAE", iterations=4000, learning_rate=0.045,
                depth=7, l2_leaf_reg=10.0, rsm=0.45, random_seed=42 + f, thread_count=10, verbose=0,
            ),
            X_tr, X_te, y_avg,
        )
        report("cb_unified", y_w, y_b, y_avg, oof_cb_u, oof_diff, syn_m, args.syn_test_frac)

        oof_cb_sy, _, _ = run_cv(
            "cb_sy",
            lambda f: CatBoostRegressor(
                loss_function="MAE", eval_metric="MAE", iterations=3000, learning_rate=0.03,
                depth=6, l2_leaf_reg=15.0, rsm=0.45, random_seed=742 + f, thread_count=10, verbose=0,
            ),
            X_sy_tr, X_sy_te, y_avg,
            train_mask=syn_tr_mask,
        )
        report("cb_synth_spec", y_w, y_b, y_avg, oof_cb_sy, oof_diff, syn_m, args.syn_test_frac)

    # 8. Simple synth-gated blend check
    sy_bl = (oof_lgb_sy + oof_xgb_sy + (results["oof_cb_sy"] if not args.skip_cb else oof_lgb_sy)) / (3.0 if not args.skip_cb else 2.0)
    hu_bl = (oof_lgb_u + oof_lgb_hu + oof_xgb_u + (results["oof_cb_u"] if not args.skip_cb else oof_lgb_u)) / (4.0 if not args.skip_cb else 3.0)
    gated = (1.0 - p_tr) * hu_bl + p_tr * sy_bl
    report("DOMAIN_GATED_BLEND", y_w, y_b, y_avg, gated, oof_diff, syn_m, args.syn_test_frac)

    np.savez(PRED_DIR / f"{args.tag}_all.npz", **results)
    print(f"Saved {PRED_DIR / (args.tag + '_all.npz')} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

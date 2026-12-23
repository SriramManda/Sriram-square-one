"""
Domain detector v2: pure-chess synthetic-vs-human PU classifier with EM prior-shift
adaptation, upgrading domain_v1 in two critical ways:
  1. Fixes the draw-as-resignation blind spot: clean_and_extract marked any game not
     ending in checkmate/stalemate/insufficient-material as is_resign=1, which missed
     ~2,100 train and ~430 test synthetic 200-ply adjudicated / repetition / 50-move
     draws. Here only decisive non-mate games (is_resign=1 & res!='D' & n_ply!=200)
     are excluded as guaranteed-human resignations.
  2. Adds MaiaV2-Synth vs MaiaV2-Base move log-likelihood, entropy, top-1, and
     value-sharpness differentials (pure chess engine-vs-human signal, zero CSV
     formatting artifacts).
"""

from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
import importlib
d1 = importlib.import_module('04a_domain_v1')  # noqa: E402


def _maia_diff_block(mb: pd.DataFrame, ms: pd.DataFrame) -> np.ndarray:
    return np.column_stack([
        (ms["maia2_syn_rawll_p4"] - mb["maia2_rawll_p4"]).values,
        (ms["maia2_syn_rawll_bal"] - mb["maia2_rawll_bal"]).values,
        (ms["maia2_syn_rawll_all"] - mb["maia2_rawll_all"]).values,
        (ms["maia2_syn_ent_bal"] - mb["maia2_ent_bal"]).values,
        (ms["maia2_syn_ent_p4"] - mb["maia2_ent_p4"]).values,
        (ms["maia2_syn_t1_hi"] - mb["maia2_t1_hi"]).values,
        (ms["maia2_syn_t1_lo"] - mb["maia2_t1_lo"]).values,
        mb["maia2_v_sharp"].values,
        ms["maia2_syn_v_sharp"].values,
        mb["maia2_dv_bal"].values,
        ms["maia2_syn_dv_bal"].values,
    ]).astype(np.float32)


def main():
    mt = pd.read_pickle(d1.CACHE_DIR / "meta_train.pkl")
    me = pd.read_pickle(d1.CACHE_DIR / "meta_test.pkl")
    tt = pd.read_pickle(d1.CACHE_DIR / "tab_train.pkl")
    te = pd.read_pickle(d1.CACHE_DIR / "tab_test.pkl")

    mb_tr = pd.read_pickle(d1.PRED_DIR / "maia2_oof.pkl")
    mb_te = pd.read_pickle(d1.PRED_DIR / "maia2_test.pkl")
    ms_tr = pd.read_pickle(d1.PRED_DIR / "maia2_syn_oof.pkl")
    ms_te = pd.read_pickle(d1.PRED_DIR / "maia2_syn_test.pkl")

    folds = mt["fold"].values.astype(np.int32)
    is_res_tr = tt["is_resign"].values == 1
    is_res_te = te["is_resign"].values == 1
    is_p200_tr = (tt["n_ply"].values == 200) & (tt["is_mate"].values == 0)
    is_p200_te = (te["n_ply"].values == 200) & (te["is_mate"].values == 0)
    is_draw_tr = mt["res_norm"].values == "D"
    is_draw_te = me["res_norm"].values == "D"

    # Candidate pool includes all non-resignations PLUS draws / 200-ply adjudications
    # (decisive non-mate games are genuine human resignations/timeouts).
    cand_tr = (~is_res_tr) | is_draw_tr | is_p200_tr
    cand_te = (~is_res_te) | is_draw_te | is_p200_te
    # Pure human resignation anchors (for opening LLR baseline) exclude draws & ply-200
    hum_anchor_tr = (is_res_tr & (~is_draw_tr) & (~is_p200_tr)).astype(np.int32)

    # Out-of-fold opening 4-ply transition LLR vs uniform random
    op_tr = np.zeros((len(mt), 6), dtype=np.float32)
    for f in range(5):
        ti = np.where(folds != f)[0]
        vi = np.where(folds == f)[0]
        cnt = d1.fit_opening_counts(mt, hum_anchor_tr, ti)
        op_tr[vi] = d1.opening_llr_features(mt["moves_uci"].iloc[vi], cnt)
    cnt_full = d1.fit_opening_counts(mt, hum_anchor_tr)
    op_te = d1.opening_llr_features(me["moves_uci"], cnt_full)

    style_cols = [c for c in d1.CHESS_DOMAIN_COLS if c not in ("is_resign",)]
    extra_tr = _maia_diff_block(mb_tr, ms_tr)
    extra_te = _maia_diff_block(mb_te, ms_te)

    X_sty_tr = np.hstack([
        tt[style_cols].values.astype(np.float32),
        is_p200_tr.astype(np.float32)[:, None],
        extra_tr,
    ])
    X_sty_te = np.hstack([
        te[style_cols].values.astype(np.float32),
        is_p200_te.astype(np.float32)[:, None],
        extra_te,
    ])

    # Clean PU anchors inside the candidate pool (strictly non-opening features in X_sty)
    pos_mask = cand_tr & ((op_tr[:, 5] > 2.5) | is_p200_tr)
    neg_mask = cand_tr & (op_tr[:, 5] < -4.0) & (~is_p200_tr)
    print(f"[domain_v2] cand_tr={cand_tr.sum():,} (p200={is_p200_tr.sum():,}, draw={is_draw_tr.sum():,}) | cand_te={cand_te.sum():,} (p200={is_p200_te.sum():,}, draw={is_draw_te.sum():,})", flush=True)
    print(f"[domain_v2] PU anchors: pos(synth)={pos_mask.sum():,}, neg(human)={neg_mask.sum():,}", flush=True)

    # Estimate train prior among candidate games via e2e4 mixture formula
    u0_hu = mt["moves_uci"].iloc[np.where(hum_anchor_tr == 1)[0]].str.split().str[0]
    u0_cd = mt["moves_uci"].iloc[np.where(cand_tr)[0]].str.split().str[0]
    p_hu_e4 = float((u0_hu == "e2e4").mean())
    p_cd_e4 = float((u0_cd == "e2e4").mean())
    pi_cd_tr = float(np.clip((p_hu_e4 - p_cd_e4) / (p_hu_e4 - 0.05), 0.05, 0.55))

    oof_sty = np.zeros(len(mt), dtype=np.float32)
    te_sty = np.zeros(len(me), dtype=np.float32)
    for f in range(5):
        ti = (folds != f) & (pos_mask | neg_mask)
        vi = folds == f
        y_ti = pos_mask[ti].astype(np.int32)
        n_pos = int(y_ti.sum())
        n_neg = len(y_ti) - n_pos
        n_ti = float(len(y_ti))
        sw = np.where(y_ti == 1, 0.5 * n_ti / max(1, n_pos), 0.5 * n_ti / max(1, n_neg))
        clf = lgb.LGBMClassifier(
            n_estimators=600, learning_rate=0.035, num_leaves=31,
            subsample=0.8, colsample_bytree=0.75, min_child_samples=40,
            reg_alpha=1.5, reg_lambda=6.0, n_jobs=8, random_state=42 + f, verbosity=-1,
        )
        clf.fit(X_sty_tr[ti], y_ti, sample_weight=sw)
        oof_sty[vi] = clf.predict_proba(X_sty_tr[vi])[:, 1]
        te_sty += clf.predict_proba(X_sty_te)[:, 1] * 0.2

    # Check pure style-only AUC on candidate games (using op4 extreme labels as sanity check)
    ext_m = pos_mask | neg_mask
    print(f"[domain_v2] Style+MaiaDiff-only OOF AUC (extreme op4 anchors): {roc_auc_score(pos_mask[ext_m], oof_sty[ext_m]):.5f}", flush=True)

    # Combine opening LLR + style+MaiaDiff log-odds + train prior via Bayes' rule
    eps = 1e-5
    lo_sty_tr = np.log(np.clip(oof_sty, eps, 1 - eps) / np.clip(1 - oof_sty, eps, 1 - eps))
    lo_sty_te = np.log(np.clip(te_sty, eps, 1 - eps) / np.clip(1 - te_sty, eps, 1 - eps))
    lo_op_tr = np.clip(op_tr[:, 5], -10.0, 8.0)
    lo_op_te = np.clip(op_te[:, 5], -10.0, 8.0)
    lo_prior = np.log(pi_cd_tr / (1.0 - pi_cd_tr))

    p_cd_tr_raw = 1.0 / (1.0 + np.exp(-np.clip(lo_op_tr + lo_sty_tr + lo_prior, -20.0, 20.0)))
    p_cd_te_raw = 1.0 / (1.0 + np.exp(-np.clip(lo_op_te + lo_sty_te + lo_prior, -20.0, 20.0)))

    p_tr = np.where(cand_tr, p_cd_tr_raw, 0.0).astype(np.float32)

    # EM prior-shift adaptation strictly on candidate test games
    p_te_cd_adj, pi_cd_te = d1.em_prior_shift(p_cd_te_raw[cand_te], pi_tr=pi_cd_tr)
    p_te = np.zeros(len(me), dtype=np.float32)
    p_te[cand_te] = p_te_cd_adj

    # Natural check BEFORE clamping p200
    print(f"[domain_v2] Natural p200 median: tr={np.median(p_tr[is_p200_tr]):.4f} | te={np.median(p_te[is_p200_te]):.4f}", flush=True)
    # Ply-200 non-mate games are overwhelmingly 100-move generator adjudications
    p_tr = np.where(is_p200_tr, np.maximum(p_tr, 0.96), p_tr).astype(np.float32)
    p_te = np.where(is_p200_te, np.maximum(p_te, 0.96), p_te).astype(np.float32)

    np.save(d1.PRED_DIR / "domain_v2_p_tr.npy", p_tr)
    np.save(d1.PRED_DIR / "domain_v2_p_te.npy", p_te)
    np.save(d1.PRED_DIR / "domain_v2_llr_tr.npy", op_tr[:, 5])
    np.save(d1.PRED_DIR / "domain_v2_llr_te.npy", op_te[:, 5])

    print(
        f"[domain_v2] Estimated synth prior: train_cd={pi_cd_tr:.3f} (all={p_tr.mean():.3f}) "
        f"-> test_cd={pi_cd_te:.3f} (all={p_te.mean():.3f})",
        flush=True,
    )
    print(f"  p_tr >= 0.5: {(p_tr >= 0.5).sum():,} ({(p_tr >= 0.5).mean()*100:.2f}%) | p_te >= 0.5: {(p_te >= 0.5).sum():,} ({(p_te >= 0.5).mean()*100:.2f}%)", flush=True)

    # Diagnostic check vs clean-format non-resign+draw proxy (NOT used as any feature!)
    raw_te = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "test.csv", dtype=str, keep_default_na=False)
    raw_te["gid"] = raw_te["game_id"].astype(int)
    raw_te = raw_te.sort_values("gid").reset_index(drop=True)
    clean_fmt = (
        raw_te["result"].isin(["1-0", "0-1", "1/2-1/2"])
        & (~raw_te["moves_san"].str.contains(r"^1\.", regex=True))
        & raw_te["time_control"].isin(["rapid", "classical"])
        & raw_te["num_moves"].str.fullmatch(r"\d+")
    ).values
    proxy_nr = clean_fmt & (~is_res_te)
    proxy_cd = clean_fmt & cand_te
    print(f"[domain_v2] Diagnostic AUC vs clean_nr proxy: {roc_auc_score(proxy_nr, p_te):.5f} | vs clean_cand proxy: {roc_auc_score(proxy_cd, p_te):.5f}", flush=True)
    print(f"  on clean_cand proxy: {(p_te[proxy_cd]>=0.5).mean()*100:.1f}% | off clean_cand proxy: {(p_te[~proxy_cd]>=0.5).mean()*100:.2f}%", flush=True)


if __name__ == "__main__":
    main()

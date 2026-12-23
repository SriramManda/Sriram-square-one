"""
Pure-chess probabilistic domain detector separating human Lichess-style games
from embedded synthetic benchmark games (zero CSV formatting artifacts).

Uses:
  1. Opening 4-ply transition log-likelihood ratio vs uniform random 4-ply
     (fitted strictly on non-checkmate, non-draw human anchor games).
  2. Game termination and pure chess-behavior features (captures, checks,
     castling, shuffles, recapture rate, ply length, ply-200 adjudication).
  3. Saerens-Latinne-Decaestecker EM prior-shift adjustment on unlabeled test
     games so posteriors reflect the true test mixture prior pi_test instead
     of the training prior pi_train.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import lightgbm as lgb

CACHE_DIR = Path(__file__).resolve().parents[1] / "cache"
PRED_DIR = Path(__file__).resolve().parents[1] / "preds"
PRED_DIR.mkdir(parents=True, exist_ok=True)


def fit_opening_counts(meta_tr: pd.DataFrame, is_resign_tr: np.ndarray, idx: np.ndarray | None = None):
    ucis = meta_tr["moves_uci"].str.split().tolist()
    if idx is None:
        idx = np.where(is_resign_tr == 1)[0]
    else:
        idx = idx[is_resign_tr[idx] == 1]

    c1, c2, c3, c4 = Counter(), Counter(), Counter(), Counter()
    c5, c6 = Counter(), Counter()
    for i in idx:
        t = ucis[i]
        if len(t) >= 6:
            c1[t[0]] += 1
            c2[(t[0], t[1])] += 1
            c3[(t[0], t[1], t[2])] += 1
            c4[(t[0], t[1], t[2], t[3])] += 1
            c5[t[4]] += 1
            c6[t[5]] += 1
    return c1, c2, c3, c4, max(1, len(idx))


def opening_llr_features(moves_uci: pd.Series, counts) -> np.ndarray:
    c1, c2, c3, c4, N = counts
    toks_list = moves_uci.str.split().tolist()
    out = np.zeros((len(toks_list), 6), dtype=np.float32)
    for i, t in enumerate(toks_list):
        if len(t) < 4:
            continue
        p1 = (c1.get(t[0], 0) + 0.5) / (N + 10.0)
        p2 = (c2.get((t[0], t[1]), 0) + 0.5) / (c1.get(t[0], 0) + 10.0)
        p3 = (c3.get((t[0], t[1], t[2]), 0) + 0.5) / (c2.get((t[0], t[1]), 0) + 14.0)
        p4 = (c4.get((t[0], t[1], t[2], t[3]), 0) + 0.5) / (c3.get((t[0], t[1], t[2]), 0) + 14.0)
        l1, l2, l3, l4 = np.log(p1), np.log(p2), np.log(p3), np.log(p4)
        lp_unif_12 = -2.0 * np.log(20.0)
        lp_unif_34 = -2.0 * np.log(28.0)
        out[i, 0] = -np.log(20.0) - l1
        out[i, 1] = -np.log(20.0) - l2
        out[i, 2] = -np.log(28.0) - l3
        out[i, 3] = -np.log(28.0) - l4
        out[i, 4] = lp_unif_12 - (l1 + l2)
        out[i, 5] = (lp_unif_12 + lp_unif_34) - (l1 + l2 + l3 + l4)
    return out


def em_prior_shift(p_tr_space: np.ndarray, pi_tr: float, max_iter: int = 200, tol: float = 1e-6) -> Tuple[np.ndarray, float]:
    """
    Saerens-Latinne-Decaestecker EM algorithm to estimate target prior pi_te
    and adjust posterior probabilities P(y=1|x) from training prior pi_tr to pi_te.
    """
    p = np.clip(p_tr_space.astype(np.float64), 1e-6, 1.0 - 1e-6)
    pi_cur = float(pi_tr)
    for _ in range(max_iter):
        num = (pi_cur / pi_tr) * p
        den = num + ((1.0 - pi_cur) / (1.0 - pi_tr)) * (1.0 - p)
        q = num / den
        pi_new = float(q.mean())
        if abs(pi_new - pi_cur) < tol:
            pi_cur = pi_new
            break
        pi_cur = pi_new
    num = (pi_cur / pi_tr) * p
    den = num + ((1.0 - pi_cur) / (1.0 - pi_tr)) * (1.0 - p)
    return (num / den).astype(np.float32), pi_cur


CHESS_DOMAIN_COLS = [
    "n_ply", "is_mate", "is_stale", "is_insuff", "is_threefold", "is_fifty",
    "is_resign", "res_draw", "final_abs_mat_diff", "final_phase",
    "avg_cap_rate", "avg_checks_rate", "avg_castled", "avg_dev10", "avg_dev16",
    "avg_queen_mv_op", "avg_king_mv_op", "avg_space_avg", "avg_rook_open_avg",
    "avg_mob_mg", "avg_shuffle_cnt", "avg_retreat_rate", "avg_recap_rate",
    "avg_loss_mean", "avg_loss_med", "avg_blun100_rate", "avg_blun300_rate",
    "avg_exact_rate", "avg_st_swing_abs", "rep_count", "queens_traded",
    "queen_trade_ply", "first_cap_ply", "avg_center_pawn_op", "avg_edge_pawn_op",
]


def build_domain_scores(
    meta_tr: pd.DataFrame,
    meta_te: pd.DataFrame,
    tab_tr: pd.DataFrame,
    tab_te: pd.DataFrame,
    extra_tr: np.ndarray | None = None,
    extra_te: np.ndarray | None = None,
    tag: str = "domain_v1",
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    PU (positive-unlabeled) chess-behavior synthetic detector.
    High-confidence positives: non-resign with opening 4-ply LLR > 2.5 (0% FP on resignations).
    High-confidence negatives: resignation games (0% synthetic).
    Uses out-of-fold LightGBM + EM prior-shift adjustment on test.
    """
    folds = meta_tr["fold"].values.astype(np.int32)
    is_res_tr = tab_tr["is_resign"].values
    is_res_te = tab_te["is_resign"].values

    # Compute out-of-fold opening LLR features
    op_tr = np.zeros((len(meta_tr), 6), dtype=np.float32)
    for f in range(5):
        ti = np.where(folds != f)[0]
        vi = np.where(folds == f)[0]
        cnt = fit_opening_counts(meta_tr, is_res_tr, ti)
        op_tr[vi] = opening_llr_features(meta_tr["moves_uci"].iloc[vi], cnt)
    cnt_full = fit_opening_counts(meta_tr, is_res_tr)
    op_te = opening_llr_features(meta_te["moves_uci"], cnt_full)

    # Note: strictly exclude is_resign from style-only classifier, OR apply hard chess rule:
    # Actually let's inspect exact PU classifier on non-resign rows using ONLY chess style + opening LLR + ply==200!
    style_cols = [c for c in CHESS_DOMAIN_COLS if c not in ("is_resign",)]
    is_p200_tr = (tab_tr["n_ply"].values == 200).astype(np.float32)[:, None]
    is_p200_te = (tab_te["n_ply"].values == 200).astype(np.float32)[:, None]

    parts_tr = [op_tr, tab_tr[style_cols].values.astype(np.float32), is_p200_tr]
    parts_te = [op_te, tab_te[style_cols].values.astype(np.float32), is_p200_te]
    if extra_tr is not None and extra_te is not None:
        parts_tr.append(extra_tr.astype(np.float32))
        parts_te.append(extra_te.astype(np.float32))

    X_tr = np.hstack(parts_tr)
    X_te = np.hstack(parts_te)

    # Clean PU training labels (within all games):
    #   pos = non-resign & (llr4 > 2.5 | n_ply == 200) -> ~99.9% pure synth
    #   neg = resign games -> ~99.9% pure human (excluding rare opening)
    pos_mask = (is_res_tr == 0) & ((op_tr[:, 5] > 2.5) | (is_p200_tr[:, 0] == 1))
    neg_mask = (is_res_tr == 1) & (op_tr[:, 5] < 1.0)
    # To avoid leaking termination directly as trivial shortcut? Wait: synthetic games genuinely NEVER resign!
    # So we train the style classifier on NON-opening chess features FIRST (excludes op_tr),
    # then combine with exact opening likelihood ratio P(op4 | syn) / P(op4 | hum) via Bayes' rule!
    X_sty_tr = np.hstack(parts_tr[1:])
    X_sty_te = np.hstack(parts_te[1:])

    # Wait: pos_mask selects non-resign games; neg_mask should ALSO be non-resign human games
    # (checkmates with standard human opening llr4 < -4.0!) so the style classifier learns true
    # engine-vs-human chess style WITHOUT relying on is_resign!
    nr_tr = is_res_tr == 0
    neg_nr = nr_tr & (op_tr[:, 5] < -4.0) & (is_p200_tr[:, 0] == 0)
    print(f"[{tag}] PU anchors (non-resign): pos(synth)={pos_mask.sum():,}, neg(human mate/draw)={neg_nr.sum():,}", flush=True)

    # Estimate train prior among non-resign rows using e2e4 mixture formula
    u0_res = meta_tr["moves_uci"].iloc[np.where(is_res_tr == 1)[0]].str.split().str[0]
    u0_nr = meta_tr["moves_uci"].iloc[np.where(nr_tr)[0]].str.split().str[0]
    p_hu_e4 = (u0_res == "e2e4").mean()
    p_nr_e4 = (u0_nr == "e2e4").mean()
    pi_nr_tr = float(np.clip((p_hu_e4 - p_nr_e4) / (p_hu_e4 - 0.05), 0.05, 0.50))

    oof_sty = np.zeros(len(meta_tr), dtype=np.float32)
    te_sty = np.zeros(len(meta_te), dtype=np.float32)
    # Balance pos/neg at 50/50 during training so model outputs likelihood ratio log(P(x|syn)/P(x|hum))
    for f in range(5):
        ti = (folds != f) & (pos_mask | neg_nr)
        vi = folds == f
        y_ti = pos_mask[ti].astype(np.int32)
        n_pos = y_ti.sum()
        n_neg = len(y_ti) - n_pos
        sw = np.where(y_ti == 1, 0.5 / max(1, n_pos), 0.5 / max(1, n_neg))
        clf = lgb.LGBMClassifier(
            n_estimators=500, learning_rate=0.04, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=40,
            reg_alpha=1.0, reg_lambda=5.0, n_jobs=8, random_state=42 + f, verbosity=-1,
        )
        clf.fit(X_sty_tr[ti], y_ti, sample_weight=sw)
        oof_sty[vi] = clf.predict_proba(X_sty_tr[vi])[:, 1]
        te_sty += clf.predict_proba(X_sty_te)[:, 1] * 0.2

    # Combine conditional-independent log-odds:
    #   log_odds_total = log_odds_opening + log_odds_style + log(pi / (1 - pi))
    eps = 1e-5
    lo_sty_tr = np.log(np.clip(oof_sty, eps, 1 - eps) / np.clip(1 - oof_sty, eps, 1 - eps))
    lo_sty_te = np.log(np.clip(te_sty, eps, 1 - eps) / np.clip(1 - te_sty, eps, 1 - eps))

    # Calibrate opening LLR (op_tr[:, 5] is exact lp_unif_4 - lp_human_4)
    # Notice for human games, LLR_4 has mean ~ -6; for uniform 4-ply, mean ~ +2.8.
    # For safety, clamp opening LLR from below so an unusual human opening alone isn't fatal,
    # and cap from above slightly to stay well-calibrated.
    lo_op_tr = np.clip(op_tr[:, 5], -10.0, 8.0)
    lo_op_te = np.clip(op_te[:, 5], -10.0, 8.0)

    lo_prior_tr = np.log(pi_nr_tr / (1.0 - pi_nr_tr))
    p_nr_tr_raw = 1.0 / (1.0 + np.exp(-np.clip(lo_op_tr + lo_sty_tr + lo_prior_tr, -20, 20)))
    p_nr_te_raw = 1.0 / (1.0 + np.exp(-np.clip(lo_op_te + lo_sty_te + lo_prior_tr, -20, 20)))

    # On resign rows, synthetic probability is ~0 (verified: 0.08% rare-op rate matches human!)
    p_tr = np.where(is_res_tr == 1, 0.0, p_nr_tr_raw).astype(np.float32)

    # EM prior shift adaptation ONLY on non-resign test games
    nr_te = is_res_te == 0
    p_te_nr_adj, pi_nr_te = em_prior_shift(p_nr_te_raw[nr_te], pi_tr=pi_nr_tr)
    p_te = np.zeros(len(meta_te), dtype=np.float32)
    p_te[nr_te] = p_te_nr_adj

    pi_tr_all = float(p_tr.mean())
    pi_te_all = float(p_te.mean())
    print(f"[{tag}] estimated synth prior: train_nr={pi_nr_tr:.3f} (all={pi_tr_all:.3f}) -> test_nr={pi_nr_te:.3f} (all={pi_te_all:.3f})", flush=True)
    np.save(PRED_DIR / f"{tag}_p_tr.npy", p_tr)
    np.save(PRED_DIR / f"{tag}_p_te.npy", p_te)
    np.save(PRED_DIR / f"{tag}_llr_tr.npy", op_tr[:, 5])
    np.save(PRED_DIR / f"{tag}_llr_te.npy", op_te[:, 5])
    return p_tr, p_te, pi_te_all


if __name__ == "__main__":
    mt = pd.read_pickle(CACHE_DIR / "meta_train.pkl")
    me = pd.read_pickle(CACHE_DIR / "meta_test.pkl")
    tt = pd.read_pickle(CACHE_DIR / "tab_train.pkl")
    te = pd.read_pickle(CACHE_DIR / "tab_test.pkl")
    p_tr, p_te, _ = build_domain_scores(mt, me, tt, te, tag="domain_v1")

    # Diagnostic check against test clean-fmt non-resign proxy (NOT used as any feature!)
    from sklearn.metrics import roc_auc_score
    raw_te = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "test.csv", dtype=str, keep_default_na=False)
    raw_te["gid"] = raw_te["game_id"].astype(int)
    raw_te = raw_te.sort_values("gid").reset_index(drop=True)
    proxy = (
        raw_te["result"].isin(["1-0", "0-1", "1/2-1/2"])
        & (~raw_te["moves_san"].str.contains(r"^1\.", regex=True))
        & raw_te["time_control"].isin(["rapid", "classical"])
        & raw_te["num_moves"].str.fullmatch(r"\d+")
        & (te["is_resign"].values == 0)
    ).values
    print(f"Diagnostic AUC (pure chess detector vs clean-fmt nr proxy): {roc_auc_score(proxy, p_te):.5f}")
    print(f"  p_te >= 0.5 count: {(p_te >= 0.5).sum():,} ({(p_te >= 0.5).mean()*100:.1f}%) | on proxy: {(p_te[proxy]>=0.5).mean()*100:.1f}% | off proxy: {(p_te[~proxy]>=0.5).mean()*100:.2f}%")
    print(f"  p_tr >= 0.5 count: {(p_tr >= 0.5).sum():,} ({(p_tr >= 0.5).mean()*100:.1f}%)")

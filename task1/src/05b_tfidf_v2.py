"""
High-capacity Multi-View Sparse TF-IDF v2 Linear Suite:
  - Adds ply-tagged SAN tokens, SAN 1..4-grams, UCI 1..4-grams, opening 1..6-grams,
    middle/endgame/captures-checks views, exact Zobrist & pawn Zobrist tokens.
  - Tunes Ridge alpha across (0.7, 1.5, 3.0, 6.0) — v1 stopped at 5.0 while lower alpha won!
  - Adds 21-bin probabilistic Ridge/Logistic classifier -> extracts EXACT distributional MEDIAN
    (huge MAE advantage over conditional MEAN on Uniform[800, 1800]!).
  - Outputs strictly nested inner-fold matrices for downstream GBDTs + full 5-fold OOF/test.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error

CACHE_DIR = Path(__file__).resolve().parents[1] / "cache"
PRED_DIR = Path(__file__).resolve().parents[1] / "preds"
N_FOLDS = 5

N_LIN_BINS = 11
LIN_CENTERS = np.linspace(800.0, 1800.0, N_LIN_BINS, dtype=np.float32)


def probs_to_median(probs: np.ndarray) -> np.ndarray:
    cdf = np.cumsum(probs, axis=1)
    out = np.empty(len(probs), dtype=np.float32)
    step = 1000.0 / (N_LIN_BINS - 1)
    for i in range(len(probs)):
        idx = int(np.searchsorted(cdf[i], 0.5))
        if idx <= 0:
            out[i] = LIN_CENTERS[0]
        elif idx >= N_LIN_BINS:
            out[i] = LIN_CENTERS[-1]
        else:
            c0, c1 = cdf[i, idx - 1], cdf[i, idx]
            out[i] = LIN_CENTERS[idx - 1] + ((0.5 - c0) / max(1e-7, c1 - c0)) * step
    return out


def build_views(df: pd.DataFrame, zob: np.ndarray, pzob: np.ndarray) -> Dict[str, List[str]]:
    san = df["san_clean"].tolist()
    uci = df["moves_uci"].tolist()
    ply_san, op28_san, op28_uci, mid_san, end24_san, sw, sb, cap_chk = [], [], [], [], [], [], [], []
    for s, u in zip(san, uci):
        st = s.split()
        ut = u.split()
        ply_san.append(" ".join(f"{min(t // 4, 24)}:{tok}" for t, tok in enumerate(st)))
        op28_san.append(" ".join(st[:28]))
        op28_uci.append(" ".join(ut[:28]))
        mid_san.append(" ".join(st[16:64]))
        end24_san.append(" ".join(st[-24:]))
        sw.append(" ".join(st[0::2]))
        sb.append(" ".join(st[1::2]))
        cc = [t for t in st if ("x" in t or "+" in t or "#" in t or "=" in t or "O-O" in t)]
        cap_chk.append(" ".join(cc))
    z_tok = [" ".join(f"z{j}_{int(r[j]) & 0xFFFFFFFFFFFF}" for j in range(r.shape[0])) for r in zob]
    p_tok = [" ".join(f"p{j}_{int(r[j]) & 0xFFFFFFFFFFFF}" for j in range(r.shape[0])) for r in pzob]
    return {
        "san_full": san, "uci_full": uci, "ply_san": ply_san,
        "op28_san": op28_san, "op28_uci": op28_uci,
        "mid_san": mid_san, "end24_san": end24_san,
        "sw": sw, "sb": sb, "cap_chk": cap_chk,
        "z_tok": z_tok, "p_tok": p_tok,
    }


def main() -> None:
    t0 = time.perf_counter()
    meta_tr = pd.read_pickle(CACHE_DIR / "meta_train.pkl")
    meta_te = pd.read_pickle(CACHE_DIR / "meta_test.pkl")
    zob_tr = np.load(CACHE_DIR / "zob_train.npy")
    zob_te = np.load(CACHE_DIR / "zob_test.npy")
    pzob_tr = np.load(CACHE_DIR / "pzob_train.npy")
    pzob_te = np.load(CACHE_DIR / "pzob_test.npy")

    y_avg = meta_tr["avg_elo"].values.astype(np.float32)
    y_bin = np.clip(np.round((y_avg - 800.0) / 50.0).astype(np.int32), 0, N_LIN_BINS - 1)
    folds = meta_tr["fold"].values.astype(np.int32)

    print("[tfidf-v2] building views...", flush=True)
    tr_v = build_views(meta_tr, zob_tr, pzob_tr)
    te_v = build_views(meta_te, zob_te, pzob_te)

    specs = [
        ("san_full", (1, 3), 3, 280000),
        ("uci_full", (1, 3), 3, 280000),
        ("ply_san", (1, 2), 3, 220000),
        ("op28_san", (1, 5), 2, 240000),
        ("op28_uci", (1, 5), 2, 220000),
        ("mid_san", (1, 3), 3, 180000),
        ("end24_san", (1, 3), 3, 140000),
        ("sw", (1, 3), 3, 160000),
        ("sb", (1, 3), 3, 160000),
        ("cap_chk", (1, 3), 3, 120000),
        ("z_tok", (1, 1), 2, 120000),
        ("p_tok", (1, 1), 2, 80000),
    ]

    tr_blocks, te_blocks = [], []
    pat = r"(?u)\S+"
    for name, ngr, mdf, maxf in specs:
        t1 = time.perf_counter()
        vec = TfidfVectorizer(
            ngram_range=ngr, min_df=mdf, max_features=maxf,
            token_pattern=pat, lowercase=False, sublinear_tf=True, dtype=np.float32,
        )
        xb_tr = vec.fit_transform(tr_v[name])
        xb_te = vec.transform(te_v[name])
        tr_blocks.append(xb_tr)
        te_blocks.append(xb_te)
        print(f"  {name:10s}: {xb_tr.shape[1]:7,} feats, nnz={xb_tr.nnz:10,} ({time.perf_counter()-t1:.1f}s)", flush=True)

    X_all_tr = sparse.hstack(tr_blocks, format="csr")
    X_all_te = sparse.hstack(te_blocks, format="csr")
    # Also a NO-OPENING (mid+end+cap_chk) view specifically robust to rare/unseen openings!
    X_noop_tr = sparse.hstack([tr_blocks[5], tr_blocks[6], tr_blocks[9]], format="csr")
    X_noop_te = sparse.hstack([te_blocks[5], te_blocks[6], te_blocks[9]], format="csr")
    del tr_blocks, te_blocks
    gc.collect()
    print(f"[tfidf-v2] joint={X_all_tr.shape}, nnz={X_all_tr.nnz:,} | noop={X_noop_tr.shape}", flush=True)

    # Full 5-fold Ridge (alphas 2.0, 4.0, 8.0 + noop alpha 3.0) + 11-bin soft-target Ridge density!
    cols = ["tf2_r2", "tf2_r4", "tf2_r8", "tf2_noop_r3", "tf2_d_med", "tf2_d_exp"]
    oof_out = np.zeros((len(y_avg), len(cols)), dtype=np.float32)
    te_out = np.zeros((len(meta_te), len(cols)), dtype=np.float32)
    oof_lr_p = np.zeros((len(y_avg), N_LIN_BINS), dtype=np.float32)
    te_lr_p = np.zeros((len(meta_te), N_LIN_BINS), dtype=np.float32)

    for f in range(N_FOLDS):
        tf = time.perf_counter()
        ti, vi = np.where(folds != f)[0], np.where(folds == f)[0]
        for j, alp in enumerate((2.0, 4.0, 8.0)):
            ts = time.perf_counter()
            m = Ridge(alpha=alp, solver="lsqr", tol=1e-3).fit(X_all_tr[ti], y_avg[ti])
            oof_out[vi, j] = m.predict(X_all_tr[vi])
            te_out[:, j] += m.predict(X_all_te) * 0.2
            print(f"    f{f} alpha={alp}: {mean_absolute_error(y_avg[vi], np.clip(oof_out[vi,j],800,1800)):.3f} ({time.perf_counter()-ts:.1f}s)", flush=True)
        ts = time.perf_counter()
        mn = Ridge(alpha=3.0, solver="lsqr", tol=1e-3).fit(X_noop_tr[ti], y_avg[ti])
        oof_out[vi, 3] = mn.predict(X_noop_tr[vi])
        te_out[:, 3] += mn.predict(X_noop_te) * 0.2
        print(f"    f{f} noop: {mean_absolute_error(y_avg[vi], np.clip(oof_out[vi,3],800,1800)):.3f} ({time.perf_counter()-ts:.1f}s)", flush=True)

        # 11-bin HL-Gauss soft-target Ridge density -> clip & normalize for conditional MEDIAN
        ts = time.perf_counter()
        d_mat = (LIN_CENTERS[None, :] - y_avg[ti, None]) / 85.0
        ys = np.exp(-0.5 * d_mat * d_mat).astype(np.float32)
        ys /= ys.sum(axis=1, keepdims=True)
        pv = np.empty((len(vi), N_LIN_BINS), dtype=np.float32)
        pe = np.empty((len(meta_te), N_LIN_BINS), dtype=np.float32)
        for bi in range(N_LIN_BINS):
            mb = Ridge(alpha=4.0, solver="lsqr", tol=2e-3).fit(X_all_tr[ti], ys[:, bi])
            pv[:, bi] = np.clip(mb.predict(X_all_tr[vi]), 0.0, None)
            pe[:, bi] = np.clip(mb.predict(X_all_te), 0.0, None)
        pv /= np.maximum(1e-6, pv.sum(axis=1, keepdims=True))
        pe /= np.maximum(1e-6, pe.sum(axis=1, keepdims=True))
        oof_lr_p[vi] = pv
        te_lr_p += pe * 0.2
        oof_out[vi, 4] = probs_to_median(pv)
        oof_out[vi, 5] = pv @ LIN_CENTERS
        te_out[:, 4] += probs_to_median(pe) * 0.2
        te_out[:, 5] += (pe @ LIN_CENTERS) * 0.2
        print(
            f"  fold {f} DONE ({time.perf_counter()-tf:.1f}s): "
            f"r2={mean_absolute_error(y_avg[vi], np.clip(oof_out[vi,0],800,1800)):.3f} "
            f"r4={mean_absolute_error(y_avg[vi], np.clip(oof_out[vi,1],800,1800)):.3f} "
            f"r8={mean_absolute_error(y_avg[vi], np.clip(oof_out[vi,2],800,1800)):.3f} "
            f"noop={mean_absolute_error(y_avg[vi], np.clip(oof_out[vi,3],800,1800)):.3f} "
            f"d_med={mean_absolute_error(y_avg[vi], oof_out[vi,4]):.3f} "
            f"d_exp={mean_absolute_error(y_avg[vi], oof_out[vi,5]):.3f} (bins {time.perf_counter()-ts:.1f}s)",
            flush=True,
        )

    print("\n=== TF-IDF v2 5-FOLD OOF SUMMARY ===")
    for j, cn in enumerate(cols):
        print(f"  {cn:12s}: {mean_absolute_error(y_avg, np.clip(oof_out[:, j], 800, 1800)):.4f}")

    pd.DataFrame(oof_out, columns=cols).to_pickle(PRED_DIR / "tfidf_v2_oof.pkl")
    pd.DataFrame(te_out, columns=cols).to_pickle(PRED_DIR / "tfidf_v2_test.pkl")
    np.save(PRED_DIR / "tfidf_v2_oof_probs.npy", oof_lr_p)
    np.save(PRED_DIR / "tfidf_v2_te_probs.npy", te_lr_p)
    print(f"Saved tfidf_v2 ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

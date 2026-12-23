"""
Stage 2B: Coordinate-invariant tactical rhythm & post-ply-4 TF-IDF features.
Designed specifically so games with randomized first 4 plies still receive
strong linear sequence predictions from plies 4..end without opening leakage.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

CACHE_DIR = Path(__file__).resolve().parents[1] / "cache"
PRED_DIR = Path(__file__).resolve().parents[1] / "preds"
PRED_DIR.mkdir(parents=True, exist_ok=True)


def _san_to_rhythm(san_tok: str) -> str:
    """Map SAN move to coordinate-invariant tactical rhythm token (e.g. Nx+, P=Q, OO)."""
    if san_tok.startswith("O-O-O"):
        return "OOO"
    if san_tok.startswith("O-O"):
        return "OO"
    pc = san_tok[0] if san_tok[0] in "NBRQK" else "P"
    tag = pc
    if "x" in san_tok:
        tag += "x"
    if "=" in san_tok:
        tag += "="
    if san_tok.endswith("#"):
        tag += "#"
    elif san_tok.endswith("+"):
        tag += "+"
    return tag


def build_views(meta_df: pd.DataFrame):
    san_p4 = []
    uci_p4 = []
    rhythm_p4 = []
    rhythm_w = []
    rhythm_b = []
    san_p4_28 = []
    uci_p4_28 = []
    for s, u in zip(meta_df["san_clean"].tolist(), meta_df["moves_uci"].tolist()):
        st = s.split()
        ut = u.split()
        st4 = st[4:]
        ut4 = ut[4:]
        san_p4.append(" ".join(st4))
        uci_p4.append(" ".join(ut4))
        san_p4_28.append(" ".join(st[4:28]))
        uci_p4_28.append(" ".join(ut[4:28]))
        rt = [_san_to_rhythm(t) for t in st4]
        rhythm_p4.append(" ".join(rt))
        rhythm_w.append(" ".join(rt[0::2]))
        rhythm_b.append(" ".join(rt[1::2]))
    return {
        "san_p4": san_p4,
        "uci_p4": uci_p4,
        "san_p4_28": san_p4_28,
        "uci_p4_28": uci_p4_28,
        "rhythm_p4": rhythm_p4,
        "rhythm_w": rhythm_w,
        "rhythm_b": rhythm_b,
    }


def main():
    t0 = time.perf_counter()
    mt = pd.read_pickle(CACHE_DIR / "meta_train.pkl")
    me = pd.read_pickle(CACHE_DIR / "meta_test.pkl")
    p_tr = np.load(PRED_DIR / "domain_v1_p_tr.npy")
    folds = mt["fold"].values.astype(np.int32)
    y_avg = mt["avg_elo"].values.astype(np.float32)
    y_diff = mt["diff_elo"].values.astype(np.float32)
    syn_m = p_tr >= 0.45

    print("[tfidf_p4] building ply-4+ and tactical-rhythm views...", flush=True)
    tr_v = build_views(mt)
    te_v = build_views(me)

    pat = r"(?u)\S+"
    cfgs = [
        ("san_p4", (1, 3), 3, 250000),
        ("uci_p4", (1, 3), 3, 250000),
        ("san_p4_28", (1, 4), 2, 180000),
        ("uci_p4_28", (1, 4), 2, 180000),
        ("rhythm_p4", (1, 5), 4, 150000),
        ("rhythm_w", (1, 4), 4, 80000),
        ("rhythm_b", (1, 4), 4, 80000),
    ]

    oof_cols, te_cols = {}, {}
    tr_bl, te_bl = [], []
    for name, ngr, mdf, maxf in cfgs:
        vec = TfidfVectorizer(
            ngram_range=ngr, min_df=mdf, max_features=maxf,
            token_pattern=pat, lowercase=False, sublinear_tf=True, dtype=np.float32,
        )
        Xtr = vec.fit_transform(tr_v[name])
        Xte = vec.transform(te_v[name])
        tr_bl.append(Xtr)
        te_bl.append(Xte)

        op = np.zeros(len(mt), dtype=np.float32)
        tp = np.zeros(len(me), dtype=np.float32)
        for f in range(5):
            ti, vi = np.where(folds != f)[0], np.where(folds == f)[0]
            mdl = Ridge(alpha=6.0, solver="lsqr", tol=1e-4)
            mdl.fit(Xtr[ti], y_avg[ti])
            op[vi] = mdl.predict(Xtr[vi])
            tp += mdl.predict(Xte) * 0.2
        print(
            f"  {name:10s}: vocab={Xtr.shape[1]:7,} | ALL={mean_absolute_error(y_avg, np.clip(op,800,1800)):.2f} "
            f"| SY={mean_absolute_error(y_avg[syn_m], np.clip(op[syn_m],800,1800)):.2f}",
            flush=True,
        )
        oof_cols[f"tp4_ridge_{name}"] = op
        te_cols[f"tp4_ridge_{name}"] = tp

    # Joint rhythm-only Ridge trained specifically on synth subset (zero opening/coord bias!)
    X_rhy_tr = sparse.hstack(tr_bl[4:], format="csr")
    X_rhy_te = sparse.hstack(te_bl[4:], format="csr")
    op_rs, tp_rs = np.zeros(len(mt), dtype=np.float32), np.zeros(len(me), dtype=np.float32)
    for f in range(5):
        ti = np.where((folds != f) & syn_m)[0]
        vi = np.where(folds == f)[0]
        mdl = Ridge(alpha=15.0, solver="lsqr", tol=1e-4)
        mdl.fit(X_rhy_tr[ti], y_avg[ti])
        op_rs[vi] = mdl.predict(X_rhy_tr[vi])
        tp_rs += mdl.predict(X_rhy_te) * 0.2
    print(f"  rhythm_syn_spec: SY={mean_absolute_error(y_avg[syn_m], np.clip(op_rs[syn_m],800,1800)):.2f}", flush=True)
    oof_cols["tp4_rhythm_syn"] = op_rs
    te_cols["tp4_rhythm_syn"] = tp_rs

    # Joint ALL-view Ridge (plus synth-specific joint Ridge)
    X_all_tr = sparse.hstack(tr_bl, format="csr")
    X_all_te = sparse.hstack(te_bl, format="csr")
    for alpha in (8.0, 25.0):
        op, tp = np.zeros(len(mt), dtype=np.float32), np.zeros(len(me), dtype=np.float32)
        for f in range(5):
            ti, vi = np.where(folds != f)[0], np.where(folds == f)[0]
            mdl = Ridge(alpha=alpha, solver="lsqr", tol=1e-4)
            mdl.fit(X_all_tr[ti], y_avg[ti])
            op[vi] = mdl.predict(X_all_tr[vi])
            tp += mdl.predict(X_all_te) * 0.2
        print(
            f"  joint_p4 a={alpha:4.1f}: ALL={mean_absolute_error(y_avg, np.clip(op,800,1800)):.2f} "
            f"| SY={mean_absolute_error(y_avg[syn_m], np.clip(op[syn_m],800,1800)):.2f}",
            flush=True,
        )
        oof_cols[f"tp4_joint_{int(alpha)}"] = op
        te_cols[f"tp4_joint_{int(alpha)}"] = tp

    # Joint synth-weighted Ridge (matches test 36% synth mixture!)
    sw_all = np.where(syn_m, 6.0, 1.0).astype(np.float32)
    op_sw, tp_sw = np.zeros(len(mt), dtype=np.float32), np.zeros(len(me), dtype=np.float32)
    for f in range(5):
        ti, vi = np.where(folds != f)[0], np.where(folds == f)[0]
        mdl = Ridge(alpha=20.0, solver="lsqr", tol=1e-4)
        mdl.fit(X_all_tr[ti], y_avg[ti], sample_weight=sw_all[ti])
        op_sw[vi] = mdl.predict(X_all_tr[vi])
        tp_sw += mdl.predict(X_all_te) * 0.2
    print(f"  joint_p4_sw: ALL={mean_absolute_error(y_avg, np.clip(op_sw,800,1800)):.2f} | SY={mean_absolute_error(y_avg[syn_m], np.clip(op_sw[syn_m],800,1800)):.2f}", flush=True)
    oof_cols["tp4_joint_sw"] = op_sw
    te_cols["tp4_joint_sw"] = tp_sw

    # Also diff_elo from ply-4+ rhythm + SAN
    op_d, tp_d = np.zeros(len(mt), dtype=np.float32), np.zeros(len(me), dtype=np.float32)
    for f in range(5):
        ti, vi = np.where(folds != f)[0], np.where(folds == f)[0]
        mdl = Ridge(alpha=20.0, solver="lsqr", tol=1e-4)
        mdl.fit(X_rhy_tr[ti], y_diff[ti])
        op_d[vi] = mdl.predict(X_rhy_tr[vi])
        tp_d += mdl.predict(X_rhy_te) * 0.2
    oof_cols["tp4_rhythm_diff"] = op_d
    te_cols["tp4_rhythm_diff"] = tp_d

    pd.DataFrame(oof_cols).to_pickle(PRED_DIR / "tfidf_p4_oof.pkl")
    pd.DataFrame(te_cols).to_pickle(PRED_DIR / "tfidf_p4_test.pkl")
    del tr_bl, te_bl, X_all_tr, X_all_te
    gc.collect()
    print(f"[tfidf_p4] done in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

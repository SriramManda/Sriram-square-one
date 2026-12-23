"""
Pure-Python alpha-beta tactical lookahead feature extractor (zero Stockfish,
zero external engines — uses our own task2/bot.py bitboard engine).

Specifically complements qsearch(depth=0) on positions where skill gaps hide
2-to-4 ply deep (forks, pins, hanging pieces, mating threats, positional drops).
Runs on synthetic-candidate games (p_synth >= threshold) across all plies 4..68,
or on full dataset with depth=2.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

REPO_TASK2 = str(Path(__file__).resolve().parents[2] / "task2")
sys.path.insert(0, REPO_TASK2)
import bot  # noqa: E402

CACHE_DIR = Path(__file__).resolve().parents[1] / "cache"
PRED_DIR = Path(__file__).resolve().parents[1] / "preds"
PRED_DIR.mkdir(parents=True, exist_ok=True)

_PROMO_MAP = {"n": 2, "b": 3, "r": 4, "q": 5}
_ENG: bot.Engine = None  # type: ignore


def _init_worker() -> None:
    global _ENG
    _ENG = bot.Engine()
    _ENG.deadline = 1e18


def _to_mv(pos: bot.Position, u: str) -> int:
    f = (ord(u[0]) - 97) + (ord(u[1]) - 49) * 8
    t = (ord(u[2]) - 97) + (ord(u[3]) - 49) * 8
    pr = _PROMO_MAP[u[4]] if len(u) == 5 else 0
    pc = pos.board[f]
    if (pc == bot.WK or pc == bot.BK) and abs((f & 7) - (t & 7)) == 2:
        fl = bot.FLAG_CASTLE
    elif (pc == bot.WP or pc == bot.BP) and t == pos.ep:
        fl = bot.FLAG_EP
    elif (pc == bot.WP or pc == bot.BP) and abs(t - f) == 16:
        fl = bot.FLAG_PAWN_DOUBLE
    else:
        fl = 0
    return f | (t << 6) | (pr << 12) | (fl << 15)


def _eval_batch(args: Tuple[List[str], int, int, int, int]) -> np.ndarray:
    ucis, depth, stride, start_ply, max_ply = args
    eng = _ENG
    out = np.zeros((len(ucis), 32), dtype=np.float32)

    for idx, uci_str in enumerate(ucis):
        pos = bot.Position()
        pos.load_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        toks = uci_str.split()
        end = min(len(toks), max_ply)
        eng.gen = (eng.gen + 1) & 0xFF
        eng.pawn_cache.clear()

        # Per-side stats
        ls_all = [[], []]
        ls_op = [[], []]   # 4..20
        ls_mg = [[], []]   # 20..max_ply
        ls_bal = [[], []]  # |best_sc| <= 350
        ev_abs = []
        mate_blun = 0
        big_swing = 0
        prev_ev_w = 0

        for p in range(end):
            mv = _to_mv(pos, toks[p])
            side = p & 1
            if p >= start_ply and ((p - start_ply) % stride == 0):
                eng.deadline = 1e18
                eng.nodes = 0
                best_sc = eng.negamax(pos, depth, -20000, 20000, 0, False, 0)
                ok = pos.make_move(mv)
                if not ok:
                    break
                if abs(best_sc) < 2500:
                    eng.deadline = 1e18
                    # Tight asymmetric window speeds up search dramatically on bad moves
                    opp_sc = eng.negamax(pos, depth - 1, -best_sc - 50, -best_sc + 700, 1, False, mv)
                    played_sc = -opp_sc
                    loss = float(max(0, min(700, best_sc - played_sc)))
                    ls_all[side].append(loss)
                    if p < 22:
                        ls_op[side].append(loss)
                    else:
                        ls_mg[side].append(loss)
                    if abs(best_sc) <= 350:
                        ls_bal[side].append(loss)
                    ev_abs.append(abs(best_sc))
                    if played_sc < -bot.MATE_BOUND:
                        mate_blun += 1
                    ev_w = best_sc if side == 0 else -best_sc
                    if abs(ev_w - prev_ev_w) >= 250:
                        big_swing += 1
                    prev_ev_w = ev_w
                elif best_sc > bot.MATE_BOUND:
                    eng.deadline = 1e18
                    opp_sc = eng.negamax(pos, depth - 1, -best_sc - 50, -best_sc + 700, 1, False, mv)
                    if -opp_sc < 1000:
                        mate_blun += 1
                continue

            if not pos.make_move(mv):
                break

        w_l, b_l = ls_all[0], ls_all[1]
        a_l = w_l + b_l
        def _mean(x): return float(np.mean(x)) if x else 0.0
        def _med(x): return float(np.median(x)) if x else 0.0
        def _std(x): return float(np.std(x)) if x else 0.0
        def _p90(x): return float(np.quantile(x, 0.90)) if x else 0.0
        def _rate(x, t): return float(sum(v >= t for v in x) / len(x)) if x else 0.0
        def _ex(x, t): return float(sum(v <= t for v in x) / len(x)) if x else 0.0

        n_a = max(1, len(a_l))
        # Exact 32 features
        row = [
            _mean(a_l), float(np.log1p(_mean(a_l))), _med(a_l), _std(a_l), _p90(a_l),
            float(max(a_l)) if a_l else 0.0,
            _rate(a_l, 50), _rate(a_l, 100), _rate(a_l, 150), _rate(a_l, 200), _rate(a_l, 300),
            _ex(a_l, 10), _ex(a_l, 25),
            _mean(ls_op[0] + ls_op[1]), _rate(ls_op[0] + ls_op[1], 100),
            _mean(ls_mg[0] + ls_mg[1]), _rate(ls_mg[0] + ls_mg[1], 100),
            _mean(ls_bal[0] + ls_bal[1]), float(np.log1p(_mean(ls_bal[0] + ls_bal[1]))),
            _rate(ls_bal[0] + ls_bal[1], 100), _rate(ls_bal[0] + ls_bal[1], 200),
            _ex(ls_bal[0] + ls_bal[1], 10),
            _mean(w_l), _mean(b_l), _mean(w_l) - _mean(b_l),
            _rate(w_l, 100) - _rate(b_l, 100),
            _mean(ev_abs), float(mate_blun) / n_a, float(big_swing) / n_a,
            float(len(a_l)), float(len(ls_bal[0] + ls_bal[1])),
            float(np.mean([np.log1p(v) for v in a_l])) if a_l else 0.0,
        ]
        out[idx] = row
    return out


COL_NAMES = [
    "la_acpl", "la_log_acpl", "la_med", "la_std", "la_p90", "la_max",
    "la_b50", "la_b100", "la_b150", "la_b200", "la_b300",
    "la_ex10", "la_ex25",
    "la_op_acpl", "la_op_b100", "la_mg_acpl", "la_mg_b100",
    "la_bal_acpl", "la_bal_log_acpl", "la_bal_b100", "la_bal_b200", "la_bal_ex10",
    "la_w_acpl", "la_b_acpl", "la_diff_acpl", "la_diff_b100",
    "la_ev_abs", "la_mate_blun_r", "la_big_swing_r",
    "la_n_pos", "la_n_bal", "la_mean_log_loss",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--start_ply", type=int, default=4)
    ap.add_argument("--max_ply", type=int, default=64)
    ap.add_argument("--domain_tag", default="domain_v1")
    ap.add_argument("--p_thr", type=float, default=0.08, help="Run only on games with p_synth >= p_thr (0 = all)")
    ap.add_argument("--tag", default="la_d3_syn")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    mt = pd.read_pickle(CACHE_DIR / "meta_train.pkl")
    me = pd.read_pickle(CACHE_DIR / "meta_test.pkl")
    p_tr = np.load(PRED_DIR / f"{args.domain_tag}_p_tr.npy")
    p_te = np.load(PRED_DIR / f"{args.domain_tag}_p_te.npy")

    tr_sel = np.where(p_tr >= args.p_thr)[0]
    te_sel = np.where(p_te >= args.p_thr)[0]
    print(f"[{args.tag}] depth={args.depth} stride={args.stride} p_thr={args.p_thr} | train={len(tr_sel):,}, test={len(te_sel):,}", flush=True)

    def run_subset(df, sel, label):
        ucis = df["moves_uci"].iloc[sel].tolist()
        bs = 120
        tasks = [(ucis[i:i + bs], args.depth, args.stride, args.start_ply, args.max_ply) for i in range(0, len(ucis), bs)]
        t0 = time.perf_counter()
        chunks = []
        with mp.Pool(args.workers, initializer=_init_worker) as pool:
            for k, res in enumerate(pool.imap(_eval_batch, tasks), 1):
                chunks.append(res)
                if k % 15 == 0 or k == len(tasks):
                    done = min(len(ucis), k * bs)
                    dt = time.perf_counter() - t0
                    print(f"  [{label}] {done:6,}/{len(ucis):,} ({done/max(1,len(ucis))*100:5.1f}%) | {dt:5.1f}s | {done/max(0.01,dt):5.1f} games/s", flush=True)
        arr = np.zeros((len(df), len(COL_NAMES)), dtype=np.float32)
        if chunks:
            arr[sel] = np.concatenate(chunks, axis=0)
        return arr

    arr_tr = run_subset(mt, tr_sel, "train")
    arr_te = run_subset(me, te_sel, "test")

    cols = [f"{args.tag}_{c}" for c in COL_NAMES]
    pd.DataFrame(arr_tr, columns=cols).to_pickle(PRED_DIR / f"{args.tag}_oof.pkl")
    pd.DataFrame(arr_te, columns=cols).to_pickle(PRED_DIR / f"{args.tag}_test.pkl")

    # Quick correlation report on synthetic subset
    syn = p_tr >= 0.5
    if syn.sum() > 100:
        y = mt["avg_elo"].values[syn]
        corrs = {c: np.corrcoef(arr_tr[syn, j], y)[0, 1] for j, c in enumerate(COL_NAMES)}
        top = sorted(corrs.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10]
        print(f"\n[{args.tag}] Top 10 |corr| on synth (n={syn.sum():,}):")
        for k, v in top:
            print(f"  {k:20s}: {v:+.4f}")


if __name__ == "__main__":
    main()

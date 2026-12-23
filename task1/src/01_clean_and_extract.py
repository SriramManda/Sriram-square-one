"""
Stage 1: Audited data cleaning, duplicate coalescing, strict 5-fold CV split,
and parallel pure-Python bitboard + qsearch-every-ply feature extraction.

Produces cached arrays in task1/cache/
(zero external engines, zero external datasets — strictly train.csv & test.csv).
"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

REPO_TASK2 = str(Path(__file__).resolve().parents[2] / "task2")
sys.path.insert(0, REPO_TASK2)
import bot  # noqa: E402

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CACHE_DIR = Path(__file__).resolve().parents[1] / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

MAX_SEQ_LEN = 160
N_CONT_FEATS = 14
ZOB_PLIES = (2, 4, 6, 8, 10, 12, 14, 16, 18, 20)
PAWN_ZOB_PLIES = (10, 20, 30, 40)
SNAP_PLIES = (12, 20, 30, 45, 65)  # + final board => 6 snapshots total

RES_MAP = {
    "1-0": "W", "1 - 0": "W", "white_won": "W", "white won": "W",
    "0-1": "B", "0 - 1": "B", "black_won": "B", "black won": "B",
    "1/2-1/2": "D", "draw": "D", "0.5/0.5": "D", "0.5-0.5": "D",
    "0.5 - 0.5": "D", "0.5, 0.5": "D",
}
PROMO_MAP = {"n": 2, "b": 3, "r": 4, "q": 5}
MAT_VAL = (0, 1, 3, 3, 5, 9, 0, 1, 3, 3, 5, 9, 0)
PHASE_PIECE = (0, 0, 1, 1, 2, 4, 0, 0, 1, 1, 2, 4, 0)
CENTER_SQ = (27, 28, 35, 36)  # d4, e4, d5, e5
EXT_CENTER_SQ = (18, 19, 20, 21, 26, 27, 28, 29, 34, 35, 36, 37, 42, 43, 44, 45)
CENTER_BB = (1 << 27) | (1 << 28) | (1 << 35) | (1 << 36)
EXT_CENTER_BB = 0
for _sq in EXT_CENTER_SQ:
    EXT_CENTER_BB |= 1 << _sq

_MOVE_NUM_RE = re.compile(r"\b\d+\.\s*")


def norm_result(s: str) -> str:
    return RES_MAP.get(s.strip().lower(), "MISS")


def norm_tc(s: str) -> str:
    t = s.strip().lower()
    if t in ("", "?", "unknown"):
        return "MISS"
    return t


def parse_tc_fields(tc: str) -> Tuple[float, float, float, int, int, int]:
    """Returns (base_sec, inc_sec, eff_sec, is_rapid, is_classical, is_exact)."""
    if tc == "MISS":
        return -1.0, -1.0, -1.0, 0, 0, 0
    if "+" in tc:
        a, b = tc.split("+", 1)
        base, inc = float(a), float(b)
        eff = base + 40.0 * inc
        is_rapid = 1 if base < 1200 else 0
        is_classical = 1 if base >= 1200 else 0
        return base, inc, eff, is_rapid, is_classical, 1
    if tc == "rapid":
        return 600.0, 0.0, 600.0, 1, 0, 0
    if tc == "classical":
        return 1800.0, 0.0, 1800.0, 0, 1, 0
    return -1.0, -1.0, -1.0, 0, 0, 0


def coalesce_duplicates(df: pd.DataFrame, is_train: bool) -> pd.DataFrame:
    """Deduplicate by game_id, keeping the cleanest/richest field value across copies."""
    def pick_tc(vals: pd.Series) -> str:
        normed = [norm_tc(v) for v in vals]
        # Prefer exact N+N over rapid/classical over MISS
        for v in normed:
            if "+" in v:
                return v
        for v in normed:
            if v != "MISS":
                return v
        return "MISS"

    def pick_res(vals: pd.Series) -> str:
        normed = [norm_result(v) for v in vals]
        for v in normed:
            if v != "MISS":
                return v
        return "MISS"

    def pick_san(vals: pd.Series) -> str:
        # Prefer unnumbered clean copy if identical after stripping move numbers
        for v in vals:
            s = v.strip()
            if s and not s.startswith("1."):
                return s
        return vals.iloc[0].strip()

    def pick_elo(vals: pd.Series) -> Tuple[float, int]:
        has_q = 0
        clean = np.nan
        for raw in vals:
            s = raw.strip()
            q = 1 if s.endswith("?") else 0
            has_q = max(has_q, q)
            num_s = s.rstrip("?")
            try:
                v = float(num_s)
            except Exception:
                continue
            if 800.0 <= v <= 1800.0:
                if q == 0:
                    return v, 0
                clean = v
        return clean, has_q

    df = df.copy()
    df["gid"] = df["game_id"].astype(int)
    dup_mask = df.duplicated("gid", keep=False)
    uniq = df[~dup_mask].copy()
    dups = df[dup_mask].copy()

    # Fast vectorized path for unique rows
    uniq["tc_norm"] = uniq["time_control"].map(norm_tc)
    uniq["res_norm"] = uniq["result"].map(norm_result)
    uniq["san_clean"] = uniq["moves_san"].str.replace(_MOVE_NUM_RE, "", regex=True).str.strip()
    if is_train:
        w_s = uniq["white_elo"].str.strip()
        b_s = uniq["black_elo"].str.strip()
        uniq["w_prov"] = w_s.str.endswith("?").astype(int)
        uniq["b_prov"] = b_s.str.endswith("?").astype(int)
        uniq["white_elo_num"] = pd.to_numeric(w_s.str.rstrip("?"), errors="coerce")
        uniq["black_elo_num"] = pd.to_numeric(b_s.str.rstrip("?"), errors="coerce")

    rows = []
    for gid, grp in dups.groupby("gid"):
        r0 = grp.iloc[0].to_dict()
        r0["tc_norm"] = pick_tc(grp["time_control"])
        r0["res_norm"] = pick_res(grp["result"])
        san_raw = pick_san(grp["moves_san"])
        r0["san_clean"] = _MOVE_NUM_RE.sub("", san_raw).strip()
        if is_train:
            wv, wq = pick_elo(grp["white_elo"])
            bv, bq = pick_elo(grp["black_elo"])
            r0["white_elo_num"] = wv
            r0["black_elo_num"] = bv
            r0["w_prov"] = wq
            r0["b_prov"] = bq
        rows.append(r0)

    if rows:
        out = pd.concat([uniq, pd.DataFrame(rows)], ignore_index=True)
    else:
        out = uniq.reset_index(drop=True)
    out = out.sort_values("gid").reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# Per-game parallel feature & sequence extractor
# ---------------------------------------------------------------------------
_WORKER_ENG: bot.Engine = None  # type: ignore


def _init_worker() -> None:
    global _WORKER_ENG
    _WORKER_ENG = bot.Engine()
    _WORKER_ENG.deadline = 1e18


def _parse_uci(pos: bot.Position, u: str) -> int:
    frm = (ord(u[0]) - 97) + (ord(u[1]) - 49) * 8
    to = (ord(u[2]) - 97) + (ord(u[3]) - 49) * 8
    promo = PROMO_MAP[u[4]] if len(u) == 5 else 0
    pc = pos.board[frm]
    flag = 0
    if (pc == bot.WK or pc == bot.BK) and abs((frm & 7) - (to & 7)) == 2:
        flag = bot.FLAG_CASTLE
    elif pc == bot.WP or pc == bot.BP:
        if to == pos.ep:
            flag = bot.FLAG_EP
        elif abs(to - frm) == 16:
            flag = bot.FLAG_PAWN_DOUBLE
    return frm | (to << 6) | (promo << 12) | (flag << 15)


def _count_legal_fast(pos: bot.Position) -> int:
    cnt = 0
    for mv in pos.gen_moves(False):
        if pos.make_move(mv):
            cnt += 1
            pos.unmake_move()
    return cnt


def _stats_summary(arr: List[float], prefix: str, out: Dict[str, float]) -> None:
    n = len(arr)
    if n == 0:
        out[f"{prefix}_mean"] = 0.0
        out[f"{prefix}_med"] = 0.0
        out[f"{prefix}_std"] = 0.0
        out[f"{prefix}_p90"] = 0.0
        out[f"{prefix}_max"] = 0.0
        return
    a = np.asarray(arr, dtype=np.float32)
    out[f"{prefix}_mean"] = float(a.mean())
    out[f"{prefix}_med"] = float(np.median(a))
    out[f"{prefix}_std"] = float(a.std())
    out[f"{prefix}_p90"] = float(np.quantile(a, 0.90))
    out[f"{prefix}_max"] = float(a.max())


def _process_batch(args: Tuple[List[str], List[str], List[str]]) -> Tuple[List[Dict[str, float]], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ucis_list, sans_list, res_list = args
    eng = _WORKER_ENG
    eng.deadline = 1e18
    # Keep pawn cache bounded per batch
    eng.pawn_cache.clear()

    m = len(ucis_list)
    feats_out: List[Dict[str, float]] = []
    zob_arr = np.zeros((m, len(ZOB_PLIES)), dtype=np.uint64)
    pzob_arr = np.zeros((m, len(PAWN_ZOB_PLIES)), dtype=np.uint64)
    seq_mv = np.zeros((m, MAX_SEQ_LEN), dtype=np.uint16)
    seq_ct = np.zeros((m, MAX_SEQ_LEN, N_CONT_FEATS), dtype=np.float16)
    snaps = np.zeros((m, len(SNAP_PLIES) + 1, 64), dtype=np.uint8)

    WP, WN, WB, WR, WQ, WK = bot.WP, bot.WN, bot.WB, bot.WR, bot.WQ, bot.WK
    BP, BN, BB, BR, BQ, BK = bot.BP, bot.BN, bot.BB, bot.BR, bot.BQ, bot.BK
    FILE_BB, RANK_BB, ADJ_FILES = bot.FILE_BB, bot.RANK_BB, bot.ADJ_FILES
    MASK64 = bot.MASK64

    for idx in range(m):
        uci_str = ucis_list[idx]
        san_str = sans_list[idx]
        raw_res = res_list[idx]
        toks = uci_str.split()
        san_toks = san_str.split()
        n_toks = len(toks)

        pos = bot.Position()
        pos.load_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        seen_zob: Dict[int, int] = {pos.zob: 1}
        zob_ply_map = {p: i for i, p in enumerate(ZOB_PLIES)}
        pzob_ply_map = {p: i for i, p in enumerate(PAWN_ZOB_PLIES)}
        snap_ply_map = {p: i for i, p in enumerate(SNAP_PLIES)}

        # Compute initial qsearch eval (White perspective)
        eng.nodes = 0
        q_prev = eng.qsearch(pos, -2000, 2000, 0)  # White to move
        st_prev = eng.evaluate(pos)

        evals_w: List[float] = [float(q_prev)]
        st_evals_w: List[float] = [float(st_prev)]
        mat_diffs: List[int] = [0]
        losses = [[], []]
        losses_op = [[], []]   # ply < 20
        losses_mg = [[], []]   # phase >= 9 and ply >= 20
        losses_eg = [[], []]   # phase < 9
        losses_last10 = [[], []]
        hang_after = [[], []]
        static_swings = [[], []]
        move_dists = [[], []]
        retreats = [0, 0]
        in_enemy_half = [0, 0]
        shuffles = [0, 0]
        prev_piece_to = [-1, -1]
        prev_piece_from = [-1, -1]
        same_piece_twice_op = [0, 0]
        last_moved_pc_sq = [-1, -1]
        queen_moves_op = [0, 0]
        king_moves_op = [0, 0]
        king_moves_mg = [0, 0]
        king_moves_eg = [0, 0]
        king_rank_mg_sum = [0, 0]
        king_rank_mg_cnt = [0, 0]
        center_pawn_op = [0, 0]
        edge_pawn_op = [0, 0]
        f_pawn_op = [0, 0]
        castle_ply = [-1, -1]
        castled_k = [0, 0]
        castled_q = [0, 0]
        lost_castle_ply = [-1, -1]
        checks_given = [0, 0]
        caps = [0, 0]
        caps_op = [0, 0]
        caps_mg = [0, 0]
        caps_eg = [0, 0]
        promos = [0, 0]
        underpromos = [0, 0]
        ep_caps = [0, 0]
        piece_mv_cnt = [[0] * 7, [0] * 7]  # idx 1..6
        piece_mv_op = [[0] * 7, [0] * 7]
        piece_mv_eg = [[0] * 7, [0] * 7]
        first_check_ply = [-1, -1]
        first_cap_ply = -1
        first_minor_cap_ply = -1
        first_queen_mv_ply = [-1, -1]
        first_rook_mv_ply = [-1, -1]
        first_promo_ply = -1
        last_cap_ply = -1
        queen_trade_ply = -1
        queens_traded = 0
        reached_eg = 0
        reached_mg_end = 0
        op_plies = 0
        mg_plies = 0
        eg_plies = 0
        max_halfmove = 0
        rep_count = 0
        recap_opp = [0, 0]
        recap_hit = [0, 0]
        last_cap_sq = -1
        cur_cap_streak = 0
        max_cap_streak = 0
        cap_streak_cnt = 0
        first_blun300_ply = [-1, -1]
        first_blun500_ply = [-1, -1]
        op_blun_cnt = [0, 0]
        missed_free_cnt = [0, 0]
        blunder_q_cnt = [0, 0]
        blunder_r_cnt = [0, 0]
        unique_sq = [set(), set()]
        visited_uci = [set(), set()]
        minor_dev_6 = [0, 0]
        minor_dev_10 = [0, 0]
        minor_dev_16 = [0, 0]
        minor_dev_20 = [0, 0]
        center_occ_10 = [0, 0]
        center_occ_20 = [0, 0]
        center_att_10 = [0, 0]
        center_att_20 = [0, 0]
        w_iso_20 = b_iso_20 = w_dbl_20 = b_dbl_20 = w_pas_20 = b_pas_20 = 0
        w_iso_40 = b_iso_40 = w_dbl_40 = b_dbl_40 = w_pas_40 = b_pas_40 = 0
        mob_op = [[], []]
        mob_mg = [[], []]
        mob_eg = [[], []]
        bpair_ply = [0, 0]
        rook_open_sum = [0, 0]
        rook_7th_sum = [0, 0]
        conn_rook_sum = [0, 0]
        eval_samples_cnt = 0
        king_shield_mg_sum = [0, 0]
        king_shield_mg_cnt = [0, 0]
        space_sum = [0, 0]
        # Track starting minor squares for dev
        w_minors_home = {1, 2, 5, 6}
        b_minors_home = {57, 58, 61, 62}
        w_dev_done = set()
        b_dev_done = set()
        w_dev_plies = []
        b_dev_plies = []

        # Material delta helper from pbb
        def mat_diff_fn() -> int:
            pb = pos.pbb
            return (
                pb[WP].bit_count() + 3 * (pb[WN].bit_count() + pb[WB].bit_count())
                + 5 * pb[WR].bit_count() + 9 * pb[WQ].bit_count()
                - pb[BP].bit_count() - 3 * (pb[BN].bit_count() + pb[BB].bit_count())
                - 5 * pb[BR].bit_count() - 9 * pb[BQ].bit_count()
            )

        def pawn_struct_fn():
            wp = pos.pbb[WP]
            bp = pos.pbb[BP]
            wi = wd = wp_c = bi = bd = bp_c = 0
            b = wp
            while b:
                lsb = b & -b
                sq = lsb.bit_length() - 1
                f = sq & 7
                if not (wp & ADJ_FILES[f]):
                    wi += 1
                if wp & bot.W_FRONT_MASK[sq]:
                    wd += 1
                if not (bp & bot.W_PASSED_MASK[sq]):
                    wp_c += 1
                b ^= lsb
            b = bp
            while b:
                lsb = b & -b
                sq = lsb.bit_length() - 1
                f = sq & 7
                if not (bp & ADJ_FILES[f]):
                    bi += 1
                if bp & bot.B_FRONT_MASK[sq]:
                    bd += 1
                if not (wp & bot.B_PASSED_MASK[sq]):
                    bp_c += 1
                b ^= lsb
            return wi, wd, wp_c, bi, bd, bp_c

        def record_board_metrics(cur_ply: int) -> None:
            nonlocal w_iso_20, b_iso_20, w_dbl_20, b_dbl_20, w_pas_20, b_pas_20
            nonlocal w_iso_40, b_iso_40, w_dbl_40, b_dbl_40, w_pas_40, b_pas_40
            nonlocal eval_samples_cnt
            pb = pos.pbb
            wp, bp = pb[WP], pb[BP]
            wp_att = ((wp & bot.NOT_FILE_A) << 7) | ((wp & bot.NOT_FILE_H) << 9)
            bp_att = ((bp & bot.NOT_FILE_H) >> 7) | ((bp & bot.NOT_FILE_A) >> 9)
            if cur_ply == 6:
                minor_dev_6[0] = 4 - sum(1 for sq in w_minors_home if pos.board[sq] in (WN, WB))
                minor_dev_6[1] = 4 - sum(1 for sq in b_minors_home if pos.board[sq] in (BN, BB))
            elif cur_ply == 10:
                minor_dev_10[0] = 4 - sum(1 for sq in w_minors_home if pos.board[sq] in (WN, WB))
                minor_dev_10[1] = 4 - sum(1 for sq in b_minors_home if pos.board[sq] in (BN, BB))
                center_occ_10[0] = (pos.occ[0] & CENTER_BB).bit_count()
                center_occ_10[1] = (pos.occ[1] & CENTER_BB).bit_count()
                center_att_10[0] = (wp_att & CENTER_BB).bit_count()
                center_att_10[1] = (bp_att & CENTER_BB).bit_count()
            elif cur_ply == 16:
                minor_dev_16[0] = 4 - sum(1 for sq in w_minors_home if pos.board[sq] in (WN, WB))
                minor_dev_16[1] = 4 - sum(1 for sq in b_minors_home if pos.board[sq] in (BN, BB))
            elif cur_ply == 20:
                minor_dev_20[0] = 4 - sum(1 for sq in w_minors_home if pos.board[sq] in (WN, WB))
                minor_dev_20[1] = 4 - sum(1 for sq in b_minors_home if pos.board[sq] in (BN, BB))
                center_occ_20[0] = (pos.occ[0] & CENTER_BB).bit_count()
                center_occ_20[1] = (pos.occ[1] & CENTER_BB).bit_count()
                center_att_20[0] = (wp_att & CENTER_BB).bit_count()
                center_att_20[1] = (bp_att & CENTER_BB).bit_count()
                w_iso_20, w_dbl_20, w_pas_20, b_iso_20, b_dbl_20, b_pas_20 = pawn_struct_fn()
            elif cur_ply == 40:
                w_iso_40, w_dbl_40, w_pas_40, b_iso_40, b_dbl_40, b_pas_40 = pawn_struct_fn()

            # Sampled positional metrics every 4 plies
            if cur_ply % 4 == 0:
                eval_samples_cnt += 1
                if pb[WB] & (pb[WB] - 1):
                    bpair_ply[0] += 1
                if pb[BB] & (pb[BB] - 1):
                    bpair_ply[1] += 1
                # Space (pawn attacks in center space)
                space_sum[0] += (wp_att & bot.W_CENTER_SPACE).bit_count()
                space_sum[1] += (bp_att & bot.B_CENTER_SPACE).bit_count()
                # Rook open files / 7th / connected
                wrs = []
                rb = pb[WR]
                while rb:
                    lsb = rb & -rb
                    rsq = lsb.bit_length() - 1
                    wrs.append(rsq)
                    if not ((wp | bp) & FILE_BB[rsq & 7]):
                        rook_open_sum[0] += 1
                    if (rsq >> 3) == 6:
                        rook_7th_sum[0] += 1
                    rb ^= lsb
                if len(wrs) == 2:
                    r0, r1 = wrs[0], wrs[1]
                    if (r0 >> 3) == (r1 >> 3) or (r0 & 7) == (r1 & 7):
                        conn_rook_sum[0] += 1
                brs = []
                rb = pb[BR]
                while rb:
                    lsb = rb & -rb
                    rsq = lsb.bit_length() - 1
                    brs.append(rsq)
                    if not ((wp | bp) & FILE_BB[rsq & 7]):
                        rook_open_sum[1] += 1
                    if (rsq >> 3) == 1:
                        rook_7th_sum[1] += 1
                    rb ^= lsb
                if len(brs) == 2:
                    r0, r1 = brs[0], brs[1]
                    if (r0 >> 3) == (r1 >> 3) or (r0 & 7) == (r1 & 7):
                        conn_rook_sum[1] += 1
                # King shield in MG
                if pos.phase >= 10:
                    king_shield_mg_sum[0] += (wp & bot.W_SHIELD_MASK[pos.ksq[0]]).bit_count()
                    king_shield_mg_cnt[0] += 1
                    king_shield_mg_sum[1] += (bp & bot.B_SHIELD_MASK[pos.ksq[1]]).bit_count()
                    king_shield_mg_cnt[1] += 1

        # Exact legal move replay
        last_mating_pt = 0
        illegal_flag = 0
        prev_cr = [3, 12]
        last_pc_moved = 0
        last_cap_pc = 0

        for ply in range(n_toks):
            u = toks[ply]
            side = ply & 1
            frm = (ord(u[0]) - 97) + (ord(u[1]) - 49) * 8
            to = (ord(u[2]) - 97) + (ord(u[3]) - 49) * 8
            promo = PROMO_MAP[u[4]] if len(u) == 5 else 0
            pc = pos.board[frm]
            cap = pos.board[to]
            flag = 0
            if (pc == WK or pc == BK) and abs((frm & 7) - (to & 7)) == 2:
                flag = bot.FLAG_CASTLE
            elif pc == WP or pc == BP:
                if to == pos.ep:
                    flag = bot.FLAG_EP
                elif abs(to - frm) == 16:
                    flag = bot.FLAG_PAWN_DOUBLE
            mv = frm | (to << 6) | (promo << 12) | (flag << 15)

            pt = pc if pc <= 6 else pc - 6
            is_cap = 1 if (cap != 0 or flag == bot.FLAG_EP) else 0
            cap_pt = (1 if flag == bot.FLAG_EP else (cap if cap <= 6 else cap - 6)) if is_cap else 0
            phase_before = pos.phase

            # Mobility sample every 8 plies for side to move
            if ply % 4 == 0 or (ply >= 8 and ply <= 16):
                lm = _count_legal_fast(pos)
                if ply < 20:
                    mob_op[side].append(lm)
                elif phase_before >= 9:
                    mob_mg[side].append(lm)
                else:
                    mob_eg[side].append(lm)
            else:
                lm = -1

            # Check immediate hanging material available BEFORE move? (handled via qsearch loss!)
            if not pos.make_move(mv):
                illegal_flag = 1
                break

            cur_ply = ply + 1
            gives_chk = 1 if pos.in_check(pos.side) else 0
            last_mating_pt = pt
            last_pc_moved = pt
            last_cap_pc = cap_pt

            # Compute qsearch eval (White perspective)
            eng.nodes = 0
            q_raw = eng.qsearch(pos, -2000, 2000, 0)
            q_w = q_raw if pos.side == 0 else -q_raw
            st_raw = eng.evaluate(pos)
            st_w = st_raw if pos.side == 0 else -st_raw
            evals_w.append(float(q_w))
            st_evals_w.append(float(st_w))

            # Loss from mover's perspective
            raw_drop = (q_prev - q_w) if side == 0 else (q_w - q_prev)
            loss = float(min(max(0, raw_drop), 1500))
            st_drop = (st_prev - st_w) if side == 0 else (st_w - st_prev)
            static_swings[side].append(float(min(max(-1500, st_drop), 1500)))
            q_prev = q_w
            st_prev = st_w

            # Also track best hanging piece left en prise (fast)
            if loss >= 300:
                if first_blun300_ply[side] == -1:
                    first_blun300_ply[side] = cur_ply
                if loss >= 500 and first_blun500_ply[side] == -1:
                    first_blun500_ply[side] = cur_ply
            if ply < 20 and loss >= 150:
                op_blun_cnt[side] += 1
            if cap_pt == 0 and loss >= 700:
                blunder_q_cnt[side] += 1
            elif cap_pt == 0 and loss >= 400:
                blunder_r_cnt[side] += 1
            losses[side].append(loss)

            # Sequence tensor fill
            if ply < MAX_SEQ_LEN:
                # Compact token: from(6) + to(6)*64 + promo(0..4)*4096 -> max 20479 < 65535
                p_idx = (promo - 1) if promo >= 2 else 0  # 0=none, 1=N, 2=B, 3=R, 4=Q
                seq_mv[idx, ply] = frm + (to << 6) + (p_idx << 12)
                md = mat_diff_fn()
                seq_ct[idx, ply, 0] = np.float16(max(-1.0, min(1.0, q_w / 1000.0)))
                seq_ct[idx, ply, 1] = np.float16(max(-1.0, min(1.0, st_w / 1000.0)))
                seq_ct[idx, ply, 2] = np.float16(loss / 1000.0)
                seq_ct[idx, ply, 3] = np.float16(max(-1.0, min(1.0, st_drop / 1000.0)))
                seq_ct[idx, ply, 4] = np.float16(md / 20.0)
                seq_ct[idx, ply, 5] = np.float16(pos.phase / 24.0)
                seq_ct[idx, ply, 6] = np.float16(float(pt) / 6.0)
                seq_ct[idx, ply, 7] = np.float16(float(cap_pt) / 6.0)
                seq_ct[idx, ply, 8] = np.float16(float(is_cap))
                seq_ct[idx, ply, 9] = np.float16(float(gives_chk))
                seq_ct[idx, ply, 10] = np.float16(1.0 if flag == bot.FLAG_CASTLE else 0.0)
                seq_ct[idx, ply, 11] = np.float16(1.0 if promo else 0.0)
                seq_ct[idx, ply, 12] = np.float16(min(1.0, pos.halfmove / 50.0))
                seq_ct[idx, ply, 13] = np.float16(float(side))

            # Track phase buckets
            if ply < 20:
                op_plies += 1
                losses_op[side].append(loss)
                piece_mv_op[side][pt] += 1
                if pt == 5:
                    queen_moves_op[side] += 1
                elif pt == 6:
                    king_moves_op[side] += 1
                elif pt == 1:
                    f = frm & 7
                    if f in (2, 3, 4):
                        center_pawn_op[side] += 1
                    elif f in (0, 7):
                        edge_pawn_op[side] += 1
                    elif f == 5:
                        f_pawn_op[side] += 1
                if frm == last_moved_pc_sq[side] and flag != bot.FLAG_CASTLE:
                    same_piece_twice_op[side] += 1
                last_moved_pc_sq[side] = to
            elif phase_before >= 9:
                mg_plies += 1
                losses_mg[side].append(loss)
                if pt == 6:
                    king_moves_mg[side] += 1
                kr = (pos.ksq[side] >> 3) if side == 0 else (7 - (pos.ksq[side] >> 3))
                king_rank_mg_sum[side] += kr
                king_rank_mg_cnt[side] += 1
            else:
                if not reached_eg:
                    reached_eg = 1
                eg_plies += 1
                losses_eg[side].append(loss)
                piece_mv_eg[side][pt] += 1
                if pt == 6:
                    king_moves_eg[side] += 1

            if ply >= n_toks - 10:
                losses_last10[side].append(loss)

            # Development timing
            if side == 0 and frm in w_minors_home and pt in (2, 3) and frm not in w_dev_done:
                w_dev_done.add(frm)
                w_dev_plies.append(cur_ply)
            elif side == 1 and frm in b_minors_home and pt in (2, 3) and frm not in b_dev_done:
                b_dev_done.add(frm)
                b_dev_plies.append(cur_ply)

            # Movement geometry & repetition
            piece_mv_cnt[side][pt] += 1
            dr = (to >> 3) - (frm >> 3)
            df = (to & 7) - (frm & 7)
            move_dists[side].append(abs(dr) + abs(df))
            if (side == 0 and dr < 0) or (side == 1 and dr > 0):
                retreats[side] += 1
            if (side == 0 and (to >> 3) >= 4) or (side == 1 and (to >> 3) <= 3):
                in_enemy_half[side] += 1
            if frm == prev_piece_to[side] and to == prev_piece_from[side]:
                shuffles[side] += 1
            prev_piece_from[side] = frm
            prev_piece_to[side] = to

            unique_sq[side].add(to)
            visited_uci[side].add(u)

            # Castling
            if flag == bot.FLAG_CASTLE:
                castle_ply[side] = cur_ply
                if (to & 7) == 6:
                    castled_k[side] = 1
                else:
                    castled_q[side] = 1
            side_cr = (pos.cr & 3) if side == 0 else (pos.cr & 12)
            if castle_ply[side] == -1 and lost_castle_ply[side] == -1 and side_cr == 0 and prev_cr[side] != 0:
                lost_castle_ply[side] = cur_ply
            prev_cr[side] = side_cr

            if pt == 5 and first_queen_mv_ply[side] == -1:
                first_queen_mv_ply[side] = cur_ply
            if pt == 4 and first_rook_mv_ply[side] == -1:
                first_rook_mv_ply[side] = cur_ply
            if gives_chk:
                checks_given[side] += 1
                if first_check_ply[side] == -1:
                    first_check_ply[side] = cur_ply

            # Captures, recaptures, streaks
            if last_cap_sq != -1:
                recap_opp[side] += 1
                if to == last_cap_sq and is_cap:
                    recap_hit[side] += 1
                last_cap_sq = -1

            if is_cap:
                caps[side] += 1
                cur_cap_streak += 1
                if cur_cap_streak > max_cap_streak:
                    max_cap_streak = cur_cap_streak
                if cur_cap_streak == 2:
                    cap_streak_cnt += 1
                last_cap_sq = to
                last_cap_ply = cur_ply
                if first_cap_ply == -1:
                    first_cap_ply = cur_ply
                if first_minor_cap_ply == -1 and cap_pt in (2, 3):
                    first_minor_cap_ply = cur_ply
                if ply < 20:
                    caps_op[side] += 1
                elif phase_before >= 9:
                    caps_mg[side] += 1
                else:
                    caps_eg[side] += 1
                if flag == bot.FLAG_EP:
                    ep_caps[side] += 1
            else:
                cur_cap_streak = 0

            if promo:
                promos[side] += 1
                if promo != 5:
                    underpromos[side] += 1
                if first_promo_ply == -1:
                    first_promo_ply = cur_ply

            if not queens_traded and pos.pbb[WQ] == 0 and pos.pbb[BQ] == 0:
                queens_traded = 1
                queen_trade_ply = cur_ply

            if pos.halfmove > max_halfmove:
                max_halfmove = pos.halfmove
            sc_z = seen_zob.get(pos.zob, 0) + 1
            seen_zob[pos.zob] = sc_z
            if sc_z >= 2:
                rep_count += 1

            mat_diffs.append(mat_diff_fn())

            if cur_ply in zob_ply_map:
                zob_arr[idx, zob_ply_map[cur_ply]] = np.uint64(pos.zob & MASK64)
            if cur_ply in pzob_ply_map:
                pzob_arr[idx, pzob_ply_map[cur_ply]] = np.uint64(pos.pawn_zob & MASK64)
            if cur_ply in snap_ply_map:
                snaps[idx, snap_ply_map[cur_ply]] = np.asarray(pos.board, dtype=np.uint8)

            record_board_metrics(cur_ply)

        # Final board snapshot
        snaps[idx, len(SNAP_PLIES)] = np.asarray(pos.board, dtype=np.uint8)
        n_ply = len(evals_w) - 1

        # Exact chess termination reconstruction
        has_legal = any(pos.make_move(mv) and (pos.unmake_move() or True) for mv in pos.gen_moves(False))
        in_chk_final = pos.in_check(pos.side)
        is_mate = 1 if (not has_legal and in_chk_final) else 0
        is_stale = 1 if (not has_legal and not in_chk_final) else 0
        pbb = pos.pbb
        is_insuff = 0
        if not (pbb[WP] | pbb[BP] | pbb[WR] | pbb[BR] | pbb[WQ] | pbb[BQ]):
            minors = (pbb[WN] | pbb[WB] | pbb[BN] | pbb[BB]).bit_count()
            if minors <= 1:
                is_insuff = 1
        is_threefold = 1 if any(v >= 3 for v in seen_zob.values()) else 0
        is_fifty = 1 if pos.halfmove >= 100 else 0

        if is_mate:
            recon_res = "B" if pos.side == 0 else "W"
        elif is_stale or is_insuff or is_threefold or is_fifty:
            recon_res = "D"
        elif raw_res in ("W", "B", "D"):
            recon_res = raw_res
        else:
            # Infer from final eval if missing
            recon_res = "W" if evals_w[-1] > 150 else ("B" if evals_w[-1] < -150 else "D")

        is_resign = 1 if (not is_mate and not is_stale and not is_insuff and not is_threefold and not is_fifty) else 0
        res_w_win = 1.0 if recon_res == "W" else 0.0
        res_b_win = 1.0 if recon_res == "B" else 0.0
        res_draw = 1.0 if recon_res == "D" else 0.0

        # Final pawn structure & material/endgame descriptors
        wi_f, wd_f, wp_f, bi_f, bd_f, bp_f = pawn_struct_fn()
        final_md = mat_diffs[-1]
        final_ev = evals_w[-1]
        final_phase = pos.phase
        w_b_on_dark = bool(pbb[WB] & bot.DARK_SQ_BB)
        b_b_on_dark = bool(pbb[BB] & bot.DARK_SQ_BB)
        opp_colored_b = 1 if (
            pbb[WB] and pbb[BB]
            and not (pbb[WB] & (pbb[WB] - 1))
            and not (pbb[BB] & (pbb[BB] - 1))
            and (w_b_on_dark != b_b_on_dark)
        ) else 0
        is_rook_eg = 1 if (final_phase <= 6 and (pbb[WR] | pbb[BR]) and not (pbb[WQ] | pbb[BQ])) else 0
        is_pawn_eg = 1 if (final_phase == 0 and (pbb[WP] | pbb[BP])) else 0

        # Eval & material trajectory stats
        ev_arr = np.asarray(evals_w, dtype=np.float32)
        md_arr = np.asarray(mat_diffs, dtype=np.float32)
        ev_signs = np.sign(ev_arr)
        md_signs = np.sign(md_arr)
        ev_lead_chg = int(np.sum((ev_signs[1:] * ev_signs[:-1]) < 0))
        md_lead_chg = int(np.sum((md_signs[1:] * md_signs[:-1]) < 0))

        # Exact entropy of piece moves and SAN length
        def entropy(counts: List[int]) -> float:
            tot = sum(counts)
            if tot <= 0:
                return 0.0
            ent = 0.0
            for c in counts:
                if c > 0:
                    p = c / tot
                    ent -= p * math.log2(p)
            return ent

        # Build rich feature dict
        d: Dict[str, float] = {
            "n_ply": float(n_ply),
            "num_moves_clean": float((n_ply + 1) // 2),
            "op_plies": float(op_plies),
            "mg_plies": float(mg_plies),
            "eg_plies": float(eg_plies),
            "reached_eg": float(reached_eg),
            "final_phase": float(final_phase),
            "illegal_flag": float(illegal_flag),
            "is_mate": float(is_mate),
            "is_stale": float(is_stale),
            "is_insuff": float(is_insuff),
            "is_threefold": float(is_threefold),
            "is_fifty": float(is_fifty),
            "is_resign": float(is_resign),
            "res_w_win": res_w_win,
            "res_b_win": res_b_win,
            "res_draw": res_draw,
            "res_was_missing": 1.0 if raw_res == "MISS" else 0.0,
            "mating_pt": float(last_mating_pt if is_mate else 0),
            "final_mat_diff": float(final_md),
            "final_abs_mat_diff": float(abs(final_md)),
            "final_eval": float(final_ev),
            "final_abs_eval": float(abs(final_ev)),
            "eval_mean": float(ev_arr.mean()),
            "eval_std": float(ev_arr.std()),
            "eval_max": float(ev_arr.max()),
            "eval_min": float(ev_arr.min()),
            "eval_range": float(ev_arr.max() - ev_arr.min()),
            "eval_abs_mean": float(np.abs(ev_arr).mean()),
            "eval_abs_p90": float(np.quantile(np.abs(ev_arr), 0.90)),
            "eval_lead_chg": float(ev_lead_chg),
            "mat_lead_chg": float(md_lead_chg),
            "mat_abs_mean": float(np.abs(md_arr).mean()),
            "mat_std": float(md_arr.std()),
            "mat_max": float(md_arr.max()),
            "mat_min": float(md_arr.min()),
            "mat_swing_rate": float(np.mean(np.abs(np.diff(md_arr)))) if len(md_arr) > 1 else 0.0,
            "eval_swing_rate": float(np.mean(np.abs(np.diff(ev_arr)))) if len(ev_arr) > 1 else 0.0,
            "first_cap_ply": float(first_cap_ply),
            "first_minor_cap_ply": float(first_minor_cap_ply),
            "first_promo_ply": float(first_promo_ply),
            "last_cap_ply": float(last_cap_ply),
            "last_cap_gap": float(n_ply - last_cap_ply) if last_cap_ply > 0 else float(n_ply),
            "queens_traded": float(queens_traded),
            "queen_trade_ply": float(queen_trade_ply),
            "max_halfmove": float(max_halfmove),
            "rep_count": float(rep_count),
            "max_cap_streak": float(max_cap_streak),
            "cap_streak_cnt": float(cap_streak_cnt),
            "opp_colored_b": float(opp_colored_b),
            "is_rook_eg": float(is_rook_eg),
            "is_pawn_eg": float(is_pawn_eg),
            "total_pieces_final": float(pos.all_occ.bit_count()),
            "total_pawns_final": float((pbb[WP] | pbb[BP]).bit_count()),
            "w_iso_20": float(w_iso_20), "b_iso_20": float(b_iso_20),
            "w_dbl_20": float(w_dbl_20), "b_dbl_20": float(b_dbl_20),
            "w_pas_20": float(w_pas_20), "b_pas_20": float(b_pas_20),
            "w_iso_40": float(w_iso_40), "b_iso_40": float(b_iso_40),
            "w_dbl_40": float(w_dbl_40), "b_dbl_40": float(b_dbl_40),
            "w_pas_40": float(w_pas_40), "b_pas_40": float(b_pas_40),
            "w_iso_f": float(wi_f), "b_iso_f": float(bi_f),
            "w_dbl_f": float(wd_f), "b_dbl_f": float(bd_f),
            "w_pas_f": float(wp_f), "b_pas_f": float(bp_f),
            "eval_ply10": float(evals_w[10]) if len(evals_w) > 10 else float(evals_w[-1]),
            "eval_ply20": float(evals_w[20]) if len(evals_w) > 20 else float(evals_w[-1]),
            "eval_ply30": float(evals_w[30]) if len(evals_w) > 30 else float(evals_w[-1]),
            "eval_ply40": float(evals_w[40]) if len(evals_w) > 40 else float(evals_w[-1]),
            "eval_ply60": float(evals_w[60]) if len(evals_w) > 60 else float(evals_w[-1]),
            "abs_eval_ply10": float(abs(evals_w[10])) if len(evals_w) > 10 else float(abs(evals_w[-1])),
            "abs_eval_ply20": float(abs(evals_w[20])) if len(evals_w) > 20 else float(abs(evals_w[-1])),
            "abs_eval_ply30": float(abs(evals_w[30])) if len(evals_w) > 30 else float(abs(evals_w[-1])),
            "abs_eval_ply40": float(abs(evals_w[40])) if len(evals_w) > 40 else float(abs(evals_w[-1])),
            "st_eval_std": float(np.std(st_evals_w)),
            "san_avg_tok_len": float(np.mean([len(t) for t in san_toks])) if san_toks else 0.0,
        }

        # Exact winner-loser final material asymmetry
        if recon_res == "W":
            d["winner_mat_adv"] = float(final_md)
            d["winner_eval_adv"] = float(final_ev)
        elif recon_res == "B":
            d["winner_mat_adv"] = float(-final_md)
            d["winner_eval_adv"] = float(-final_ev)
        else:
            d["winner_mat_adv"] = float(abs(final_md))
            d["winner_eval_adv"] = float(abs(final_ev))

        # Per-side features + combined + diff
        inv_s = 1.0 / max(1, eval_samples_cnt)
        for s_i, sp in ((0, "w"), (1, "b")):
            ls = losses[s_i]
            n_s = max(1, len(ls))
            _stats_summary(ls, f"{sp}_loss", d)
            _stats_summary(losses_op[s_i], f"{sp}_loss_op", d)
            _stats_summary(losses_mg[s_i], f"{sp}_loss_mg", d)
            _stats_summary(losses_eg[s_i], f"{sp}_loss_eg", d)
            d[f"{sp}_loss_last10_mean"] = float(np.mean(losses_last10[s_i])) if losses_last10[s_i] else 0.0
            d[f"{sp}_blun50_rate"] = sum(x >= 50 for x in ls) / n_s
            d[f"{sp}_blun100_rate"] = sum(x >= 100 for x in ls) / n_s
            d[f"{sp}_blun150_rate"] = sum(x >= 150 for x in ls) / n_s
            d[f"{sp}_blun200_rate"] = sum(x >= 200 for x in ls) / n_s
            d[f"{sp}_blun300_rate"] = sum(x >= 300 for x in ls) / n_s
            d[f"{sp}_blun500_rate"] = sum(x >= 500 for x in ls) / n_s
            d[f"{sp}_blun800_rate"] = sum(x >= 800 for x in ls) / n_s
            d[f"{sp}_exact_rate"] = sum(x == 0 for x in ls) / n_s
            d[f"{sp}_exact15_rate"] = sum(x <= 15 for x in ls) / n_s
            d[f"{sp}_exact30_rate"] = sum(x <= 30 for x in ls) / n_s
            d[f"{sp}_log_acpl"] = math.log1p(d[f"{sp}_loss_mean"])
            d[f"{sp}_first_blun300_ply"] = float(first_blun300_ply[s_i])
            d[f"{sp}_first_blun500_ply"] = float(first_blun500_ply[s_i])
            d[f"{sp}_op_blun_cnt"] = float(op_blun_cnt[s_i])
            d[f"{sp}_blunder_q_cnt"] = float(blunder_q_cnt[s_i])
            d[f"{sp}_blunder_r_cnt"] = float(blunder_r_cnt[s_i])
            d[f"{sp}_st_swing_std"] = float(np.std(static_swings[s_i])) if static_swings[s_i] else 0.0
            d[f"{sp}_st_swing_abs"] = float(np.mean(np.abs(static_swings[s_i]))) if static_swings[s_i] else 0.0
            d[f"{sp}_castle_ply"] = float(castle_ply[s_i])
            d[f"{sp}_castled_k"] = float(castled_k[s_i])
            d[f"{sp}_castled_q"] = float(castled_q[s_i])
            d[f"{sp}_castled"] = float(castled_k[s_i] | castled_q[s_i])
            d[f"{sp}_lost_castle_ply"] = float(lost_castle_ply[s_i])
            d[f"{sp}_checks_rate"] = checks_given[s_i] / n_s
            d[f"{sp}_first_check_ply"] = float(first_check_ply[s_i])
            d[f"{sp}_cap_rate"] = caps[s_i] / n_s
            d[f"{sp}_cap_op"] = float(caps_op[s_i])
            d[f"{sp}_cap_mg"] = float(caps_mg[s_i])
            d[f"{sp}_cap_eg"] = float(caps_eg[s_i])
            d[f"{sp}_recap_rate"] = recap_hit[s_i] / max(1, recap_opp[s_i])
            d[f"{sp}_promo_cnt"] = float(promos[s_i])
            d[f"{sp}_underpromo_cnt"] = float(underpromos[s_i])
            d[f"{sp}_ep_cnt"] = float(ep_caps[s_i])
            d[f"{sp}_queen_mv_op"] = float(queen_moves_op[s_i])
            d[f"{sp}_king_mv_op"] = float(king_moves_op[s_i])
            d[f"{sp}_king_mv_mg"] = float(king_moves_mg[s_i])
            d[f"{sp}_king_mv_eg"] = float(king_moves_eg[s_i])
            d[f"{sp}_king_rank_mg"] = king_rank_mg_sum[s_i] / max(1, king_rank_mg_cnt[s_i])
            d[f"{sp}_center_pawn_op"] = float(center_pawn_op[s_i])
            d[f"{sp}_edge_pawn_op"] = float(edge_pawn_op[s_i])
            d[f"{sp}_f_pawn_op"] = float(f_pawn_op[s_i])
            d[f"{sp}_same_pc_twice_op"] = float(same_piece_twice_op[s_i])
            d[f"{sp}_first_q_ply"] = float(first_queen_mv_ply[s_i])
            d[f"{sp}_first_r_ply"] = float(first_rook_mv_ply[s_i])
            d[f"{sp}_mv_dist_mean"] = float(np.mean(move_dists[s_i])) if move_dists[s_i] else 0.0
            d[f"{sp}_retreat_rate"] = retreats[s_i] / n_s
            d[f"{sp}_enemy_half_rate"] = in_enemy_half[s_i] / n_s
            d[f"{sp}_shuffle_cnt"] = float(shuffles[s_i])
            d[f"{sp}_uniq_sq_ratio"] = len(unique_sq[s_i]) / 64.0
            d[f"{sp}_uniq_uci_ratio"] = len(visited_uci[s_i]) / n_s
            d[f"{sp}_pt_entropy"] = entropy(piece_mv_cnt[s_i][1:])
            for p_i in range(1, 7):
                d[f"{sp}_pt{p_i}_frac"] = piece_mv_cnt[s_i][p_i] / n_s
                d[f"{sp}_pt{p_i}_op"] = float(piece_mv_op[s_i][p_i])
            d[f"{sp}_dev6"] = float(minor_dev_6[s_i])
            d[f"{sp}_dev10"] = float(minor_dev_10[s_i])
            d[f"{sp}_dev16"] = float(minor_dev_16[s_i])
            d[f"{sp}_dev20"] = float(minor_dev_20[s_i])
            dp_list = w_dev_plies if s_i == 0 else b_dev_plies
            d[f"{sp}_avg_dev_ply"] = float(np.mean(dp_list)) if dp_list else 40.0
            d[f"{sp}_c_occ10"] = float(center_occ_10[s_i])
            d[f"{sp}_c_occ20"] = float(center_occ_20[s_i])
            d[f"{sp}_c_att10"] = float(center_att_10[s_i])
            d[f"{sp}_c_att20"] = float(center_att_20[s_i])
            d[f"{sp}_mob_op"] = float(np.mean(mob_op[s_i])) if mob_op[s_i] else 0.0
            d[f"{sp}_mob_mg"] = float(np.mean(mob_mg[s_i])) if mob_mg[s_i] else 0.0
            d[f"{sp}_mob_eg"] = float(np.mean(mob_eg[s_i])) if mob_eg[s_i] else 0.0
            d[f"{sp}_bpair_frac"] = bpair_ply[s_i] * inv_s
            d[f"{sp}_rook_open_avg"] = rook_open_sum[s_i] * inv_s
            d[f"{sp}_rook_7th_avg"] = rook_7th_sum[s_i] * inv_s
            d[f"{sp}_conn_rook_frac"] = conn_rook_sum[s_i] * inv_s
            d[f"{sp}_king_shield_mg"] = king_shield_mg_sum[s_i] / max(1, king_shield_mg_cnt[s_i])
            d[f"{sp}_space_avg"] = space_sum[s_i] * inv_s

        # Game-level combined averages & white-minus-black asymmetries
        for key in (
            "loss_mean", "loss_med", "loss_std", "loss_p90", "loss_max",
            "loss_op_mean", "loss_mg_mean", "loss_eg_mean", "loss_last10_mean",
            "blun50_rate", "blun100_rate", "blun150_rate", "blun200_rate",
            "blun300_rate", "blun500_rate", "blun800_rate",
            "exact_rate", "exact15_rate", "exact30_rate", "log_acpl",
            "op_blun_cnt", "blunder_q_cnt", "blunder_r_cnt",
            "st_swing_std", "st_swing_abs",
            "castled", "castle_ply", "checks_rate", "cap_rate", "recap_rate",
            "queen_mv_op", "king_mv_op", "center_pawn_op", "edge_pawn_op",
            "same_pc_twice_op", "mv_dist_mean", "retreat_rate", "enemy_half_rate",
            "shuffle_cnt", "uniq_sq_ratio", "pt_entropy",
            "dev6", "dev10", "dev16", "dev20", "avg_dev_ply",
            "c_occ10", "c_occ20", "c_att10", "c_att20",
            "mob_op", "mob_mg", "mob_eg", "bpair_frac",
            "rook_open_avg", "rook_7th_avg", "conn_rook_frac",
            "king_shield_mg", "space_avg",
        ):
            wv = d[f"w_{key}"]
            bv = d[f"b_{key}"]
            d[f"avg_{key}"] = 0.5 * (wv + bv)
            d[f"diff_{key}"] = wv - bv

        # Also overall combined exact rates across all plies
        all_l = losses[0] + losses[1]
        n_all = max(1, len(all_l))
        d["all_blun100_cnt"] = float(sum(x >= 100 for x in all_l))
        d["all_blun200_cnt"] = float(sum(x >= 200 for x in all_l))
        d["all_blun300_cnt"] = float(sum(x >= 300 for x in all_l))
        d["all_blun500_cnt"] = float(sum(x >= 500 for x in all_l))
        d["all_acpl_ratio_op_mg"] = d["avg_loss_op_mean"] / (d["avg_loss_mg_mean"] + 20.0)
        d["all_acpl_ratio_eg_mg"] = d["avg_loss_eg_mean"] / (d["avg_loss_mg_mean"] + 20.0)
        d["all_loss_p90_med_ratio"] = d["avg_loss_p90"] / (d["avg_loss_med"] + 20.0)
        # Reconstructed result tag stored outside float dict? Map W=1, B=-1, D=0
        d["recon_res_code"] = 1.0 if recon_res == "W" else (-1.0 if recon_res == "B" else 0.0)
        d["w_blun_rate_vs_win"] = d["w_blun200_rate"] - d["b_blun200_rate"]
        d["n_all_plies_check"] = float(n_all)

        feats_out.append(d)

    return feats_out, zob_arr, pzob_arr, seq_mv, seq_ct, snaps


def run_extraction(df: pd.DataFrame, tag: str, n_workers: int = 10, batch_size: int = 750):
    n = len(df)
    ucis = df["moves_uci"].tolist()
    sans = df["san_clean"].tolist()
    ress = df["res_norm"].tolist()
    batches = [
        (ucis[i:i + batch_size], sans[i:i + batch_size], ress[i:i + batch_size])
        for i in range(0, n, batch_size)
    ]
    print(f"[{tag}] extracting {n:,} games in {len(batches)} batches on {n_workers} cores...", flush=True)
    t0 = time.perf_counter()
    all_feats: List[Dict[str, float]] = []
    all_zob = []
    all_pzob = []
    all_mv = []
    all_ct = []
    all_snaps = []
    with mp.Pool(n_workers, initializer=_init_worker) as pool:
        for b_i, (fo, za, pza, sma, sca, sna) in enumerate(pool.imap(_process_batch, batches), 1):
            all_feats.extend(fo)
            all_zob.append(za)
            all_pzob.append(pza)
            all_mv.append(sma)
            all_ct.append(sca)
            all_snaps.append(sna)
            if b_i % 20 == 0 or b_i == len(batches):
                dt = time.perf_counter() - t0
                done = min(n, b_i * batch_size)
                rate = done / max(0.01, dt)
                print(f"  [{tag}] {done:7,}/{n:,} ({done/n*100:5.1f}%) | {dt:5.1f}s | {rate:6.0f} games/s", flush=True)

    feat_df = pd.DataFrame(all_feats).astype(np.float32)
    # Append clean time_control features
    tc_vals = [parse_tc_fields(x) for x in df["tc_norm"].tolist()]
    tc_arr = np.asarray(tc_vals, dtype=np.float32)
    for j, cname in enumerate(("tc_base", "tc_inc", "tc_eff", "tc_is_rapid", "tc_is_classical", "tc_is_exact")):
        feat_df[cname] = tc_arr[:, j]
    feat_df["tc_is_missing"] = (df["tc_norm"] == "MISS").astype(np.float32).values

    zob_all = np.concatenate(all_zob, axis=0)
    pzob_all = np.concatenate(all_pzob, axis=0)
    mv_all = np.concatenate(all_mv, axis=0)
    ct_all = np.concatenate(all_ct, axis=0)
    snap_all = np.concatenate(all_snaps, axis=0)

    feat_df.to_pickle(CACHE_DIR / f"tab_{tag}.pkl")
    np.save(CACHE_DIR / f"zob_{tag}.npy", zob_all)
    np.save(CACHE_DIR / f"pzob_{tag}.npy", pzob_all)
    np.save(CACHE_DIR / f"seq_mv_{tag}.npy", mv_all)
    np.save(CACHE_DIR / f"seq_ct_{tag}.npy", ct_all)
    np.save(CACHE_DIR / f"snaps_{tag}.npy", snap_all)
    print(f"[{tag}] saved: tab={feat_df.shape}, zob={zob_all.shape}, seq_mv={mv_all.shape}, seq_ct={ct_all.shape}, snaps={snap_all.shape}", flush=True)
    return feat_df


def main() -> None:
    t_start = time.perf_counter()
    print("=== LOADING RAW CSVs ===", flush=True)
    raw_tr = pd.read_csv(DATA_DIR / "train.csv", dtype=str, keep_default_na=False)
    raw_te = pd.read_csv(DATA_DIR / "test.csv", dtype=str, keep_default_na=False)
    print(f"raw train: {raw_tr.shape}, raw test: {raw_te.shape}", flush=True)

    tr = coalesce_duplicates(raw_tr, is_train=True)
    te = coalesce_duplicates(raw_te, is_train=False)
    print(f"dedup train: {tr.shape}, dedup test: {te.shape}", flush=True)

    # Filter corrupted Elo rows where either player is outside [800, 1800]
    valid_w = tr["white_elo_num"].between(800.0, 1800.0)
    valid_b = tr["black_elo_num"].between(800.0, 1800.0)
    bad_cnt = (~(valid_w & valid_b)).sum()
    print(f"dropping {bad_cnt} rows with corrupted out-of-[800,1800] Elo ({bad_cnt/len(tr)*100:.2f}%)", flush=True)
    tr = tr[valid_w & valid_b].reset_index(drop=True)
    tr["white_elo"] = tr["white_elo_num"].astype(np.float32)
    tr["black_elo"] = tr["black_elo_num"].astype(np.float32)
    tr["avg_elo"] = 0.5 * (tr["white_elo"] + tr["black_elo"])
    tr["diff_elo"] = tr["white_elo"] - tr["black_elo"]

    # Leak-free stratified 5-fold CV split on 20 quantile bins of avg_elo
    bins = pd.qcut(tr["avg_elo"], 20, labels=False, duplicates="drop")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tr["fold"] = -1
    for f, (_, va_idx) in enumerate(skf.split(tr, bins)):
        tr.loc[va_idx, "fold"] = f
    assert (tr["fold"] >= 0).all()

    meta_tr = tr[["gid", "moves_uci", "san_clean", "res_norm", "tc_norm", "white_elo", "black_elo", "avg_elo", "diff_elo", "w_prov", "b_prov", "fold"]].copy()
    meta_te = te[["gid", "moves_uci", "san_clean", "res_norm", "tc_norm"]].copy()
    meta_tr.to_pickle(CACHE_DIR / "meta_train.pkl")
    meta_te.to_pickle(CACHE_DIR / "meta_test.pkl")
    print(f"clean train saved: {meta_tr.shape}, test saved: {meta_te.shape}", flush=True)

    feat_tr = run_extraction(meta_tr, "train", n_workers=min(10, os.cpu_count() or 4), batch_size=750)
    feat_te = run_extraction(meta_te, "test", n_workers=min(10, os.cpu_count() or 4), batch_size=500)

    # Quick correlation check of top features vs avg_elo & diff_elo
    corrs = feat_tr.corrwith(meta_tr["avg_elo"]).dropna().sort_values()
    print("\n=== TOP 15 NEGATIVE CORRELATIONS WITH avg_elo ===")
    print(corrs.head(15).round(4).to_string())
    print("\n=== TOP 15 POSITIVE CORRELATIONS WITH avg_elo ===")
    print(corrs.tail(15).round(4).to_string())
    dcorrs = feat_tr.corrwith(meta_tr["diff_elo"]).dropna().sort_values()
    print("\n=== TOP 10 CORRELATIONS WITH diff_elo (W - B) ===")
    print(pd.concat([dcorrs.head(5), dcorrs.tail(5)]).round(4).to_string())
    print(f"\nDONE in {time.perf_counter() - t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()

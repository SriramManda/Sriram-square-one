"""
Multi-task Elo-conditioned 8x8 ResNet-SE (policy + WDL value + direct Elo head).
Trained strictly on train.csv with leak-free 5-fold CV matching meta_train['fold'].

For every position s_t (canonicalized to side-to-move):
  1. P(from | s_t, e_k)          factorized origin logits across 10 Elo bins
  2. P(to   | s_t, from, e_k)    from-conditioned destination logits (exact chain rule)
  3. V(s_t) = [P(L), P(D), P(W)] WDL outcome head -> neural win-prob drop per ply
  4. E_hat(s_t, from, to)        direct per-move Elo regression + uncertainty

At inference, scores EVERY ply (stride=1) of each validation fold and test.csv,
saving both rich game-level Bayesian likelihood/value features and per-ply
sequences for downstream BiGRU/Transformer models.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from collections import Counter
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error

CACHE_DIR = Path(__file__).resolve().parents[1] / "cache"
PRED_DIR = Path(__file__).resolve().parents[1] / "preds"
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
PRED_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

N_ELO_BINS = 10
ELO_CENTERS = np.linspace(850.0, 1750.0, N_ELO_BINS, dtype=np.float32)
SIGMA_ELO = 110.0
MAX_SEQ_LEN = 160
N_SEQ_MAIA = 8

EMPTY = 0
WP, WN, WB, WR, WQ, WK = 1, 2, 3, 4, 5, 6
BP, BN, BB, BR, BQ, BK = 7, 8, 9, 10, 11, 12

_PHASE_INC = np.array([0, 0, 1, 1, 2, 4, 0, 0, 1, 1, 2, 4, 0], dtype=np.int16)
_START_BOARD = np.zeros(64, dtype=np.uint8)
_START_BOARD[0:8] = [WR, WN, WB, WQ, WK, WB, WN, WR]
_START_BOARD[8:16] = WP
_START_BOARD[48:56] = BP
_START_BOARD[56:64] = [BR, BN, BB, BQ, BK, BB, BN, BR]

_SWAP_PC = np.array([0, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6], dtype=np.uint8)
_FLIP_SQ = np.array([s ^ 56 for s in range(64)], dtype=np.uint8)
_PROMO_MAP = {"n": 2, "b": 3, "r": 4, "q": 5}
_RES_CODE = {"W": 1, "B": -1, "D": 0}


def _replay_chunk(args):
    """Replay UCI strings on uint8[64] board and emit canonical states + metadata."""
    ucis, res_list, gids, stride, start_ply, max_per_game, max_ply_cap = args
    boards_out = []
    # meta: [cr, ep, prev_from, prev_to, ply, phase, side, res_stm]
    # res_stm: 0=loss, 1=draw, 2=win, -1=unknown
    meta_out = []
    mv_out = []     # [frm_c, to_c]
    gidx_out = []

    for loc_i, uci_str in enumerate(ucis):
        gidx = int(gids[loc_i])
        r_white = _RES_CODE.get(res_list[loc_i], -9)
        toks = uci_str.split()
        n = min(len(toks), max_ply_cap) if max_ply_cap > 0 else len(toks)
        b = _START_BOARD.copy()
        cr = 15
        ep = -1
        pf, pt = -1, -1
        phase = 24

        if max_per_game > 0 and n > start_ply:
            avail = list(range(start_ply, n, stride))
            if len(avail) > max_per_game:
                # Emphasize opening/middlegame slightly while keeping full coverage
                idxs = np.linspace(0, len(avail) - 1, max_per_game).round().astype(int)
                pick = {avail[k] for k in idxs}
            else:
                pick = set(avail)
        else:
            pick = set(range(start_ply, n, stride))

        for ply in range(n):
            u = toks[ply]
            side = ply & 1
            frm = (ord(u[0]) - 97) + (ord(u[1]) - 49) * 8
            to = (ord(u[2]) - 97) + (ord(u[3]) - 49) * 8
            promo = _PROMO_MAP[u[4]] if len(u) == 5 else 0
            pc = int(b[frm])
            cap = int(b[to])

            if ply in pick:
                if r_white == -9:
                    r_stm = -1
                elif r_white == 0:
                    r_stm = 1
                else:
                    r_stm = 2 if ((r_white == 1 and side == 0) or (r_white == -1 and side == 1)) else 0

                if side == 0:
                    boards_out.append(b.copy())
                    cr_c, ep_c, pf_c, pt_c, fc, tc = cr, ep, pf, pt, frm, to
                else:
                    boards_out.append(_SWAP_PC[b[_FLIP_SQ]])
                    cr_c = ((cr >> 2) & 3) | ((cr & 3) << 2)
                    ep_c = (ep ^ 56) if ep >= 0 else -1
                    pf_c = (pf ^ 56) if pf >= 0 else -1
                    pt_c = (pt ^ 56) if pt >= 0 else -1
                    fc, tc = frm ^ 56, to ^ 56

                meta_out.append((cr_c, ep_c, pf_c, pt_c, min(ply, 200), min(phase, 24), side, r_stm))
                mv_out.append((fc, tc))
                gidx_out.append(gidx)

            # Update board incrementally
            b[frm] = EMPTY
            if cap:
                phase -= int(_PHASE_INC[cap])
            if pc == WP and to == ep:
                b[to - 8] = EMPTY
            elif pc == BP and to == ep:
                b[to + 8] = EMPTY
            if promo:
                placed = promo if side == 0 else (promo + 6)
                b[to] = placed
                phase += int(_PHASE_INC[placed])
            else:
                b[to] = pc

            if pc == WK:
                cr &= 12
                if frm == 4 and to == 6:
                    b[7] = EMPTY; b[5] = WR
                elif frm == 4 and to == 2:
                    b[0] = EMPTY; b[3] = WR
            elif pc == BK:
                cr &= 3
                if frm == 60 and to == 62:
                    b[63] = EMPTY; b[61] = BR
                elif frm == 60 and to == 58:
                    b[56] = EMPTY; b[59] = BR
            if frm == 0 or to == 0: cr &= 13
            if frm == 7 or to == 7: cr &= 14
            if frm == 56 or to == 56: cr &= 7
            if frm == 63 or to == 63: cr &= 11

            ep = ((frm + to) >> 1) if ((pc == WP or pc == BP) and abs(to - frm) == 16) else -1
            pf, pt = frm, to

    if not boards_out:
        return (
            np.empty((0, 64), dtype=np.uint8),
            np.empty((0, 8), dtype=np.int16),
            np.empty((0, 2), dtype=np.uint8),
            np.empty((0,), dtype=np.int32),
        )
    return (
        np.asarray(boards_out, dtype=np.uint8),
        np.asarray(meta_out, dtype=np.int16),
        np.asarray(mv_out, dtype=np.uint8),
        np.asarray(gidx_out, dtype=np.int32),
    )


def extract_parallel(
    ucis: List[str],
    res_list: List[str],
    gids: np.ndarray,
    stride: int,
    start_ply: int,
    max_per_game: int,
    max_ply_cap: int = 160,
    n_workers: int = 8,
    chunk: int = 2000,
):
    tasks = [
        (ucis[i:i + chunk], res_list[i:i + chunk], gids[i:i + chunk], stride, start_ply, max_per_game, max_ply_cap)
        for i in range(0, len(ucis), chunk)
    ]
    bs, ms, mvs, gs = [], [], [], []
    with mp.Pool(n_workers) as pool:
        for ba, ma, mva, ga in pool.imap(_replay_chunk, tasks):
            if len(ba):
                bs.append(ba); ms.append(ma); mvs.append(mva); gs.append(ga)
    return (
        np.concatenate(bs, axis=0),
        np.concatenate(ms, axis=0),
        np.concatenate(mvs, axis=0),
        np.concatenate(gs, axis=0),
    )


def encode_planes(boards_u8: torch.Tensor, meta_i16: torch.Tensor, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Fast vectorized (B, 64) + (B, 8) -> (B, 22, 8, 8) encoding on device."""
    B = boards_u8.size(0)
    b = boards_u8.to(device).view(B, 1, 8, 8)
    m = meta_i16.to(device)
    x = torch.empty((B, 22, 8, 8), dtype=dtype, device=device)

    pcs = torch.arange(1, 13, device=device, dtype=torch.uint8).view(1, 12, 1, 1)
    x[:, :12] = (b == pcs)

    cr = m[:, 0].view(B, 1, 1)
    x[:, 12] = (cr & 1)
    x[:, 13] = ((cr >> 1) & 1)
    x[:, 14] = ((cr >> 2) & 1)
    x[:, 15] = ((cr >> 3) & 1)
    x[:, 16:19] = 0

    for ch, col in ((16, 1), (17, 2), (18, 3)):
        sq = m[:, col].long()
        valid = sq >= 0
        if valid.any():
            idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
            s = sq[idx]
            x[idx, ch, s >> 3, s & 7] = 1

    x[:, 19] = torch.clamp(m[:, 4].float() / 100.0, 0.0, 1.8).view(B, 1, 1)
    x[:, 20] = torch.clamp(m[:, 5].float() / 24.0, 0.0, 1.0).view(B, 1, 1)
    x[:, 21] = m[:, 6].view(B, 1, 1)
    return x


class SEBlock(nn.Module):
    def __init__(self, ch: int, r: int = 8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(ch, max(8, ch // r)),
            nn.SiLU(),
            nn.Linear(max(8, ch // r), ch),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x.mean(dim=(2, 3))).unsqueeze(-1).unsqueeze(-1)
        return x * w


class ResSEBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)
        self.se = SEBlock(ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.se(self.bn2(self.conv2(h)))
        return F.silu(x + h)


class MaiaV2Net(nn.Module):
    def __init__(self, ch: int = 96, n_blocks: int = 6, n_bins: int = N_ELO_BINS):
        super().__init__()
        self.n_bins = n_bins
        self.stem = nn.Sequential(
            nn.Conv2d(22, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(*[ResSEBlock(ch) for _ in range(n_blocks)])

        # Origin policy head P(from | s, e_k)
        self.head_from = nn.Sequential(
            nn.Conv2d(ch, ch // 2, 1, bias=False),
            nn.BatchNorm2d(ch // 2),
            nn.SiLU(),
            nn.Conv2d(ch // 2, n_bins, 1),
        )

        # Destination head P(to | s, from, e_k): combines board spatial features
        # with the embedding of the chosen origin square.
        self.to_base = nn.Sequential(
            nn.Conv2d(ch, ch // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch // 2),
            nn.SiLU(),
        )
        self.from_ctx = nn.Sequential(
            nn.Linear(ch, ch // 2),
            nn.SiLU(),
            nn.Linear(ch // 2, ch // 2),
        )
        self.to_out = nn.Conv2d(ch // 2, n_bins, 1)

        # WDL outcome value head V(s) from side-to-move perspective
        self.val_head = nn.Sequential(
            nn.Linear(ch * 2, 128),
            nn.SiLU(),
            nn.Linear(128, 3),
        )

        # Direct per-move Elo regression head (mu, log_sigma)
        self.elo_head = nn.Sequential(
            nn.Linear(ch * 3, 192),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(192, 64),
            nn.SiLU(),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor, frm_idx: torch.Tensor, to_idx: torch.Tensor):
        h = self.blocks(self.stem(x))         # (B, C, 8, 8)
        B, C = h.size(0), h.size(1)
        hf = h.flatten(2)                     # (B, C, 64)
        ar = torch.arange(B, device=x.device)

        lf = self.head_from(h).flatten(2)     # (B, n_bins, 64)

        f_vec = hf[ar, :, frm_idx]            # (B, C)
        t_vec = hf[ar, :, to_idx]             # (B, C)
        to_feat = F.silu(self.to_base(h) + self.from_ctx(f_vec).unsqueeze(-1).unsqueeze(-1))
        lt = self.to_out(to_feat).flatten(2)  # (B, n_bins, 64)

        g_avg = hf.mean(dim=-1)
        g_max = hf.max(dim=-1).values
        v_logits = self.val_head(torch.cat([g_avg, g_max], dim=-1))

        e_out = self.elo_head(torch.cat([g_avg, f_vec, t_vec], dim=-1))
        return lf, lt, v_logits, e_out[:, 0], e_out[:, 1]


def compute_pure_opening_llr(meta_tr: pd.DataFrame) -> np.ndarray:
    """Unsupervised-of-target opening 4-ply LLR to identify synthetic-generator games."""
    ucis = meta_tr["moves_uci"].str.split().tolist()
    # Non-checkmate, non-draw-ending games in train are pure human games.
    res_s = meta_tr["res_norm"].tolist()
    ends_hash = meta_tr["san_clean"].str.rstrip().str.endswith("#").values
    human_anchor = np.array([(not eh and r in ("W", "B")) for eh, r in zip(ends_hash, res_s)], dtype=bool)
    c1, c2, c3, c4 = Counter(), Counter(), Counter(), Counter()
    for i in np.where(human_anchor)[0]:
        t = ucis[i]
        if len(t) >= 4:
            c1[t[0]] += 1
            c2[(t[0], t[1])] += 1
            c3[(t[0], t[1], t[2])] += 1
            c4[(t[0], t[1], t[2], t[3])] += 1
    N = max(1, int(human_anchor.sum()))
    llr = np.zeros(len(ucis), dtype=np.float32)
    lp_unif = -np.log(20.0) * 2 - np.log(28.0) * 2
    for i, t in enumerate(ucis):
        if len(t) < 4:
            continue
        p1 = (c1.get(t[0], 0) + 0.5) / (N + 10.0)
        p2 = (c2.get((t[0], t[1]), 0) + 0.5) / (c1.get(t[0], 0) + 10.0)
        p3 = (c3.get((t[0], t[1], t[2]), 0) + 0.5) / (c2.get((t[0], t[1]), 0) + 14.0)
        p4 = (c4.get((t[0], t[1], t[2], t[3]), 0) + 0.5) / (c3.get((t[0], t[1], t[2]), 0) + 14.0)
        llr[i] = lp_unif - (np.log(p1) + np.log(p2) + np.log(p3) + np.log(p4))
    return llr


def _interp_median(p: np.ndarray) -> np.ndarray:
    n = p.shape[0]
    cdf = np.cumsum(p, axis=1)
    med = np.empty(n, dtype=np.float64)
    for i in range(n):
        idx = int(np.searchsorted(cdf[i], 0.5))
        if idx <= 0:
            med[i] = ELO_CENTERS[0]
        elif idx >= N_ELO_BINS:
            med[i] = ELO_CENTERS[-1]
        else:
            c0, c1 = cdf[i, idx - 1], cdf[i, idx]
            med[i] = ELO_CENTERS[idx - 1] + ((0.5 - c0) / max(1e-8, c1 - c0)) * 100.0
    return med


def _post_stats(ll_sum: np.ndarray):
    shifted = ll_sum - ll_sum.max(axis=1, keepdims=True)
    p = np.exp(shifted)
    p /= np.maximum(1e-12, p.sum(axis=1, keepdims=True))
    exp_e = p @ ELO_CENTERS
    med_e = _interp_median(p)
    var = (p * (ELO_CENTERS[None, :] - exp_e[:, None]) ** 2).sum(axis=1)
    return exp_e, med_e, np.sqrt(np.maximum(0.0, var))


def score_games_full(
    model: MaiaV2Net,
    boards: np.ndarray,
    meta: np.ndarray,
    mv: np.ndarray,
    gidx: np.ndarray,
    n_games: int,
    device: torch.device,
    bs: int = 1024,
    fill_seq: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Scores all extracted positions (stride=1 strongly recommended so consecutive
    states yield exact neural win-probability drops delta_V).
    Returns:
      feats: (n_games, 134) float32
      seq:   (n_games, MAX_SEQ_LEN, N_SEQ_MAIA) float16
    """
    model.eval()
    n_pos = len(boards)

    # First collect compact per-position outputs for fast vectorized aggregation
    ll_pos = np.empty((n_pos, N_ELO_BINS), dtype=np.float32)
    v_stm = np.empty(n_pos, dtype=np.float32)
    e_hat = np.empty(n_pos, dtype=np.float32)
    e_sig = np.empty(n_pos, dtype=np.float32)
    ent_arr = np.empty(n_pos, dtype=np.float32)
    t1_hi = np.empty(n_pos, dtype=np.float32)
    t1_lo = np.empty(n_pos, dtype=np.float32)

    use_amp = device.type in ("mps", "cuda")
    ev_dtype = torch.float16 if use_amp else torch.float32
    with torch.no_grad():
        for i in range(0, n_pos, bs):
            j = min(n_pos, i + bs)
            bx = torch.from_numpy(boards[i:j])
            mx = torch.from_numpy(meta[i:j])
            frm_t = torch.from_numpy(mv[i:j, 0].astype(np.int64)).to(device)
            to_t = torch.from_numpy(mv[i:j, 1].astype(np.int64)).to(device)
            x = encode_planes(bx, mx, device, dtype=ev_dtype)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                lf, lt, v_log, mu, ls = model(x, frm_t, to_t)
            lpf = F.log_softmax(lf.float(), dim=-1)
            lpt = F.log_softmax(lt.float(), dim=-1)
            ar = torch.arange(j - i, device=device)

            ll = lpf[ar, :, frm_t] + lpt[ar, :, to_t]
            ll_pos[i:j] = ll.cpu().numpy()

            vp = F.softmax(v_log.float(), dim=-1)
            v_stm[i:j] = (vp[:, 2] + 0.5 * vp[:, 1]).cpu().numpy()
            e_hat[i:j] = (mu.float() * 300.0 + 1300.0).cpu().numpy()
            e_sig[i:j] = torch.exp(torch.clamp(ls.float(), -3.0, 2.0)).cpu().numpy() * 300.0

            pf_m = lpf[:, 4, :]
            pt_m = lpt[:, 4, :]
            ent = -(pf_m.exp() * pf_m).sum(dim=-1) - (pt_m.exp() * pt_m).sum(dim=-1)
            ent_arr[i:j] = ent.cpu().numpy()

            t1_hi[i:j] = ((lpf[:, 9, :].argmax(dim=-1) == frm_t) & (lpt[:, 9, :].argmax(dim=-1) == to_t)).float().cpu().numpy()
            t1_lo[i:j] = ((lpf[:, 0, :].argmax(dim=-1) == frm_t) & (lpt[:, 0, :].argmax(dim=-1) == to_t)).float().cpu().numpy()

    # Exact consecutive-ply neural win-probability loss:
    # For consecutive plies of the same game (g[k+1]==g[k] and ply[k+1]==ply[k]+1):
    #   dv[k] = max(0, v_stm[k] - (1 - v_stm[k+1]))
    ply_arr = meta[:, 4]
    side_arr = meta[:, 6]
    same_next = np.zeros(n_pos, dtype=bool)
    same_next[:-1] = (gidx[1:] == gidx[:-1]) & (ply_arr[1:] == ply_arr[:-1] + 1)
    dv_raw = np.zeros(n_pos, dtype=np.float32)
    dv_raw[:-1] = np.where(same_next[:-1], v_stm[:-1] - (1.0 - v_stm[1:]), 0.0)
    dv_pos = np.clip(dv_raw, 0.0, 1.0)
    # Balanced-position mask (excludes garbage time where game is already decided)
    bal_mask = (v_stm > 0.12) & (v_stm < 0.88) & (ply_arr >= 4)
    p4_mask = ply_arr >= 4

    # Fill per-ply sequence tensor
    seq = np.zeros((n_games, MAX_SEQ_LEN, N_SEQ_MAIA), dtype=np.float16)
    if fill_seq:
        s_mask = ply_arr < MAX_SEQ_LEN
        sg = gidx[s_mask]
        sp = ply_arr[s_mask]
        ll_s = ll_pos[s_mask]
        ll_shift = ll_s - ll_s.max(axis=1, keepdims=True)
        pr = np.exp(ll_shift)
        pr /= np.maximum(1e-12, pr.sum(axis=1, keepdims=True))
        e_pt = ((pr @ ELO_CENTERS) - 1300.0) / 300.0
        slope = ll_s[:, 7:10].mean(axis=1) - ll_s[:, 0:3].mean(axis=1)
        seq[sg, sp, 0] = e_pt.astype(np.float16)
        seq[sg, sp, 1] = np.clip(slope, -4.0, 4.0).astype(np.float16)
        seq[sg, sp, 2] = np.clip((ll_s.mean(axis=1) + 4.0) / 3.0, -4.0, 4.0).astype(np.float16)
        seq[sg, sp, 3] = (v_stm[s_mask] * 2.0 - 1.0).astype(np.float16)
        seq[sg, sp, 4] = dv_pos[s_mask].astype(np.float16)
        seq[sg, sp, 5] = (ent_arr[s_mask] / 4.0).astype(np.float16)
        seq[sg, sp, 6] = np.clip((e_hat[s_mask] - 1300.0) / 300.0, -3.0, 3.0).astype(np.float16)
        seq[sg, sp, 7] = (t1_hi[s_mask] - t1_lo[s_mask]).astype(np.float16)

    # Aggregate rich game-level likelihood buckets
    buckets = {
        "all": np.ones(n_pos, dtype=bool),
        "p4": p4_mask,
        "w4": p4_mask & (side_arr == 0),
        "b4": p4_mask & (side_arr == 1),
        "op": (ply_arr >= 4) & (ply_arr < 20),
        "mg": (ply_arr >= 20) & (ply_arr < 60),
        "eg": ply_arr >= 60,
        "bal": bal_mask,
    }
    ll_dict = {}
    cnt_dict = {}
    for k, msk in buckets.items():
        s = np.zeros((n_games, N_ELO_BINS), dtype=np.float64)
        c = np.zeros(n_games, dtype=np.float64)
        if msk.any():
            np.add.at(s, gidx[msk], ll_pos[msk].astype(np.float64))
            np.add.at(c, gidx[msk], 1.0)
        ll_dict[k] = s
        cnt_dict[k] = c

    # Centered per-move LL curves (8 * 10 = 80 cols)
    blocks = []
    post_scalars = []
    for k in ("all", "p4", "w4", "b4", "op", "mg", "eg", "bal"):
        c = np.maximum(1.0, cnt_dict[k])[:, None]
        nll = ll_dict[k] / c
        blocks.append(nll - nll.mean(axis=1, keepdims=True))
        e_m, med_m, sd_m = _post_stats(ll_dict[k])
        post_scalars.extend([e_m, med_m, sd_m])

    # Scalar aggregates for neural ACPL (dv_pos), direct Elo head (e_hat), entropy, top-1
    def _agg_mean(vals, mask):
        s = np.zeros(n_games, dtype=np.float64)
        c = np.zeros(n_games, dtype=np.float64)
        if mask.any():
            np.add.at(s, gidx[mask], vals[mask])
            np.add.at(c, gidx[mask], 1.0)
        return s / np.maximum(1.0, c)

    def _agg_rate(vals, thr, mask):
        return _agg_mean((vals >= thr).astype(np.float64), mask)

    m_sn = same_next & p4_mask
    m_sn_w = m_sn & (side_arr == 0)
    m_sn_b = m_sn & (side_arr == 1)
    m_sn_bal = same_next & bal_mask
    m_sn_mg = m_sn & (ply_arr >= 20) & (ply_arr < 60)
    m_sn_eg = m_sn & (ply_arr >= 60)
    m_w4 = buckets["w4"]
    m_b4 = buckets["b4"]
    m_bal = buckets["bal"]
    m_op = buckets["op"]
    m_mg = buckets["mg"]
    m_eg = buckets["eg"]

    # Inverse-variance weighted E_hat across plies >= 4
    inv_v = 1.0 / np.maximum(100.0, e_sig * e_sig)
    eh_w_num = np.zeros(n_games, dtype=np.float64)
    eh_w_den = np.zeros(n_games, dtype=np.float64)
    np.add.at(eh_w_num, gidx[p4_mask], e_hat[p4_mask] * inv_v[p4_mask])
    np.add.at(eh_w_den, gidx[p4_mask], inv_v[p4_mask])
    eh_ivw = eh_w_num / np.maximum(1e-9, eh_w_den)

    eh_w4 = _agg_mean(e_hat, m_w4)
    eh_b4 = _agg_mean(e_hat, m_b4)
    eh_op = _agg_mean(e_hat, m_op)
    eh_mg = _agg_mean(e_hat, m_mg)
    eh_eg = _agg_mean(e_hat, m_eg)
    eh_bal = _agg_mean(e_hat, m_bal)

    ll_all_raw = ll_dict["all"] / np.maximum(1.0, cnt_dict["all"])[:, None]
    ll_p4_raw = ll_dict["p4"] / np.maximum(1.0, cnt_dict["p4"])[:, None]
    ll_bal_raw = ll_dict["bal"] / np.maximum(1.0, cnt_dict["bal"])[:, None]
    ll_w4_raw = ll_dict["w4"] / np.maximum(1.0, cnt_dict["w4"])[:, None]
    ll_b4_raw = ll_dict["b4"] / np.maximum(1.0, cnt_dict["b4"])[:, None]

    # Exact raw mean log-prob (useful for domain LL ratio: P_synth vs P_human!)
    scalars = post_scalars + [
        # neural winprob loss (ACPL-like) [24..38]
        _agg_mean(dv_pos, m_sn),
        _agg_mean(dv_pos, m_sn_w),
        _agg_mean(dv_pos, m_sn_b),
        _agg_mean(dv_pos, m_sn_bal),
        _agg_mean(dv_pos, m_sn_mg),
        _agg_mean(dv_pos, m_sn_eg),
        _agg_rate(dv_pos, 0.05, m_sn),
        _agg_rate(dv_pos, 0.10, m_sn),
        _agg_rate(dv_pos, 0.20, m_sn),
        _agg_rate(dv_pos, 0.10, m_sn_bal),
        _agg_rate(dv_pos, 0.20, m_sn_bal),
        _agg_mean(np.log1p(dv_pos * 100.0), m_sn),
        _agg_mean(np.log1p(dv_pos * 100.0), m_sn_bal),
        _agg_mean(dv_pos, m_sn_w) - _agg_mean(dv_pos, m_sn_b),
        _agg_mean(np.abs(v_stm - 0.5), p4_mask),
        # direct Elo head [39..47]
        _agg_mean(e_hat, p4_mask),
        eh_ivw,
        eh_w4,
        eh_b4,
        eh_w4 - eh_b4,
        eh_op,
        eh_mg,
        eh_eg,
        eh_bal,
        # entropy, top1, raw LL & slopes [48..59]
        _agg_mean(ent_arr, p4_mask),
        _agg_mean(ent_arr, m_bal),
        _agg_mean(t1_hi, p4_mask),
        _agg_mean(t1_lo, p4_mask),
        _agg_mean(t1_hi - t1_lo, p4_mask),
        _agg_mean(t1_hi - t1_lo, m_bal),
        ll_all_raw.mean(axis=1),
        ll_p4_raw.mean(axis=1),
        ll_bal_raw.mean(axis=1),
        ll_p4_raw[:, 9] - ll_p4_raw[:, 0],
        ll_w4_raw[:, 9] - ll_w4_raw[:, 0],
        ll_b4_raw[:, 9] - ll_b4_raw[:, 0],
        # mean-diff / posterior gaps / raw counts [60..63]
        ll_p4_raw.max(axis=1),
        post_scalars[6] - post_scalars[9],   # w4 exp - b4 exp
        cnt_dict["bal"] / np.maximum(1.0, cnt_dict["p4"]),
        _agg_mean(e_sig, p4_mask),
    ]
    # 80 + 64? Count: 8*3 = 24 post_scalars + 15 + 9 + 12 + 4 = 64 -> total 144 cols!
    feats = np.concatenate(blocks + [np.column_stack(scalars)], axis=1).astype(np.float32)
    return feats, seq


def build_col_names(prefix: str) -> List[str]:
    names = []
    for k in ("all", "p4", "w4", "b4", "op", "mg", "eg", "bal"):
        for b in range(N_ELO_BINS):
            names.append(f"{prefix}_ll_{k}_{b}")
    for k in ("all", "p4", "w4", "b4", "op", "mg", "eg", "bal"):
        for s in ("exp", "med", "std"):
            names.append(f"{prefix}_post_{k}_{s}")
    names.extend([
        f"{prefix}_dv_all", f"{prefix}_dv_w", f"{prefix}_dv_b", f"{prefix}_dv_bal",
        f"{prefix}_dv_mg", f"{prefix}_dv_eg", f"{prefix}_dv_r05", f"{prefix}_dv_r10",
        f"{prefix}_dv_r20", f"{prefix}_dv_bal_r10", f"{prefix}_dv_bal_r20",
        f"{prefix}_logdv_all", f"{prefix}_logdv_bal", f"{prefix}_dv_diff_wb",
        f"{prefix}_v_sharp",
        f"{prefix}_eh_all", f"{prefix}_eh_ivw", f"{prefix}_eh_w", f"{prefix}_eh_b",
        f"{prefix}_eh_diff_wb", f"{prefix}_eh_op", f"{prefix}_eh_mg", f"{prefix}_eh_eg",
        f"{prefix}_eh_bal",
        f"{prefix}_ent_p4", f"{prefix}_ent_bal", f"{prefix}_t1_hi", f"{prefix}_t1_lo",
        f"{prefix}_t1_gap", f"{prefix}_t1_gap_bal",
        f"{prefix}_rawll_all", f"{prefix}_rawll_p4", f"{prefix}_rawll_bal",
        f"{prefix}_slope_p4", f"{prefix}_slope_w4", f"{prefix}_slope_b4",
        f"{prefix}_maxll_p4", f"{prefix}_wb_post_diff", f"{prefix}_bal_frac", f"{prefix}_esig",
    ])
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--ch", type=int, default=96)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2.2e-3)
    ap.add_argument("--max_tr_pos", type=int, default=22)
    ap.add_argument("--mode", choices=["base", "finetune_synth"], default="base")
    ap.add_argument("--tag", default="maia2")
    ap.add_argument("--base_tag", default="maia2")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--amp", action="store_true", help="Enable fp16 autocast (off by default for MPS stability)")
    args = ap.parse_args()

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"=== MaiaV2 [{args.tag}] mode={args.mode} device={device} ch={args.ch} blocks={args.blocks} epochs={args.epochs} ===", flush=True)

    meta_tr = pd.read_pickle(CACHE_DIR / "meta_train.pkl")
    meta_te = pd.read_pickle(CACHE_DIR / "meta_test.pkl")
    tab_tr = pd.read_pickle(CACHE_DIR / "tab_train.pkl")
    y_w = meta_tr["white_elo"].values.astype(np.float32)
    y_b = meta_tr["black_elo"].values.astype(np.float32)
    y_avg = meta_tr["avg_elo"].values.astype(np.float32)
    folds = meta_tr["fold"].values.astype(np.int32)
    n_tr, n_te = len(meta_tr), len(meta_te)

    # Identify pure-chess synthetic cohort inside train (used for diagnostics & synth fine-tune)
    llr_tr = compute_pure_opening_llr(meta_tr)
    is_nr = (tab_tr["is_resign"].values == 0)
    synth_mask_tr = is_nr & (llr_tr > 2.0)
    print(f"Pure-chess synthetic train anchor: {synth_mask_tr.sum():,} games ({synth_mask_tr.mean()*100:.2f}%)", flush=True)

    # Build/load compact balanced White+Black training positions (stride=1 then even subsample)
    tr_npz = CACHE_DIR / f"maia2_tr_bal_{args.max_tr_pos}.npz"
    if tr_npz.is_file():
        print(f"Loading cached training positions from {tr_npz.name}...", flush=True)
        z = np.load(tr_npz)
        tr_b, tr_m, tr_mv, tr_g = z["b"], z["m"], z["mv"], z["g"]
    else:
        t0 = time.perf_counter()
        print(f"Extracting balanced W+B training positions (stride=1, max {args.max_tr_pos}/game)...", flush=True)
        tr_b, tr_m, tr_mv, tr_g = extract_parallel(
            meta_tr["moves_uci"].tolist(), meta_tr["res_norm"].tolist(),
            np.arange(n_tr, dtype=np.int32),
            stride=1, start_ply=2, max_per_game=args.max_tr_pos, max_ply_cap=160, n_workers=args.workers,
        )
        np.savez(tr_npz, b=tr_b, m=tr_m, mv=tr_mv, g=tr_g)
        print(f"Saved {len(tr_b):,} train positions (Black frac={(tr_m[:,6]==1).mean():.3f}) in {time.perf_counter() - t0:.1f}s", flush=True)

    # Pre-extract test full stride=1 positions (small: ~550k positions)
    te_npz = CACHE_DIR / "maia2_te_full.npz"
    if te_npz.is_file():
        ze = np.load(te_npz)
        te_b, te_m, te_mv, te_g = ze["b"], ze["m"], ze["mv"], ze["g"]
    else:
        t0 = time.perf_counter()
        print("Extracting full stride=1 test positions...", flush=True)
        te_b, te_m, te_mv, te_g = extract_parallel(
            meta_te["moves_uci"].tolist(), meta_te["res_norm"].tolist(),
            np.arange(n_te, dtype=np.int32),
            stride=1, start_ply=0, max_per_game=0, max_ply_cap=160, n_workers=args.workers,
        )
        np.savez(te_npz, b=te_b, m=te_m, mv=te_mv, g=te_g)
        print(f"Saved {len(te_b):,} test positions in {time.perf_counter() - t0:.1f}s", flush=True)

    pos_side = tr_m[:, 6]
    pos_elo = np.where(pos_side == 0, y_w[tr_g], y_b[tr_g]).astype(np.float32)
    pos_fold = folds[tr_g]
    pos_syn = synth_mask_tr[tr_g] & (tr_m[:, 4] >= 4)
    centers_t = torch.tensor(ELO_CENTERS, device=device)

    folds_list = [int(x) for x in args.folds.split(",")]
    col_names = build_col_names(args.tag)
    n_out = len(col_names)

    # Support resumable per-fold files
    for f in folds_list:
        t_f = time.perf_counter()
        torch.manual_seed(42 + f)
        np.random.seed(42 + f)

        if args.mode == "base":
            tr_idx = np.where(pos_fold != f)[0]
        else:
            # Fine-tune strictly on in-fold synthetic games (plus 40% sample of human ply>=4? Pure synth!)
            tr_idx = np.where((pos_fold != f) & pos_syn)[0]
        print(f"\n[fold {f}] train_pos={len(tr_idx):,}", flush=True)

        model = MaiaV2Net(ch=args.ch, n_blocks=args.blocks).to(device)
        ckpt_path = MODEL_DIR / f"{args.tag}_f{f}.pt"
        if args.mode == "finetune_synth":
            base_ckpt = MODEL_DIR / f"{args.base_tag}_f{f}.pt"
            model.load_state_dict(torch.load(base_ckpt, map_location=device, weights_only=True))
            print(f"  loaded base checkpoint {base_ckpt.name}", flush=True)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, eps=1e-5)
        steps_per_ep = (len(tr_idx) + args.bs - 1) // args.bs
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=args.lr, total_steps=steps_per_ep * args.epochs, pct_start=0.12
        )

        # Extract full stride=1 validation positions ONLY for this fold (~2.1M pos -> ~15s!)
        vg = np.where(folds == f)[0]
        va_b, va_m, va_mv, va_g = extract_parallel(
            meta_tr["moves_uci"].iloc[vg].tolist(),
            meta_tr["res_norm"].iloc[vg].tolist(),
            vg.astype(np.int32),
            stride=1, start_ply=0, max_per_game=0, max_ply_cap=160, n_workers=args.workers,
        )
        print(f"  val full stride=1 positions: {len(va_b):,}", flush=True)

        use_amp = args.amp and (device.type in ("mps", "cuda"))
        tr_dtype = torch.float16 if use_amp else torch.float32
        rng = np.random.default_rng(100 + f)
        best_score = 1e9
        best_state = None
        for ep in range(1, args.epochs + 1):
            t_ep = time.perf_counter()
            model.train()
            perm = rng.permutation(tr_idx)
            # Materialize contiguous permuted arrays once per epoch for fast slicing
            ep_b = torch.from_numpy(tr_b[perm])
            ep_m = torch.from_numpy(tr_m[perm])
            ep_f = torch.from_numpy(tr_mv[perm, 0].astype(np.int64))
            ep_t = torch.from_numpy(tr_mv[perm, 1].astype(np.int64))
            ep_e = torch.from_numpy(pos_elo[perm])
            ep_r = torch.from_numpy(tr_m[perm, 7].astype(np.int64))
            n_tot = len(perm)
            run_pol = run_val = run_elo = 0.0
            cnt = 0
            skipped = 0
            for i in range(0, n_tot, args.bs):
                j = min(n_tot, i + args.bs)
                x = encode_planes(ep_b[i:j], ep_m[i:j], device, dtype=tr_dtype)
                frm_t = ep_f[i:j].to(device)
                to_t = ep_t[i:j].to(device)
                elo_t = ep_e[i:j].to(device)
                res_t = ep_r[i:j].to(device)

                with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                    lf, lt, v_log, mu, ls = model(x, frm_t, to_t)

                lf, lt, v_log, mu, ls = lf.float(), lt.float(), v_log.float(), mu.float(), ls.float()

                # Soft Gaussian weighting across Elo bins
                d = (centers_t[None, :] - elo_t[:, None]) / SIGMA_ELO
                w = torch.softmax(-0.5 * d * d, dim=-1)
                lpf = F.log_softmax(lf, dim=-1)
                lpt = F.log_softmax(lt, dim=-1)
                ar = torch.arange(j - i, device=device)
                ce_pol = -(lpf[ar, :, frm_t] + lpt[ar, :, to_t])
                loss_pol = (w * ce_pol).sum(dim=-1).mean()

                # WDL value loss (skip unknown results)
                vm = res_t >= 0
                loss_val = F.cross_entropy(v_log[vm], res_t[vm]) if vm.any() else torch.tensor(0.0, device=device)

                # Direct Elo regression (Gaussian NLL + L1; clamp log_sigma tightly for fp16 safety)
                y_norm = (elo_t - 1300.0) / 300.0
                lsc = torch.clamp(ls, -2.0, 1.5)
                inv_var = torch.exp(-2.0 * lsc)
                loss_gnll = 0.5 * (inv_var * (y_norm - mu) ** 2 + 2.0 * lsc).mean()
                loss_l1 = F.l1_loss(mu, y_norm)
                loss_elo = 0.30 * loss_gnll + 0.70 * loss_l1

                loss = loss_pol + 0.35 * loss_val + 0.45 * loss_elo
                if not torch.isfinite(loss):
                    skipped += 1
                    sched.step()
                    if skipped > 50:
                        raise RuntimeError(f"Too many non-finite loss steps ({skipped})")
                    continue

                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                if not torch.isfinite(gn):
                    opt.zero_grad(set_to_none=True)
                    skipped += 1
                    sched.step()
                    if skipped > 50:
                        raise RuntimeError(f"Too many non-finite grad steps ({skipped})")
                    continue
                opt.step()
                sched.step()

                run_pol += float(loss_pol.item())
                run_val += float(loss_val.item())
                run_elo += float(loss_elo.item())
                cnt += 1
                if ep == 1 and cnt in (500, 1500, 3000):
                    dt_h = time.perf_counter() - t_ep
                    print(f"    [hb] f{f} ep1 step {cnt}/{steps_per_ep} ({dt_h:.1f}s, {j/dt_h:,.0f} pos/s, skip={skipped}) pol={run_pol/cnt:.3f} val={run_val/cnt:.3f} elo={run_elo/cnt:.3f}", flush=True)

            print(
                f"  f{f} ep{ep}/{args.epochs} ({time.perf_counter()-t_ep:.1f}s, skip={skipped}) | "
                f"pol={run_pol/max(1,cnt):.3f} val={run_val/max(1,cnt):.3f} elo={run_elo/max(1,cnt):.3f}",
                flush=True,
            )
            # Quick val check after each epoch on first 200k val positions (or full on last epoch)
            if ep < args.epochs:
                qv_n = min(len(va_b), 250000)
                vf_q, _ = score_games_full(model, va_b[:qv_n], va_m[:qv_n], va_mv[:qv_n], va_g[:qv_n], n_tr, device, bs=1536, fill_seq=False)
                vg_q = np.unique(va_g[:qv_n])
                m_sq = synth_mask_tr[vg_q]
                mq_hu = mean_absolute_error(y_avg[vg_q][~m_sq], vf_q[vg_q][~m_sq, 84])
                mq_sy = mean_absolute_error(y_avg[vg_q][m_sq], vf_q[vg_q][m_sq, 84]) if m_sq.any() else mq_hu
                mq_rw = 0.64 * mq_hu + 0.36 * mq_sy
                eh_hu = mean_absolute_error(y_avg[vg_q][~m_sq], np.clip(vf_q[vg_q][~m_sq, 120], 800, 1800))
                eh_sy = mean_absolute_error(y_avg[vg_q][m_sq], np.clip(vf_q[vg_q][m_sq, 120], 800, 1800)) if m_sq.any() else eh_hu
                print(f"    [quick val n={len(vg_q):,}] Bayes HU={mq_hu:.2f} SY={mq_sy:.2f} RW={mq_rw:.2f} | E_hat HU={eh_hu:.2f} SY={eh_sy:.2f}", flush=True)
                if mq_rw < best_score:
                    best_score = mq_rw
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        # Save model weights cleanly (state_dict only)
        if best_state is not None and args.epochs == 1:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        torch.save(model.state_dict(), ckpt_path)

        # Full stride=1 scoring for val fold & test
        t_sc = time.perf_counter()
        va_feats, va_seq = score_games_full(model, va_b, va_m, va_mv, va_g, n_tr, device, bs=1536, fill_seq=(args.mode == "base"))
        te_feats, te_seq = score_games_full(model, te_b, te_m, te_mv, te_g, n_te, device, bs=1536, fill_seq=(args.mode == "base"))

        # Check standalone MAE on ALL val, Human val, and Synth val!
        vf = va_feats[vg]
        # col indices: all_med=81, p4_exp=83, p4_med=84, bal_exp=101, bal_med=102, eh_ivw=120
        m_syn_v = synth_mask_tr[vg]
        m_hu_v = ~m_syn_v
        mae_p4 = mean_absolute_error(y_avg[vg], vf[:, 84])
        mae_hu = mean_absolute_error(y_avg[vg][m_hu_v], vf[m_hu_v, 84])
        mae_sy = mean_absolute_error(y_avg[vg][m_syn_v], vf[m_syn_v, 84]) if m_syn_v.any() else 0.0
        mae_eh_hu = mean_absolute_error(y_avg[vg][m_hu_v], np.clip(vf[m_hu_v, 120], 800, 1800))
        mae_eh_sy = mean_absolute_error(y_avg[vg][m_syn_v], np.clip(vf[m_syn_v, 120], 800, 1800)) if m_syn_v.any() else 0.0
        print(
            f"  [fold {f}] scored in {time.perf_counter()-t_sc:.1f}s | "
            f"Bayes p4_med ALL={mae_p4:.2f} HU={mae_hu:.2f} SY={mae_sy:.2f} | "
            f"E_hat ivw HU={mae_eh_hu:.2f} SY={mae_eh_sy:.2f} (total {time.perf_counter()-t_f:.1f}s)",
            flush=True,
        )

        np.save(PRED_DIR / f"{args.tag}_va_f{f}.npy", vf)
        np.save(PRED_DIR / f"{args.tag}_te_f{f}.npy", te_feats)
        if args.mode == "base":
            np.save(PRED_DIR / f"{args.tag}_seq_va_f{f}.npy", va_seq[vg])
            np.save(PRED_DIR / f"{args.tag}_seq_te_f{f}.npy", te_seq)

    # Assemble full 5-fold arrays whenever all 5 fold files exist
    if all((PRED_DIR / f"{args.tag}_va_f{f}.npy").is_file() for f in range(5)):
        oof = np.zeros((n_tr, n_out), dtype=np.float32)
        te_avg = np.zeros((n_te, n_out), dtype=np.float32)
        for f in range(5):
            vg = np.where(folds == f)[0]
            oof[vg] = np.load(PRED_DIR / f"{args.tag}_va_f{f}.npy")
            te_avg += np.load(PRED_DIR / f"{args.tag}_te_f{f}.npy") * 0.2
        pd.DataFrame(oof, columns=col_names).to_pickle(PRED_DIR / f"{args.tag}_oof.pkl")
        pd.DataFrame(te_avg, columns=col_names).to_pickle(PRED_DIR / f"{args.tag}_test.pkl")

        if args.mode == "base":
            seq_oof = np.zeros((n_tr, MAX_SEQ_LEN, N_SEQ_MAIA), dtype=np.float16)
            seq_te = np.zeros((n_te, MAX_SEQ_LEN, N_SEQ_MAIA), dtype=np.float32)
            for f in range(5):
                vg = np.where(folds == f)[0]
                seq_oof[vg] = np.load(PRED_DIR / f"{args.tag}_seq_va_f{f}.npy")
                seq_te += np.load(PRED_DIR / f"{args.tag}_seq_te_f{f}.npy").astype(np.float32) * 0.2
            np.save(CACHE_DIR / f"{args.tag}_seq_oof.npy", seq_oof)
            np.save(CACHE_DIR / f"{args.tag}_seq_test.npy", seq_te.astype(np.float16))

        m_hu = ~synth_mask_tr
        print(
            f"\n[{args.tag} FULL 5-FOLD] Bayes p4_med: ALL={mean_absolute_error(y_avg, oof[:,84]):.2f} "
            f"HU={mean_absolute_error(y_avg[m_hu], oof[m_hu,84]):.2f} "
            f"SY={mean_absolute_error(y_avg[synth_mask_tr], oof[synth_mask_tr,84]):.2f} | "
            f"E_hat ivw HU={mean_absolute_error(y_avg[m_hu], np.clip(oof[m_hu,120],800,1800)):.2f} "
            f"SY={mean_absolute_error(y_avg[synth_mask_tr], np.clip(oof[synth_mask_tr,120],800,1800)):.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()

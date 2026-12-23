"""
Stage 3C: Multi-modal move-sequence neural models (ConvBiGRU, Pre-LN Transformer,
and color-symmetric Siamese player encoder) fusing:
  - factorized move embeddings (from, to, promo)
  - 14 per-ply bitboard/qsearch tactical features
  - 8 per-ply MaiaV2 neural chess engine readouts (E_post, slope, LL, V, dV, ent, E_hat, t1)
  - rich tabular + hash TE + TF-IDF + MaiaV2 game-level features
  - domain-probability FiLM conditioning (p_synth)

Trains with HL-Gauss 101-bin distributional CE + direct L1 + diff_elo L1 loss.
Saves full 101-bin probability distributions so the final stacker can take the
exact Bayes-optimal median of the ensembled posterior!
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader, Dataset

CACHE_DIR = Path(__file__).resolve().parents[1] / "cache"
PRED_DIR = Path(__file__).resolve().parents[1] / "preds"
PRED_DIR.mkdir(parents=True, exist_ok=True)

ELO_MIN, ELO_MAX = 800.0, 1800.0
N_BINS = 101
BIN_CENTERS = np.linspace(ELO_MIN, ELO_MAX, N_BINS, dtype=np.float32)
BIN_SIGMA = 32.0

# Drop noisy collection-artifact indicators that shift between train & test
DROP_TAB_COLS = {"res_was_missing", "illegal_flag", "n_all_plies_check", "tc_is_exact", "tc_is_missing"}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def make_soft_targets(y: np.ndarray, sigma: float = BIN_SIGMA) -> np.ndarray:
    diff = (BIN_CENTERS[None, :] - y[:, None]) / sigma
    logits = -0.5 * diff * diff
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs.astype(np.float32)


def probs_to_median(probs: np.ndarray) -> np.ndarray:
    cdf = np.cumsum(probs, axis=1)
    n = probs.shape[0]
    med = np.empty(n, dtype=np.float32)
    for i in range(n):
        idx = int(np.searchsorted(cdf[i], 0.5))
        if idx <= 0:
            med[i] = BIN_CENTERS[0]
        elif idx >= N_BINS:
            med[i] = BIN_CENTERS[-1]
        else:
            c0, c1 = cdf[i, idx - 1], cdf[i, idx]
            med[i] = BIN_CENTERS[idx - 1] + ((0.5 - c0) / max(1e-7, c1 - c0)) * 10.0
    return med


class SeqDataset(Dataset):
    def __init__(self, mv, ct, n_ply, tab, p_syn, y_avg=None, y_diff=None, y_dist=None, y_w=None, y_b=None, sw=None):
        self.mv = mv
        self.ct = ct
        self.n_ply = np.clip(n_ply, 1, mv.shape[1]).astype(np.int64)
        self.tab = tab.astype(np.float32)
        self.p_syn = p_syn.astype(np.float32)
        self.y_avg = y_avg
        self.y_diff = y_diff
        self.y_dist = y_dist
        self.y_w = y_w
        self.y_b = y_b
        self.sw = sw

    def __len__(self) -> int:
        return len(self.mv)

    def __getitem__(self, i: int):
        item = (
            self.mv[i],
            self.ct[i],
            self.n_ply[i],
            self.tab[i],
            self.p_syn[i],
        )
        if self.y_avg is None:
            return item
        return item + (self.y_avg[i], self.y_diff[i], self.y_dist[i], self.y_w[i], self.y_b[i], self.sw[i])


class MultiSegmentPool(nn.Module):
    def __init__(self, d: int, n_segs: int = 7):
        super().__init__()
        self.proj = nn.Linear(d, n_segs)

    def forward(self, h: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        scores = self.proj(h).transpose(1, 2)  # (B, S, T)
        scores = scores.masked_fill(~masks, -1e4)
        w = torch.softmax(scores, dim=-1) * masks.any(dim=-1, keepdim=True).float()
        return torch.bmm(w, h).reshape(h.size(0), -1)


def _segment_masks(T: int, lengths: torch.Tensor, v_stm: torch.Tensor) -> torch.Tensor:
    pos = torch.arange(T, device=lengths.device)[None, :]
    valid = pos < lengths[:, None]
    p4 = valid & (pos >= 4)
    w_mask = p4 & ((pos & 1) == 0)
    b_mask = p4 & ((pos & 1) == 1)
    op_mask = p4 & (pos < 22)
    mg_mask = p4 & (pos >= 22) & (pos < 64)
    late_start = torch.clamp(lengths[:, None] - 24, min=0)
    late_mask = valid & (pos >= late_start)
    # Balanced positions where MaiaV2 |V*2 - 1| < 0.76 (i.e. 0.12 < V < 0.88)
    bal_mask = p4 & (v_stm.abs() < 0.76)
    return torch.stack([valid, w_mask, b_mask, op_mask, mg_mask, late_mask, bal_mask], dim=1)


class DomainFiLM(nn.Module):
    """Smoothly modulates hidden representation based on pure-chess P(synthetic)."""
    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, d * 2))

    def forward(self, z: torch.Tensor, p_syn: torch.Tensor) -> torch.Tensor:
        g, b = self.net(p_syn[:, None]).chunk(2, dim=-1)
        return z * (1.0 + 0.5 * torch.tanh(g)) + 0.5 * b


class ConvBiGRUV2(nn.Module):
    def __init__(self, n_cont: int, n_tab: int, d_emb: int = 160, d_hid: int = 192, dropout: float = 0.22, v_col: int = 17):
        super().__init__()
        self.v_col = v_col
        self.has_maia = n_cont > 14
        self.emb_from = nn.Embedding(64, 24)
        self.emb_to = nn.Embedding(64, 24)
        self.emb_promo = nn.Embedding(5, 8)
        self.cont_proj = nn.Sequential(nn.Linear(n_cont, 112), nn.LayerNorm(112), nn.GELU())
        self.in_proj = nn.Sequential(nn.Linear(56 + 112, d_emb), nn.LayerNorm(d_emb), nn.GELU())
        self.conv3 = nn.Conv1d(d_emb, d_emb // 2, 3, padding=1)
        self.conv5 = nn.Conv1d(d_emb, d_emb // 2, 5, padding=2)
        self.conv_ln = nn.LayerNorm(d_emb)
        self.gru = nn.GRU(d_emb, d_hid, num_layers=3, batch_first=True, bidirectional=True, dropout=dropout)
        d_seq = d_hid * 2
        self.pool = MultiSegmentPool(d_seq, n_segs=7)
        self.tab_net = nn.Sequential(
            nn.Linear(n_tab, 320), nn.LayerNorm(320), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(320, 224), nn.LayerNorm(224), nn.GELU(),
        )
        self.film_tab = DomainFiLM(224)
        self.fuse = nn.Sequential(
            nn.Linear(d_seq * 7 + 224, 448), nn.LayerNorm(448), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(448, 256), nn.LayerNorm(256), nn.GELU(),
        )
        self.film_out = DomainFiLM(256)
        self.head_dist = nn.Linear(256, N_BINS)
        self.head_avg = nn.Linear(256, 1)
        self.head_diff = nn.Linear(256, 1)

    def forward(self, mv, ct, lengths, tab, p_syn):
        frm = mv & 63
        to = (mv >> 6) & 63
        promo = torch.clamp((mv >> 12) & 7, max=4)
        x = torch.cat([self.emb_from(frm), self.emb_to(to), self.emb_promo(promo), self.cont_proj(ct)], dim=-1)
        x = self.in_proj(x)
        xt = x.transpose(1, 2)
        c = torch.cat([F.gelu(self.conv3(xt)), F.gelu(self.conv5(xt))], dim=1).transpose(1, 2)
        x = self.conv_ln(x + c)
        h, _ = self.gru(x)
        v_col_safe = ct[:, :, self.v_col] if self.has_maia else ct[:, :, 0]
        masks = _segment_masks(mv.size(1), lengths, v_col_safe)
        pooled = self.pool(h, masks)
        ht = self.film_tab(self.tab_net(tab), p_syn)
        z = self.film_out(self.fuse(torch.cat([pooled, ht], dim=-1)), p_syn)
        return self.head_dist(z), self.head_avg(z).squeeze(-1), self.head_diff(z).squeeze(-1)


class TransformerV2(nn.Module):
    def __init__(self, n_cont: int, n_tab: int, max_len: int = 160, d_model: int = 192, nhead: int = 6, nlayers: int = 4, dropout: float = 0.16, v_col: int = 17):
        super().__init__()
        self.v_col = v_col
        self.has_maia = n_cont > 14
        self.emb_from = nn.Embedding(64, 28)
        self.emb_to = nn.Embedding(64, 28)
        self.emb_promo = nn.Embedding(5, 8)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.cont_proj = nn.Sequential(nn.Linear(n_cont, 112), nn.LayerNorm(112), nn.GELU())
        self.in_proj = nn.Sequential(nn.Linear(64 + 112, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.conv_loc = nn.Conv1d(d_model, d_model, 3, padding=1, groups=4)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 3,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=nlayers)
        self.pool = MultiSegmentPool(d_model, n_segs=7)
        self.tab_net = nn.Sequential(
            nn.Linear(n_tab, 320), nn.LayerNorm(320), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(320, 224), nn.LayerNorm(224), nn.GELU(),
        )
        self.film_tab = DomainFiLM(224)
        self.fuse = nn.Sequential(
            nn.Linear(d_model * 7 + 224, 448), nn.LayerNorm(448), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(448, 256), nn.LayerNorm(256), nn.GELU(),
        )
        self.film_out = DomainFiLM(256)
        self.head_dist = nn.Linear(256, N_BINS)
        self.head_avg = nn.Linear(256, 1)
        self.head_diff = nn.Linear(256, 1)

    def forward(self, mv, ct, lengths, tab, p_syn):
        B, T = mv.shape
        pos = torch.arange(T, device=mv.device)[None, :]
        valid = pos < lengths[:, None]
        frm = mv & 63
        to = (mv >> 6) & 63
        promo = torch.clamp((mv >> 12) & 7, max=4)
        x = torch.cat([self.emb_from(frm), self.emb_to(to), self.emb_promo(promo), self.cont_proj(ct)], dim=-1)
        x = self.in_proj(x) + self.pos_emb(pos)
        x = x + F.gelu(self.conv_loc(x.transpose(1, 2)).transpose(1, 2))
        h = self.enc(x, src_key_padding_mask=~valid)
        v_col_safe = ct[:, :, self.v_col] if self.has_maia else ct[:, :, 0]
        masks = _segment_masks(T, lengths, v_col_safe)
        pooled = self.pool(h, masks)
        ht = self.film_tab(self.tab_net(tab), p_syn)
        z = self.film_out(self.fuse(torch.cat([pooled, ht], dim=-1)), p_syn)
        return self.head_dist(z), self.head_avg(z).squeeze(-1), self.head_diff(z).squeeze(-1)


class SiamesePlayerNet(nn.Module):
    """
    Color-symmetric dual-player encoder: runs shared BiGRU weights on White's
    move stream and Black's (vertically flipped) move stream, then predicts
    shared avg_elo distribution plus individual player Elo asymmetry!
    """
    def __init__(self, n_cont: int, n_tab: int, d_emb: int = 128, d_hid: int = 160, dropout: float = 0.22):
        super().__init__()
        self.emb_from = nn.Embedding(64, 24)
        self.emb_to = nn.Embedding(64, 24)
        self.emb_promo = nn.Embedding(5, 8)
        self.cont_proj = nn.Sequential(nn.Linear(n_cont, 96), nn.LayerNorm(96), nn.GELU())
        self.in_proj = nn.Sequential(nn.Linear(56 + 96, d_emb), nn.LayerNorm(d_emb), nn.GELU())
        self.gru = nn.GRU(d_emb, d_hid, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        d_p = d_hid * 2
        self.attn = nn.Linear(d_p, 3)  # all, opening(2..10), balanced/late
        self.player_head = nn.Sequential(
            nn.Linear(d_p * 3, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(dropout),
        )
        self.tab_net = nn.Sequential(
            nn.Linear(n_tab, 320), nn.LayerNorm(320), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(320, 192), nn.LayerNorm(192), nn.GELU(),
        )
        self.film = DomainFiLM(192)
        self.fuse = nn.Sequential(
            nn.Linear(192 * 3, 384), nn.LayerNorm(384), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(384, 256), nn.LayerNorm(256), nn.GELU(),
        )
        self.film_out = DomainFiLM(256)
        self.head_dist = nn.Linear(256, N_BINS)
        self.head_avg = nn.Linear(256, 1)
        self.head_diff_sym = nn.Linear(192, 1)
        self.head_diff_ctx = nn.Linear(256, 1)

    def _encode_side(self, mv_s, ct_s, valid_s):
        frm = mv_s & 63
        to = (mv_s >> 6) & 63
        promo = torch.clamp((mv_s >> 12) & 7, max=4)
        x = torch.cat([self.emb_from(frm), self.emb_to(to), self.emb_promo(promo), self.cont_proj(ct_s)], dim=-1)
        h, _ = self.gru(self.in_proj(x))
        T_s = mv_s.size(1)
        pos = torch.arange(T_s, device=mv_s.device)[None, :]
        m_op = valid_s & (pos >= 2) & (pos < 12)
        m_rest = valid_s & (pos >= 12)
        masks = torch.stack([valid_s, m_op, m_rest], dim=1)
        sc = self.attn(h).transpose(1, 2).masked_fill(~masks, -1e4)
        w = torch.softmax(sc, dim=-1) * masks.any(dim=-1, keepdim=True).float()
        pooled = torch.bmm(w, h).reshape(h.size(0), -1)
        return self.player_head(pooled)

    def forward(self, mv, ct, lengths, tab, p_syn):
        B, T = mv.shape
        pos = torch.arange(T, device=mv.device)[None, :]
        valid = pos < lengths[:, None]

        # Split even (White) and odd (Black) plies; vertically flip Black squares (xor 56)
        mv_w, ct_w, vw = mv[:, 0::2], ct[:, 0::2], valid[:, 0::2]
        mv_b_raw, ct_b_raw, vb = mv[:, 1::2], ct[:, 1::2], valid[:, 1::2]
        fw = (mv_b_raw & 63) ^ 56
        tw = ((mv_b_raw >> 6) & 63) ^ 56
        pr = mv_b_raw & (7 << 12)
        mv_b = fw | (tw << 6) | pr

        # Flip White-perspective continuous features [0:q_w, 1:st_w, 3:st_drop?, 4:md, 13:side] for Black
        ct_b = ct_b_raw.clone()
        ct_b[:, :, 0] = -ct_b_raw[:, :, 0]
        ct_b[:, :, 1] = -ct_b_raw[:, :, 1]
        ct_b[:, :, 4] = -ct_b_raw[:, :, 4]
        ct_b[:, :, 13] = 0.0
        ct_w = ct_w.clone()
        ct_w[:, :, 13] = 0.0

        hw = self._encode_side(mv_w, ct_w, vw)
        hb = self._encode_side(mv_b, ct_b, vb)
        h_sym = 0.5 * (hw + hb)
        h_dif = hw - hb
        ht = self.film(self.tab_net(tab), p_syn)
        z = self.film_out(self.fuse(torch.cat([h_sym, h_dif.abs(), ht], dim=-1)), p_syn)
        # Antisymmetric diff term + context refinement
        p_diff = self.head_diff_sym(h_dif).squeeze(-1) + 0.3 * self.head_diff_ctx(z).squeeze(-1)
        return self.head_dist(z), self.head_avg(z).squeeze(-1), p_diff


def load_features(maia_tags: list[str], domain_tag: str):
    meta_tr = pd.read_pickle(CACHE_DIR / "meta_train.pkl")
    tab_tr = pd.read_pickle(CACHE_DIR / "tab_train.pkl")
    tab_te = pd.read_pickle(CACHE_DIR / "tab_test.pkl")
    keep_cols = [c for c in tab_tr.columns if c not in DROP_TAB_COLS]
    tab_tr_c = tab_tr[keep_cols].reset_index(drop=True)
    tab_te_c = tab_te[keep_cols].reset_index(drop=True)

    parts_tr = [tab_tr_c]
    parts_te = [tab_te_c]
    for opt_name in ("hash", "tfidf"):
        p1, p2 = PRED_DIR / f"{opt_name}_oof.pkl", PRED_DIR / f"{opt_name}_test.pkl"
        if p1.is_file() and p2.is_file():
            parts_tr.append(pd.read_pickle(p1).reset_index(drop=True))
            parts_te.append(pd.read_pickle(p2).reset_index(drop=True))
    maia_dfs_tr, maia_dfs_te = {}, {}
    for mt in maia_tags:
        p1, p2 = PRED_DIR / f"{mt}_oof.pkl", PRED_DIR / f"{mt}_test.pkl"
        if p1.is_file() and p2.is_file():
            df1 = pd.read_pickle(p1).reset_index(drop=True)
            df2 = pd.read_pickle(p2).reset_index(drop=True)
            parts_tr.append(df1)
            parts_te.append(df2)
            maia_dfs_tr[mt] = df1
            maia_dfs_te[mt] = df2

    # Cross-model MaiaV2-Synth vs Base differential features (strong domain + skill cue)
    if "maia2" in maia_dfs_tr and "maia2_syn" in maia_dfs_tr:
        mb_tr, ms_tr = maia_dfs_tr["maia2"], maia_dfs_tr["maia2_syn"]
        mb_te, ms_te = maia_dfs_te["maia2"], maia_dfs_te["maia2_syn"]
        diff_cols = ["rawll_p4", "rawll_bal", "rawll_all", "ent_bal", "t1_hi", "eh_all", "eh_b", "eh_w", "post_p4_exp", "post_bal_exp", "dv_bal"]
        d_tr = {f"ms_minus_mb_{c}": (ms_tr[f"maia2_syn_{c}"] - mb_tr[f"maia2_{c}"]).values.astype(np.float32) for c in diff_cols}
        d_te = {f"ms_minus_mb_{c}": (ms_te[f"maia2_syn_{c}"] - mb_te[f"maia2_{c}"]).values.astype(np.float32) for c in diff_cols}
        parts_tr.append(pd.DataFrame(d_tr))
        parts_te.append(pd.DataFrame(d_te))

    # Optional extra lookahead & ply-4+ rhythm TF-IDF blocks; preserve NaNs for fold-safe imputation
    for extra in ("la_d3_syn", "tfidf_p4"):
        p1, p2 = PRED_DIR / f"{extra}_oof.pkl", PRED_DIR / f"{extra}_test.pkl"
        if p1.is_file() and p2.is_file():
            df1 = pd.read_pickle(p1).reset_index(drop=True).copy()
            df2 = pd.read_pickle(p2).reset_index(drop=True).copy()
            n_pos_col = f"{extra}_la_n_pos"
            if n_pos_col in df1.columns:
                pres1 = (df1[n_pos_col].values > 0).astype(np.float32)
                pres2 = (df2[n_pos_col].values > 0).astype(np.float32)
                df1.loc[pres1 == 0, :] = np.nan
                df2.loc[pres2 == 0, :] = np.nan
                df1[f"{extra}_present"] = pres1
                df2[f"{extra}_present"] = pres2
            parts_tr.append(df1)
            parts_te.append(df2)

    X_tr = pd.concat(parts_tr, axis=1).values.astype(np.float32)
    X_te = pd.concat(parts_te, axis=1).values.astype(np.float32)
    X_tr[np.isinf(X_tr)] = np.nan
    X_te[np.isinf(X_te)] = np.nan

    mv_tr = np.load(CACHE_DIR / "seq_mv_train.npy")
    mv_te = np.load(CACHE_DIR / "seq_mv_test.npy")
    ct_tr_list = [np.load(CACHE_DIR / "seq_ct_train.npy")]
    ct_te_list = [np.load(CACHE_DIR / "seq_ct_test.npy")]

    # Concatenate ALL available per-ply MaiaV2 / MaiaV2-Synth neural readouts onto continuous sequence tensor
    for mt in maia_tags:
        s1 = CACHE_DIR / f"{mt}_seq_oof.npy"
        s2 = CACHE_DIR / f"{mt}_seq_test.npy"
        if s1.is_file() and s2.is_file():
            ms_tr = np.nan_to_num(np.load(s1), nan=0.0, posinf=0.0, neginf=0.0)
            ms_te = np.nan_to_num(np.load(s2), nan=0.0, posinf=0.0, neginf=0.0)
            ct_tr_list.append(ms_tr)
            ct_te_list.append(ms_te)
            print(f"Fused [{mt}] per-ply sequence: +{ms_tr.shape[2]} ch", flush=True)
    ct_tr = np.concatenate(ct_tr_list, axis=2)
    ct_te = np.concatenate(ct_te_list, axis=2)
    print(f"Final sequence cont tensor: ct_tr={ct_tr.shape}", flush=True)

    p_tr = np.load(PRED_DIR / f"{domain_tag}_p_tr.npy").astype(np.float32)
    p_te = np.load(PRED_DIR / f"{domain_tag}_p_te.npy").astype(np.float32)

    return meta_tr, tab_tr["n_ply"].values.astype(np.int64), tab_te["n_ply"].values.astype(np.int64), X_tr, X_te, mv_tr, mv_te, ct_tr, ct_te, p_tr, p_te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["bigru", "transformer", "siamese"], required=True)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--maia_tags", default="maia2,maia2_syn")
    ap.add_argument("--domain_tag", default="domain_v1")
    ap.add_argument("--syn_weight", type=float, default=1.0, help="Importance weight multiplier for synthetic games")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    device = get_device()
    mtags = [x.strip() for x in args.maia_tags.split(",") if x.strip()]
    name = args.tag or f"{args.arch}_v2"
    print(f"=== Stage 3C [{name}] arch={args.arch} device={device} epochs={args.epochs} syn_w={args.syn_weight} ===", flush=True)

    meta_tr, n_ply_tr, n_ply_te, X_tr, X_te, mv_tr, mv_te, ct_tr, ct_te, p_tr, p_te = load_features(mtags, args.domain_tag)
    print(f"Tabular feature dim: {X_tr.shape[1]}, Seq cont dim: {ct_tr.shape[2]}", flush=True)

    y_avg = meta_tr["avg_elo"].values.astype(np.float32)
    y_diff = meta_tr["diff_elo"].values.astype(np.float32)
    y_w = meta_tr["white_elo"].values.astype(np.float32)
    y_b = meta_tr["black_elo"].values.astype(np.float32)
    y_dist = make_soft_targets(y_avg)
    folds = meta_tr["fold"].values.astype(np.int32)
    bin_c_t = torch.tensor(BIN_CENTERS, device=device)

    # Diagnostic masks
    syn_diag = p_tr >= 0.5
    hu_diag = ~syn_diag

    # Smooth importance weighting for domain shift (optional > 1.0)
    sw_all = (1.0 + (args.syn_weight - 1.0) * p_tr).astype(np.float32)

    folds_list = [int(x) for x in args.folds.split(",")]
    for f in folds_list:
        t_f = time.perf_counter()
        set_seed(42 + f)
        ti = np.where(folds != f)[0]
        vi = np.where(folds == f)[0]

        # Fold-safe median imputation (for masked uncomputed lookahead cols) before RobustScaler
        col_med = np.nan_to_num(np.nanmedian(X_tr[ti], axis=0), nan=0.0, posinf=0.0, neginf=0.0)
        x_ti = np.where(np.isnan(X_tr[ti]), col_med, X_tr[ti])
        x_vi = np.where(np.isnan(X_tr[vi]), col_med, X_tr[vi])
        x_te = np.where(np.isnan(X_te), col_med, X_te)

        scaler = RobustScaler()
        tab_t = np.clip(scaler.fit_transform(x_ti), -10.0, 10.0).astype(np.float32)
        tab_v = np.clip(scaler.transform(x_vi), -10.0, 10.0).astype(np.float32)
        tab_e = np.clip(scaler.transform(x_te), -10.0, 10.0).astype(np.float32)

        ya_t = (y_avg[ti] - 1300.0) / 300.0
        ya_v = (y_avg[vi] - 1300.0) / 300.0
        yd_t = y_diff[ti] / 35.0
        yd_v = y_diff[vi] / 35.0

        ds_tr = SeqDataset(mv_tr[ti], ct_tr[ti], n_ply_tr[ti], tab_t, p_tr[ti], ya_t, yd_t, y_dist[ti], y_w[ti], y_b[ti], sw_all[ti])
        ds_va = SeqDataset(mv_tr[vi], ct_tr[vi], n_ply_tr[vi], tab_v, p_tr[vi], ya_v, yd_v, y_dist[vi], y_w[vi], y_b[vi], sw_all[vi])
        ds_te = SeqDataset(mv_te, ct_te, n_ply_te, tab_e, p_te)

        dl_tr = DataLoader(ds_tr, batch_size=args.bs, shuffle=True, num_workers=0)
        dl_va = DataLoader(ds_va, batch_size=512, shuffle=False, num_workers=0)
        dl_te = DataLoader(ds_te, batch_size=512, shuffle=False, num_workers=0)

        if args.arch == "bigru":
            model = ConvBiGRUV2(ct_tr.shape[2], X_tr.shape[1]).to(device)
        elif args.arch == "transformer":
            model = TransformerV2(ct_tr.shape[2], X_tr.shape[1]).to(device)
        else:
            model = SiamesePlayerNet(ct_tr.shape[2], X_tr.shape[1]).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.02)

        best_rw = 1e9
        best_pack = None
        best_state = None
        sy_v_m = syn_diag[vi]
        hu_v_m = ~sy_v_m

        for ep in range(1, args.epochs + 1):
            model.train()
            tr_l = 0.0
            for mv_b, ct_b, L_b, tb_b, ps_b, ya_b, yd_b, ydist_b, _, _, sw_b in dl_tr:
                mv_b = mv_b.to(device=device, dtype=torch.long)
                ct_b = ct_b.to(device=device, dtype=torch.float32)
                L_b = L_b.to(device)
                tb_b, ps_b = tb_b.to(device), ps_b.to(device)
                ya_b, yd_b, ydist_b, sw_b = ya_b.to(device), yd_b.to(device), ydist_b.to(device), sw_b.to(device)

                opt.zero_grad(set_to_none=True)
                logits, pa, pd_ = model(mv_b, ct_b, L_b, tb_b, ps_b)
                lp = F.log_softmax(logits, dim=-1)
                l_ce = (-(ydist_b * lp).sum(dim=-1) * sw_b).sum() / sw_b.sum()
                p_exp = (lp.exp() * bin_c_t[None, :]).sum(dim=-1)
                l_exp = (F.l1_loss((p_exp - 1300.0) / 300.0, ya_b, reduction="none") * sw_b).sum() / sw_b.sum()
                l_dir = (F.l1_loss(pa, ya_b, reduction="none") * sw_b).sum() / sw_b.sum()
                l_dif = (F.l1_loss(pd_, yd_b, reduction="none") * sw_b).sum() / sw_b.sum()
                loss = 0.45 * l_ce + 0.65 * l_dir + 0.45 * l_exp + 0.18 * l_dif
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                tr_l += float(loss.item())
            sched.step()

            model.eval()
            vp_l, vd_l, vf_l = [], [], []
            with torch.no_grad():
                for batch in dl_va:
                    mv_b, ct_b, L_b, tb_b, ps_b = batch[:5]
                    logits, pa, pd_ = model(
                        mv_b.to(device=device, dtype=torch.long),
                        ct_b.to(device=device, dtype=torch.float32),
                        L_b.to(device),
                        tb_b.to(device),
                        ps_b.to(device),
                    )
                    vp_l.append(F.softmax(logits, dim=-1).cpu().numpy())
                    vd_l.append(pa.cpu().numpy() * 300.0 + 1300.0)
                    vf_l.append(pd_.cpu().numpy() * 35.0)
            probs_v = np.concatenate(vp_l, axis=0)
            dir_v = np.concatenate(vd_l, axis=0)
            dif_v = np.concatenate(vf_l, axis=0)
            med_v = probs_to_median(probs_v)
            bl_v = np.clip(0.5 * med_v + 0.5 * dir_v, 800, 1800)
            mae_hu = mean_absolute_error(y_avg[vi][hu_v_m], bl_v[hu_v_m])
            mae_sy = mean_absolute_error(y_avg[vi][sy_v_m], bl_v[sy_v_m]) if sy_v_m.any() else mae_hu
            mae_rw = 0.64 * mae_hu + 0.36 * mae_sy
            mae_all = mean_absolute_error(y_avg[vi], bl_v)
            mark = ""
            if mae_rw < best_rw:
                best_rw = mae_rw
                best_pack = (probs_v, med_v, dir_v, dif_v)
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                mark = " *"
            print(f"  f{f} ep{ep:02d}/{args.epochs} loss={tr_l/len(dl_tr):.4f} | ALL={mae_all:.2f} HU={mae_hu:.2f} SY={mae_sy:.2f} RW={mae_rw:.2f}{mark}", flush=True)

        probs_v, med_v, dir_v, dif_v = best_pack
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        tp_l, td_l, tf_l = [], [], []
        with torch.no_grad():
            for mv_b, ct_b, L_b, tb_b, ps_b in dl_te:
                logits, pa, pd_ = model(
                    mv_b.to(device=device, dtype=torch.long),
                    ct_b.to(device=device, dtype=torch.float32),
                    L_b.to(device),
                    tb_b.to(device),
                    ps_b.to(device),
                )
                tp_l.append(F.softmax(logits, dim=-1).cpu().numpy())
                td_l.append(pa.cpu().numpy() * 300.0 + 1300.0)
                tf_l.append(pd_.cpu().numpy() * 35.0)
        probs_e = np.concatenate(tp_l, axis=0)
        dir_e = np.concatenate(td_l, axis=0)
        dif_e = np.concatenate(tf_l, axis=0)
        med_e = probs_to_median(probs_e)

        np.savez(
            PRED_DIR / f"{name}_f{f}.npz",
            probs_v=probs_v.astype(np.float16), med_v=med_v, dir_v=dir_v, dif_v=dif_v,
            probs_e=probs_e.astype(np.float16), med_e=med_e, dir_e=dir_e, dif_e=dif_e,
        )
        print(f"  [fold {f}] saved best RW={best_rw:.3f} ({time.perf_counter()-t_f:.1f}s)", flush=True)

    # Assemble full 5-fold when complete
    if all((PRED_DIR / f"{name}_f{f}.npz").is_file() for f in range(5)):
        n_tr, n_te = len(y_avg), len(mv_te)
        oof_p = np.zeros((n_tr, N_BINS), dtype=np.float32)
        oof_m = np.zeros(n_tr, dtype=np.float32)
        oof_d = np.zeros(n_tr, dtype=np.float32)
        oof_f = np.zeros(n_tr, dtype=np.float32)
        te_p = np.zeros((n_te, N_BINS), dtype=np.float32)
        te_m = np.zeros(n_te, dtype=np.float32)
        te_d = np.zeros(n_te, dtype=np.float32)
        te_f = np.zeros(n_te, dtype=np.float32)
        for f in range(5):
            vi = np.where(folds == f)[0]
            z = np.load(PRED_DIR / f"{name}_f{f}.npz")
            oof_p[vi] = z["probs_v"].astype(np.float32)
            oof_m[vi] = z["med_v"]
            oof_d[vi] = z["dir_v"]
            oof_f[vi] = z["dif_v"]
            te_p += z["probs_e"].astype(np.float32) * 0.2
            te_m += z["med_e"] * 0.2
            te_d += z["dir_e"] * 0.2
            te_f += z["dif_e"] * 0.2
        np.savez(
            PRED_DIR / f"{name}_full.npz",
            oof_probs=oof_p.astype(np.float16), oof_med=oof_m, oof_dir=oof_d, oof_diff=oof_f,
            te_probs=te_p.astype(np.float16), te_med=te_m, te_dir=te_d, te_diff=te_f,
        )
        bl = np.clip(0.5 * oof_m + 0.5 * oof_d, 800, 1800)
        pw = np.clip(bl + 0.5 * oof_f, 800, 1800)
        pb = np.clip(bl - 0.5 * oof_f, 800, 1800)
        pair_all = 0.5 * (mean_absolute_error(y_w, pw) + mean_absolute_error(y_b, pb))
        pair_hu = 0.5 * (mean_absolute_error(y_w[hu_diag], pw[hu_diag]) + mean_absolute_error(y_b[hu_diag], pb[hu_diag]))
        pair_sy = 0.5 * (mean_absolute_error(y_w[syn_diag], pw[syn_diag]) + mean_absolute_error(y_b[syn_diag], pb[syn_diag]))
        print(f"\n[{name} FULL 5-FOLD] PAIR ALL={pair_all:.3f} | HU={pair_hu:.3f} | SY={pair_sy:.3f} | RW={0.64*pair_hu+0.36*pair_sy:.3f}", flush=True)


if __name__ == "__main__":
    main()

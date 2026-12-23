"""
Fine-tuned Synthetic-Domain MaiaV2 Specialist (maia2_syn).
Reuses the exact MaiaV2Net architecture and pre-trained fold checkpoints from
maia_v2.py (strictly fold != f, zero target leakage), fine-tuning on dense
stride=1 ply>=4 positions from the pure-chess synthetic anchor games in train.csv.

Outputs:
  - preds/{tag}_oof.pkl, preds/{tag}_test.pkl  (144 game-level Bayes/V/E_hat features)
  - cache/{tag}_seq_oof.npy, cache/{tag}_seq_test.npy  (per-ply neural readouts)
  - models/{tag}_f{f}.pt  (state_dict checkpoints)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error

sys.path.insert(0, str(Path(__file__).parent))
import maia_v2 as mv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--ch", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--max_pos_game", type=int, default=60)
    ap.add_argument("--domain_tag", default="domain_v1")
    ap.add_argument("--p_thr", type=float, default=0.50)
    ap.add_argument("--base_tag", default="maia2")
    ap.add_argument("--tag", default="maia2_syn")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"=== MaiaV2-Synth [{args.tag}] device={device} ch={args.ch} blk={args.blocks} epochs={args.epochs} lr={args.lr} ===", flush=True)

    meta_tr = pd.read_pickle(mv.CACHE_DIR / "meta_train.pkl")
    meta_te = pd.read_pickle(mv.CACHE_DIR / "meta_test.pkl")
    p_tr = np.load(mv.PRED_DIR / f"{args.domain_tag}_p_tr.npy")
    folds = meta_tr["fold"].values.astype(np.int32)
    y_w = meta_tr["white_elo"].values.astype(np.float32)
    y_b = meta_tr["black_elo"].values.astype(np.float32)
    y_avg = meta_tr["avg_elo"].values.astype(np.float32)
    n_tr, n_te = len(meta_tr), len(meta_te)

    syn_mask_tr = p_tr >= args.p_thr
    syn_gids = np.where(syn_mask_tr)[0].astype(np.int32)
    print(f"Synthetic training games (p >= {args.p_thr}): {len(syn_gids):,} ({len(syn_gids)/n_tr*100:.2f}%)", flush=True)

    # Extract dense ply>=4 positions strictly for synthetic training games
    syn_npz = mv.CACHE_DIR / f"{args.tag}_tr_dense.npz"
    if syn_npz.is_file():
        z = np.load(syn_npz)
        sb, sm, smv, sg = z["b"], z["m"], z["mv"], z["g"]
    else:
        t0 = time.perf_counter()
        sb, sm, smv, sg = mv.extract_parallel(
            meta_tr["moves_uci"].iloc[syn_gids].tolist(),
            meta_tr["res_norm"].iloc[syn_gids].tolist(),
            syn_gids,
            stride=1, start_ply=4, max_per_game=args.max_pos_game, max_ply_cap=160, n_workers=args.workers,
        )
        np.savez(syn_npz, b=sb, m=sm, mv=smv, g=sg)
        print(f"Extracted {len(sb):,} dense synth train positions (Black frac={(sm[:,6]==1).mean():.3f}) in {time.perf_counter()-t0:.1f}s", flush=True)

    # Pre-extracted full stride=1 test positions (reuse from maia_v2.py)
    ze = np.load(mv.CACHE_DIR / "maia2_te_full.npz")
    te_b, te_m, te_mv, te_g = ze["b"], ze["m"], ze["mv"], ze["g"]

    pos_elo = np.where(sm[:, 6] == 0, y_w[sg], y_b[sg]).astype(np.float32)
    pos_fold = folds[sg]
    centers_t = torch.tensor(mv.ELO_CENTERS, device=device)
    col_names = mv.build_col_names(args.tag)

    for f in [int(x) for x in args.folds.split(",")]:
        t_f = time.perf_counter()
        torch.manual_seed(142 + f)
        np.random.seed(142 + f)

        tr_idx = np.where(pos_fold != f)[0]
        print(f"\n[fold {f}] synth_train_pos={len(tr_idx):,}", flush=True)

        model = mv.MaiaV2Net(ch=args.ch, n_blocks=args.blocks).to(device)
        base_ckpt = mv.MODEL_DIR / f"{args.base_tag}_f{f}.pt"
        model.load_state_dict(torch.load(base_ckpt, map_location=device, weights_only=True))
        print(f"  loaded base checkpoint {base_ckpt.name}", flush=True)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4, eps=1e-5)
        steps_per_ep = (len(tr_idx) + args.bs - 1) // args.bs
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps_per_ep * args.epochs, pct_start=0.15)

        # Full stride=1 val fold positions ONLY for this fold (for full OOF matrix + seq)
        vg = np.where(folds == f)[0]
        va_b, va_m, va_mv, va_g = mv.extract_parallel(
            meta_tr["moves_uci"].iloc[vg].tolist(),
            meta_tr["res_norm"].iloc[vg].tolist(),
            vg.astype(np.int32),
            stride=1, start_ply=0, max_per_game=0, max_ply_cap=160, n_workers=args.workers,
        )
        # Subset of synthetic val positions for fast per-epoch progress eval
        vs_idx = np.where(syn_mask_tr[va_g] & (va_m[:, 4] >= 4))[0]
        vsg = vg[syn_mask_tr[vg]]

        rng = np.random.default_rng(200 + f)
        best_sy = 1e9
        best_state = None
        for ep in range(1, args.epochs + 1):
            t_ep = time.perf_counter()
            model.train()
            perm = rng.permutation(tr_idx)
            ep_b = torch.from_numpy(sb[perm])
            ep_m = torch.from_numpy(sm[perm])
            ep_f = torch.from_numpy(smv[perm, 0].astype(np.int64))
            ep_t = torch.from_numpy(smv[perm, 1].astype(np.int64))
            ep_e = torch.from_numpy(pos_elo[perm])
            ep_r = torch.from_numpy(sm[perm, 7].astype(np.int64))
            run_pol = run_val = run_elo = 0.0
            cnt = 0
            for i in range(0, len(perm), args.bs):
                j = min(len(perm), i + args.bs)
                x = mv.encode_planes(ep_b[i:j], ep_m[i:j], device, dtype=torch.float32)
                frm_t, to_t = ep_f[i:j].to(device), ep_t[i:j].to(device)
                elo_t, res_t = ep_e[i:j].to(device), ep_r[i:j].to(device)

                lf, lt, v_log, mu, ls = model(x, frm_t, to_t)
                d = (centers_t[None, :] - elo_t[:, None]) / mv.SIGMA_ELO
                w = torch.softmax(-0.5 * d * d, dim=-1)
                ar = torch.arange(j - i, device=device)
                ce_pol = -(F.log_softmax(lf, dim=-1)[ar, :, frm_t] + F.log_softmax(lt, dim=-1)[ar, :, to_t])
                loss_pol = (w * ce_pol).sum(dim=-1).mean()
                vm = res_t >= 0
                loss_val = F.cross_entropy(v_log[vm], res_t[vm]) if vm.any() else torch.tensor(0.0, device=device)
                y_norm = (elo_t - 1300.0) / 300.0
                lsc = torch.clamp(ls, -2.0, 1.5)
                loss_gnll = 0.5 * (torch.exp(-2.0 * lsc) * (y_norm - mu) ** 2 + 2.0 * lsc).mean()
                loss_elo = 0.25 * loss_gnll + 0.75 * F.l1_loss(mu, y_norm)
                loss = loss_pol + 0.25 * loss_val + 0.70 * loss_elo

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                sched.step()
                run_pol += float(loss_pol.item())
                run_val += float(loss_val.item())
                run_elo += float(loss_elo.item())
                cnt += 1

            # Evaluate strictly on held-out fold synthetic games!
            vf_s, _ = mv.score_games_full(model, va_b[vs_idx], va_m[vs_idx], va_mv[vs_idx], va_g[vs_idx], n_tr, device, bs=1536, fill_seq=False)
            mae_b = mean_absolute_error(y_avg[vsg], vf_s[vsg, 84])
            mae_e = mean_absolute_error(y_avg[vsg], np.clip(vf_s[vsg, 120], 800, 1800))
            mae_m = min(mae_b, mae_e)
            mark = ""
            if mae_m < best_sy:
                best_sy = mae_m
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                mark = " *"
            print(
                f"  f{f} ep{ep}/{args.epochs} ({time.perf_counter()-t_ep:.1f}s) pol={run_pol/cnt:.3f} val={run_val/cnt:.3f} elo={run_elo/cnt:.3f} | "
                f"SY val Bayes={mae_b:.2f} E_hat={mae_e:.2f}{mark}",
                flush=True,
            )

        if best_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        torch.save(model.state_dict(), mv.MODEL_DIR / f"{args.tag}_f{f}.pt")

        # Full stride=1 scoring of val fold and test
        t_sc = time.perf_counter()
        va_feats, va_seq = mv.score_games_full(model, va_b, va_m, va_mv, va_g, n_tr, device, bs=1536, fill_seq=True)
        te_feats, te_seq = mv.score_games_full(model, te_b, te_m, te_mv, te_g, n_te, device, bs=1536, fill_seq=True)
        np.save(mv.PRED_DIR / f"{args.tag}_va_f{f}.npy", va_feats[vg])
        np.save(mv.PRED_DIR / f"{args.tag}_te_f{f}.npy", te_feats)
        np.save(mv.PRED_DIR / f"{args.tag}_seq_va_f{f}.npy", va_seq[vg])
        np.save(mv.PRED_DIR / f"{args.tag}_seq_te_f{f}.npy", te_seq)
        print(f"  [fold {f}] scored full val+test in {time.perf_counter()-t_sc:.1f}s | best SY={best_sy:.2f} (total {time.perf_counter()-t_f:.1f}s)", flush=True)

    # Assemble 5-fold arrays if complete
    if all((mv.PRED_DIR / f"{args.tag}_va_f{f}.npy").is_file() for f in range(5)):
        oof = np.zeros((n_tr, len(col_names)), dtype=np.float32)
        te_avg = np.zeros((n_te, len(col_names)), dtype=np.float32)
        seq_oof = np.zeros((n_tr, mv.MAX_SEQ_LEN, mv.N_SEQ_MAIA), dtype=np.float16)
        seq_te = np.zeros((n_te, mv.MAX_SEQ_LEN, mv.N_SEQ_MAIA), dtype=np.float32)
        for f in range(5):
            vg = np.where(folds == f)[0]
            oof[vg] = np.load(mv.PRED_DIR / f"{args.tag}_va_f{f}.npy")
            te_avg += np.load(mv.PRED_DIR / f"{args.tag}_te_f{f}.npy") * 0.2
            seq_oof[vg] = np.load(mv.PRED_DIR / f"{args.tag}_seq_va_f{f}.npy")
            seq_te += np.load(mv.PRED_DIR / f"{args.tag}_seq_te_f{f}.npy").astype(np.float32) * 0.2
        pd.DataFrame(oof, columns=col_names).to_pickle(mv.PRED_DIR / f"{args.tag}_oof.pkl")
        pd.DataFrame(te_avg, columns=col_names).to_pickle(mv.PRED_DIR / f"{args.tag}_test.pkl")
        np.save(mv.CACHE_DIR / f"{args.tag}_seq_oof.npy", seq_oof)
        np.save(mv.CACHE_DIR / f"{args.tag}_seq_test.npy", seq_te.astype(np.float16))
        print(
            f"\n[{args.tag} FULL 5-FOLD] SY Bayes p4_med={mean_absolute_error(y_avg[syn_mask_tr], oof[syn_mask_tr, 84]):.2f} "
            f"| SY E_hat={mean_absolute_error(y_avg[syn_mask_tr], np.clip(oof[syn_mask_tr, 120], 800, 1800)):.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()

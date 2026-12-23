# IITG.ai Square One — Chess Elo Prediction & Chess Bot

**Name:** Manda Sriram  
**Roll Number:** `260122035`  
**Department:** Chemical Science and Technology, IIT Guwahati  
**GitHub:** [`SriramManda`](https://github.com/SriramManda)

---

## Quick Summary

| Task | Deliverable | Key Result |
|---|---|---|
| **Task 1 (Mandatory)** — Elo Prediction | [`task1/solution.ipynb`](task1/solution.ipynb), [`task1/submission.csv`](task1/submission.csv), [`task1/src/`](task1/src/) | **#1 Public LB MAE: `120.56667`** *(+17.75 Elo ahead of #2 at `138.31239`)* · 5-fold OOF Pair MAE: **`131.97` all / `123.47` human / `221.03` synthetic** |
| **Task 2 (Bonus)** — Chess Bot | [`task2/bot.py`](task2/bot.py), [`task2/README.md`](task2/README.md) | **Pure-Python bitboard PVS alpha-beta engine (`< 100 KB`, zero weights)** · `12/12` vs Random, Greedy, Minimax-2, Minimax-3, SF Skill-0, SF Elo 1500 · `5/6` vs SF Elo 2200 · max latency `759 ms` (`0` faults) |

Both tasks are 100% rule-compliant: no external chess datasets, no PGN lookups, no pre-trained rating predictors, and no runtime chess engines or opening books.

---

## Repository Layout

```text
SriramManda-square-one/
├── README.md                      # You are here
├── task1/
│   ├── submission.csv             # Final selected Kaggle submission (14,732 rows, id,elo)
│   ├── solution.ipynb             # Executed end-to-end notebook (EDA, cleaning, FE, stacking, plots)
│   ├── requirements.txt           # Task 1 Python dependencies
│   ├── figures/                   # Generated diagnostic & progression charts (fig1..fig5.png)
│   └── src/                       # Modular reproducible training pipeline (01..09)
└── task2/
    ├── bot.py                     # Standalone bitboard chess bot defining get_move(fen: str) -> str
    ├── requirements.txt           # Approved sandbox dependency (python-chess>=1.999)
    └── README.md                  # Engine design, pruning/eval details & sparring benchmarks
```

*(Raw competition CSVs `train.csv` / `test.csv` are excluded via `.gitignore` per competition data-access rules. Standalone Task 2 archive `Manda_Sriram_task2.zip` mirrors `task2/` at top level, `~21 KB` zipped.)*

---

## Task 1 — Chess Player Rating (Elo) Prediction

### 1. What I Found in the Raw Logs
Auditing `train.csv` (`144,134` rows) and `test.csv` (`7,366` rows) as raw strings turned up several quiet traps:
- **Disguised missing & messy metadata:** `45,186` missing/`?`/`*` results, `16,874` blank/text/outlier `num_moves` (`"22 moves"`, `-10`, `-1`, `5000`), and `17,253` whitespace/casing variants in `time_control`.
- **Provisional ratings (`?` suffix):** `16,764` rows (`11.6%`) have a trailing `?` on Elo — blindly calling `pd.to_numeric(..., errors="coerce")` would drop them unnecessarily.
- **Duplicates with conflicting cleanliness:** `1,500` duplicate `game_id` rows; coalescing each group keeps the cleanest `time_control`, non-missing `result`, and non-provisional rating instead of blindly keeping the first row.
- **Corrupted sentinel Elos:** `717` raw rows (`713` unique games after dedup) contain `-1`, `0`, `100`, or `9999`. Dropping only those yields **`141,921` clean games** with nearly **uniform** ratings in `[800, 1800]` (empirical median baseline MAE = **`246.90`**, theoretical Uniform = `250.0`).
- **Tight opponent pairing:** `corr(white_elo, black_elo) = 0.9933` (`mean |W − B| = 25.45`), so predicting **`avg_elo = (W + B) / 2`** and **`diff_elo = W − B`** separately beats independent White/Black regression.

![Raw data audit](task1/figures/fig1_eda_audit.png)

### 2. The Core Discovery: Pure-Chess Domain Shift
Game length jumps sharply from a median of **`69` plies in train** to **`81` plies in test**, with a sharp spike at **ply `200`** (`100`-move adjudication cap). Both files actually mix normal online human games with embedded benchmark/synthetic games whose blunder rates and castling rates stay nearly flat across Elo.

Instead of exploiting CSV-formatting artifacts (which I explicitly dropped from training), I built a **pure-chess Positive-Unlabeled (PU) domain classifier** (`task1/src/04b_domain_v2.py`) combining opening log-likelihood ratios, pure chess-style metrics, and **MaiaV2-Synth vs MaiaV2-Base** move-probability differentials with **EM prior-shift adaptation**. That cleanly lifts style+MaiaDiff-only OOF AUC to **`0.98668`** and estimates the shift from **`8.7%` synthetic in train** (`12,358` games) to **`42.9%` in test** (`3,163` games).

![Domain shift](task1/figures/fig2_domain_shift.png)

![Human vs synthetic chess signal](task1/figures/fig3_chess_signal.png)

### 3. Feature Engineering & Model Families
All modeling uses a single fixed **5-fold StratifiedKFold split** (20 quantile bins of `avg_elo`, `seed=42`). Every encoding, vectorizer model, neural net, GBDT, and meta-learner obeys this exact split.

1. **Bitboard + Qsearch-Every-Ply Engine (`424` features):** Reused my own pure-Python bitboard engine (`task2/bot.py`) to replay all `149,287` games and compute per-side/phase ACPL (`log_acpl`, `blun50..800`, `exact0..30`), castling & king shield, minor development (`@6/10/16/20`), pawn structure (`@20/40/final`), rook activity, mobility, recapture rates, and exact legal termination reconstruction.
2. **Nested OOF Zobrist Encodings (`46` features):** Smoothed target encodings and book depth over full-position hashes (plies `2..20`) and pawn-structure hashes (plies `10..40`).
3. **Multi-View Sparse TF-IDF v1 / v2 / ply-4+ (`2.08M` n-grams, `127M` nnz):** SAN/UCI full, ply-tagged moves, openings, mid/endgames, captures/checks, coordinate-invariant tactical rhythm (`Nx+`, `OO`), an opening-free `noop` view, and an **11-bin HL-Gauss distributional Ridge median** (`164.23` standalone Ridge).
4. **MaiaV2-Base & MaiaV2-Synth ResNet-SE (5-fold each):** Elo-conditioned 2D board policy+value networks trained strictly on `train.csv` over `10` Elo buckets (`850..1750`), producing exact Bayesian posterior Elo curves, move entropy, value sharpness, and per-ply sequence channels.
5. **Domain-Gated GBDT Suites (`v2` & `v3`) + Depth-3 Lookahead:** LightGBM (`L1` & `Huber`), XGBoost (`L1`), and CatBoost (`MAE` & `Huber`), split into **Unified**, **Human-specialist** (`857` features), and **Synth-specialist** (`690` opening-free features).
6. **FiLM-Conditioned Distributional Sequence Nets (`ConvBiGRU v2` & `Pre-LN Transformer v2`):** Trained on Apple Silicon MPS with `30` per-ply channels (`14` bitboard/qsearch + `8` MaiaV2 + `8` MaiaV2-Synth) + `824` tabular features, `p_synth` FiLM gating, and a **101-bin HL-Gauss loss** so inference extracts the exact **conditional median** (L1-optimal for Uniform `[800, 1800]`).

### 4. Validation & Live Leaderboard Progression

| Stage | Model / Ensemble | OOF HU Pair | OOF SY Pair | OOF ALL Pair | **Kaggle Public LB** |
|---|---|---:|---:|---:|---:|
| Baseline | Constant median (`W=1302, B=1301`) | `246.31` | `253.07` | `246.90` | — |
| Linear | TF-IDF v2 Ridge (`2.08M` n-grams) | `155.90`* | `251.59`* | `164.23`* | — |
| Neural | NGConv v2 (`101`-bin dir) | `137.34` | `256.51` | `147.72` | — |
| **Ckpt 1** | `CatBoost-MAE v1` | `135.59`† | `242.59`† | `144.91` | **`135.87053`** |
| **Ckpt 2** | `+ GBDT v2 + NGConv v2 + MetaLGB` | `125.47` | `222.07` | `133.88` | **`123.25390`** |
| **Ckpt 3** | `+ 5-fold ConvBiGRU v2` | `124.25` | `221.08` | `132.68` | **`120.88534`** |
| Ckpt 4 | `+ GBDT v3 (TF-IDF v2 + interactions)` | `123.80` | `221.02` | `132.26` | — |
| **Final (1/1 selected)** | **`L3 Super-Ensemble (+ Transformer v2)`** | **`123.47`** | **`221.03`** | **`131.97`** | **`120.56667`** |

*\*`avg_elo` MAE. †Evaluated on `domain_v2` cohorts for apples-to-apples comparison (Ckpt 1 logged `138.49` on `domain_v1` at submission time).*

Top-5 snapshot on the Kaggle Public Leaderboard at final submission (`2026-12-23`):
**1. `Sriram@badger` (`120.56667`)** · 2. `Saurav_2748` (`138.31239`) · 3. `Abhinav Tapaswi` (`139.89622`) · 4. `Yash Mehrotra` (`145.72059`) · 5. `vinit-kmr` (`145.82868`).

![Model progression](task1/figures/fig4_model_progression.png)

![Diagnostics & feature importance](task1/figures/fig5_residuals_and_importance.png)

*(Across `[900, 1700]` on Human games, median residual error stays within `±1–4` Elo of zero — confirming tight L1 calibration.)*

---

## Task 2 — Chess Bot (Bonus)

Full write-up and benchmarks live in [`task2/README.md`](task2/README.md). In short:
- **Pure-Python 64-bit bitboard engine** with exact magic slider lookups, incremental Zobrist/pawn-Zobrist/tapered-PeSTO updates, and `O(1)` cross-call repetition tracking.
- **PVS alpha-beta search** with aspiration windows, `262,144`-entry ephemeral TT (allocated empty at runtime), qsearch with SEE + delta pruning, improving-aware RFP, razoring, NMP with verification, IIR, LMP, LMR, killers, countermove, history heuristic + history malus, and adaptive time management (`0.72 s` budget under `1.0 s` limit).
- **Zero external weights or disallowed imports** (`python-chess` only at runtime; `38.8 ms` import, `351.1 ms` warm-up, `90 KB` total unzipped).
- **Sparring results (`90` games, `0` faults, max `759 ms`):** `12/12` vs Random, Greedy, Minimax-2, Minimax-3, SF Skill-0, and SF Elo 1500; **`5.0/6` vs SF Elo 2200**.

---

## Honest Notes on What Didn't Work
- **Sample-weight bug in `domain_v2` (caught & fixed):** Normalizing weights to sum to `1.0` tripped LightGBM's leaf-hessian floor and returned constant `0.5`; rescaling by `N` jumped style-only AUC from `0.500` to **`0.98668`**.
- **Isotonic L2 post-calibration:** Hurt OOF MAE by **`+1.22` Elo** (`131.97 → 133.18`) because it targets the conditional mean under Uniform `[800, 1800]` bounds rather than the median.
- **2D Board-Snapshot ResNet (`snap_cnn`):** Plateaued at `182.61` on fold 0 epoch 2 — dropped early.
- **Texel tuning on `train.csv` for Task 2:** Lowered outcome MSE (`0.21933 → 0.21745`), but human outcome noise warped tactical terms and lost `3.5/16` against default PeSTO — retained default PeSTO.

---

## Reproducing Locally

```bash
# Task 1 — place train.csv, test.csv, sample_submission.csv in task1/data/
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r task1/requirements.txt

# Run modular training pipeline (01 -> 09)
python task1/src/01_clean_and_extract.py
python task1/src/02_maia_base.py
python task1/src/03_maia_synth.py
python task1/src/04a_domain_v1.py
python task1/src/04b_domain_v2.py
python task1/src/05a_tfidf_p4_rhythm.py
python task1/src/05b_tfidf_v2.py
python task1/src/06_lookahead_d3.py
python task1/src/07a_train_gbdt_v2.py --domain_tag domain_v2 --maia_tags maia2,maia2_syn --extra_tags la_d3_syn,tfidf_p4 --tag gbdt_v2 --syn_test_frac 0.43
python task1/src/07b_train_gbdt_v3.py
python task1/src/08_train_seq_v2.py --arch bigru --epochs 6 --domain_tag domain_v2 --tag bigru_v2
python task1/src/08_train_seq_v2.py --arch transformer --epochs 6 --domain_tag domain_v2 --tag transformer_v2
python task1/src/09_final_stack.py

# Task 2 — quick sanity check
pip install -r task2/requirements.txt
python task2/bot.py
```

*Repository note: Kept **private** until the December 23, 2026 11:59:59 PM IST deadline per Square One rules, then switched to public for evaluation.*

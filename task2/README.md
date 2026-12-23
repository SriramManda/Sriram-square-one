# Square One — Task 2: Chess Bot

**Candidate:** Manda Sriram (`260122035`) · Chemical Science and Technology, IIT Guwahati  
**Interface:** `get_move(fen: str) -> str` (lowercase UCI, verified against `python-chess`)

## Design Overview

A self-contained pure-Python bitboard alpha-beta engine built to maximize tactical depth and positional accuracy inside a strict `1 CPU core / 2 GB RAM / 1.0 s per move` offline sandbox. No weights file is required — total submission size is under `100 KB` (limit: `50 MB`).

### Board Representation & Move Generation
- 64-bit integer bitboards per piece type and side (`pbb[13]`, `occ[2]`) with incremental `make_move` / `unmake_move`.
- Exact collision-free Python-integer magic lookups for file, diagonal, and anti-diagonal sliders; direct 6-bit inner-rank lookup for ranks.
- Incremental Zobrist hash (full position + pawn-only hash), tapered MG/EG scores, game phase, and king squares.
- Exact `O(1)` repetition tracking across consecutive `get_move(fen)` calls via fast bitboard continuation matching (zero expensive nested `python-chess` move generation per turn).

### Search
- Iterative deepening Principal Variation Search (PVS) with aspiration windows.
- `262,144`-entry ephemeral transposition table (allocated empty at runtime, zero shipped lookup tables) storing score, depth, bound flag, best move, age, and cached `static_eval`.
- Quiescence search with TT probing, SEE pruning, and delta pruning.
- Pruning & reductions: mate-distance pruning, check extension, improving-aware Reverse Futility Pruning, razoring, dynamic Null Move Pruning with high-depth verification search, Internal Iterative Reduction, Late Move Pruning, futility pruning, and LMR adjusted by PV status and history score.
- Move ordering: TT move → MVV-LVA + SEE (positive/neutral/negative capture separation) → promotions → killers → countermove → history heuristic with **history malus** (penalizing quiet moves that failed to cut off).
- Adaptive time management (`_MOVE_BUDGET = 0.72 s`, time check every `512` nodes): stops early on stable PVs (`0.42×`) and digs deeper on score drops (`0.62×`).

### Evaluation
- Tapered MG/EG PeSTO piece-square tables blended smoothly by material phase (`0..24`).
- Pawn-Zobrist cached pawn structure (isolated, doubled, connected, passed pawns by rank).
- Protected passed pawns, rook behind passed pawn, king-proximity passer scaling in endgames, bishop pair, rook open/semi-open files & 7th rank, knight outposts, safe piece mobility, king pawn shield + open files near king + quadratic king-attack danger table, lone-king mop-up, opposite-colored bishop drawish scaling, and 50-move draw dampening past halfmove `40`.
- **Experiment note (rejected):** Texel-style logistic tuning on `185,083` quiet positions from `train.csv` (`avg_elo >= 1450`) lowered outcome MSE (`0.21933 → 0.21745`), but human game-outcome noise drifted key terms (e.g., rook-on-7th MG turned negative) and lost `3.5/16` (`W=0 D=7 L=9`) against default PeSTO in head-to-head play. Default PeSTO was retained.

## Verification & Benchmarks

Verified on Apple Silicon (`python 3.11`, single CPU core, `bot_time = 0.72 s`):
- **Import time:** `37.1 ms` without NumPy (`92.2 ms` with eager NumPy import; limit `20 s`) · **Warm-up move:** `326.4 ms` (limit `10 s`)
- **Perft (6 standard positions):** `518,468` nodes in `2.24 s` (`231,396 nps`), exact match on every case
- **Consistency:** `10` random games (`70` plies each) verified against `python-chess` for exact legal moves, Zobrist, pawn Zobrist, MG/EG, phase, castling, en passant, and mirror evaluation symmetry (`<= 1 cp` floor rounding)
- **A/B vs earlier search baseline:** `10.0/16` (`W=8 D=4 L=4`, `avg_d = 5.96` vs `5.63`)

| Opponent (sparring only) | Score | W / D / L | Max move time |
|---|---:|---:|---:|
| Random | `12.0 / 12` | `12 / 0 / 0` | `734 ms` |
| Greedy | `12.0 / 12` | `12 / 0 / 0` | `742 ms` |
| Minimax-2 | `12.0 / 12` | `12 / 0 / 0` | `747 ms` |
| Minimax-3 | `12.0 / 12` | `12 / 0 / 0` | `751 ms` |
| Stockfish Skill-0 (50 ms) | `12.0 / 12` | `12 / 0 / 0` | `743 ms` |
| Stockfish Elo 1500 (50 ms) | `12.0 / 12` | `12 / 0 / 0` | `743 ms` |
| Stockfish Elo 2200 (50 ms) | `5.0 / 6` | `4 / 2 / 0` | `747 ms` |
| Stockfish Elo 2400 (50 ms) | `0.5 / 6` | `0 / 1 / 5` | `742 ms` |
| Stockfish Elo 2600 (50 ms) | `1.0 / 6` | `1 / 0 / 5` | `759 ms` |

Across all `90` benchmark games, worst-case latency was **`759 ms`** with **0 faults and 0 timeouts**.

## Compliance & Sources
- **Runtime dependencies:** `python-chess` only (approved sandbox package; `numpy` is not required at runtime without a weights file).
- **No disallowed resources:** No runtime chess engines, no opening books, no endgame tablebases, no precomputed position-keyed lookup tables, no `.pickle` files, no subprocesses, no network access.
- **External references:** Default tapered material and piece-square table constants follow the publicly published PeSTO values (Ronald Friederich / Rofchade). Stockfish was used strictly offline as a sparring benchmark opponent, never at runtime or for training labels.

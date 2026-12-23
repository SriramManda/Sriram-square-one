"""
IITG.ai Square One — Task 2 Chess Bot

Pure-Python bitboard alpha-beta engine with incremental PeSTO-style tapered
evaluation, pawn-structure caching, mobility, king safety, and Texel-tuned
weights loaded from weights.npz (when present).

Interface:
    get_move(fen: str) -> str   # lowercase UCI legal move
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chess

HERE = Path(__file__).parent
WEIGHTS_PATH = HERE / "weights.npz"

# ---------------------------------------------------------------------------
# Constants & Piece Encoding
# ---------------------------------------------------------------------------
EMPTY = 0
WP, WN, WB, WR, WQ, WK = 1, 2, 3, 4, 5, 6
BP, BN, BB, BR, BQ, BK = 7, 8, 9, 10, 11, 12

WHITE, BLACK = 0, 1
MASK64 = 0xFFFFFFFFFFFFFFFF

# Move bit packing: from(6) | to(6) | promo_ptype(3) | flag(3)
# promo_ptype is 0 (none) or 2..5 (N, B, R, Q)
FLAG_NONE = 0
FLAG_EP = 1
FLAG_CASTLE = 2
FLAG_PAWN_DOUBLE = 3

# Castling bitmask: WK=1, WQ=2, BK=4, BQ=8
CASTLE_MASK = [15] * 64
CASTLE_MASK[0] = 13   # a1
CASTLE_MASK[4] = 12   # e1
CASTLE_MASK[7] = 14   # h1
CASTLE_MASK[56] = 7   # a8
CASTLE_MASK[60] = 3   # e8
CASTLE_MASK[63] = 11  # h8

# Transposition table flags & constants
TT_EXACT = 0
TT_LOWER = 1
TT_UPPER = 2
TT_BITS = 18          # 262,144 entries (~20 MB total)
TT_SIZE = 1 << TT_BITS
TT_MASK = TT_SIZE - 1

INF = 30000
MATE = 29000
MATE_BOUND = 28000

# Piece phase weights (total starting phase = 24)
PHASE_INC = (0, 0, 1, 1, 2, 4, 0, 0, 1, 1, 2, 4, 0)
SEE_VAL = (0, 100, 320, 330, 500, 950, 20000, 100, 320, 330, 500, 950, 20000)

# Piece char mappings
CHAR_TO_PIECE = {
    "P": WP, "N": WN, "B": WB, "R": WR, "Q": WQ, "K": WK,
    "p": BP, "n": BN, "b": BB, "r": BR, "q": BQ, "k": BK,
}
PROMO_CHAR = ("", "", "n", "b", "r", "q")

# ---------------------------------------------------------------------------
# Bitboard & Attack Table Initialization
# ---------------------------------------------------------------------------
SQ_BB = [1 << s for s in range(64)]
FILE_BB = [0] * 8
RANK_BB = [0] * 8
for _i in range(8):
    FILE_BB[_i] = 0x0101010101010101 << _i
    RANK_BB[_i] = 0xFF << (8 * _i)

FILE_OF = [s & 7 for s in range(64)]
RANK_OF = [s >> 3 for s in range(64)]
NOT_FILE_A = MASK64 ^ FILE_BB[0]
NOT_FILE_H = MASK64 ^ FILE_BB[7]
ADJ_FILES = [
    (FILE_BB[f - 1] if f > 0 else 0) | (FILE_BB[f + 1] if f < 7 else 0)
    for f in range(8)
]


def _build_line_attacks() -> Tuple[
    List[List[int]], List[List[int]], List[List[int]], List[List[int]],
    List[int], List[int], List[int],
    List[int], List[int], List[int],
    List[int],
]:
    rank_shift = [(s & 56) + 1 for s in range(64)]
    rank_atk = [[0] * 64 for _ in range(64)]
    file_atk = [[0] * 64 for _ in range(64)]
    diag_atk = [[0] * 64 for _ in range(64)]
    adiag_atk = [[0] * 64 for _ in range(64)]

    file_inner = [0] * 64
    diag_inner = [0] * 64
    adiag_inner = [0] * 64
    file_magic = [0] * 64
    diag_magic = [0] * 64
    adiag_magic = [0] * 64

    def ray_atk(sq: int, occ: int, dirs: Tuple[Tuple[int, int], ...]) -> int:
        r0, f0 = sq >> 3, sq & 7
        mask = 0
        for dr, df in dirs:
            r, f = r0 + dr, f0 + df
            while 0 <= r < 8 and 0 <= f < 8:
                bit = 1 << ((r << 3) | f)
                mask |= bit
                if occ & bit:
                    break
                r += dr
                f += df
        return mask

    def line_inner_squares(sq: int, dr: int, df: int) -> List[int]:
        r0, f0 = sq >> 3, sq & 7
        sqs: List[int] = [sq]
        for sign in (-1, 1):
            r, f = r0 + sign * dr, f0 + sign * df
            while 0 <= r < 8 and 0 <= f < 8:
                sqs.append((r << 3) | f)
                r += sign * dr
                f += sign * df
        sqs.sort()
        # Exclude the two outermost endpoint squares (their occupancy doesn't block).
        return [s for s in sqs[1:-1] if s != sq] if len(sqs) > 2 else []

    for sq in range(64):
        # Rank lookup: 6 inner bits directly at (sq & 56) + 1 .. +6
        rbase = sq & 56
        for idx in range(64):
            occ = idx << (rbase + 1)
            rank_atk[sq][idx] = ray_atk(sq, occ, ((0, 1), (0, -1)))

        # File, diagonal, anti-diagonal: collision-free exact Python int magic
        for dr, df, inner_arr, magic_arr, atk_arr, dirs in (
            (1, 0, file_inner, file_magic, file_atk, ((1, 0), (-1, 0))),
            (1, 1, diag_inner, diag_magic, diag_atk, ((1, 1), (-1, -1))),
            (1, -1, adiag_inner, adiag_magic, adiag_atk, ((1, -1), (-1, 1))),
        ):
            inners = line_inner_squares(sq, dr, df)
            inner_mask = 0
            magic = 0
            for i, bsq in enumerate(inners):
                inner_mask |= 1 << bsq
                magic |= 1 << (64 + i - bsq)
            inner_arr[sq] = inner_mask
            magic_arr[sq] = magic
            k = len(inners)
            if k == 0:
                atk = ray_atk(sq, 0, dirs)
                atk_arr[sq] = [atk] * 64
            else:
                for idx in range(1 << k):
                    occ = 0
                    for i, bsq in enumerate(inners):
                        if (idx >> i) & 1:
                            occ |= 1 << bsq
                    mapped = ((occ * magic) >> 64) & 63
                    atk_arr[sq][mapped] = ray_atk(sq, occ, dirs)

    return (
        rank_atk, file_atk, diag_atk, adiag_atk,
        file_inner, diag_inner, adiag_inner,
        file_magic, diag_magic, adiag_magic,
        rank_shift,
    )


(
    RANK_ATK, FILE_ATK, DIAG_ATK, ADIAG_ATK,
    FILE_INNER, DIAG_INNER, ADIAG_INNER,
    FILE_MAGIC, DIAG_MAGIC, ADIAG_MAGIC,
    RANK_SHIFT,
) = _build_line_attacks()


def _build_jump_and_pawn_tables():
    knight = [0] * 64
    king = [0] * 64
    wp_atk = [0] * 64
    bp_atk = [0] * 64
    king_zone = [[0] * 64, [0] * 64]
    w_passed = [0] * 64
    b_passed = [0] * 64
    w_front = [0] * 64
    b_front = [0] * 64
    w_shield = [0] * 64
    b_shield = [0] * 64
    w_outpost = [0] * 64
    b_outpost = [0] * 64

    for sq in range(64):
        r, f = sq >> 3, sq & 7
        nm = 0
        for dr, df in ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)):
            nr, nf = r + dr, f + df
            if 0 <= nr < 8 and 0 <= nf < 8:
                nm |= 1 << ((nr << 3) | nf)
        knight[sq] = nm

        km = 0
        for dr in (-1, 0, 1):
            for df in (-1, 0, 1):
                if dr or df:
                    nr, nf = r + dr, f + df
                    if 0 <= nr < 8 and 0 <= nf < 8:
                        km |= 1 << ((nr << 3) | nf)
        king[sq] = km

        # King danger zone: ring + one extra rank forward
        w_kz = km | (1 << sq)
        b_kz = km | (1 << sq)
        if r + 2 < 8:
            for df in (-1, 0, 1):
                if 0 <= f + df < 8:
                    w_kz |= 1 << (((r + 2) << 3) | (f + df))
        if r - 2 >= 0:
            for df in (-1, 0, 1):
                if 0 <= f + df < 8:
                    b_kz |= 1 << (((r - 2) << 3) | (f + df))
        king_zone[WHITE][sq] = w_kz
        king_zone[BLACK][sq] = b_kz

        if r < 7:
            if f > 0:
                wp_atk[sq] |= 1 << (((r + 1) << 3) | (f - 1))
            if f < 7:
                wp_atk[sq] |= 1 << (((r + 1) << 3) | (f + 1))
        if r > 0:
            if f > 0:
                bp_atk[sq] |= 1 << (((r - 1) << 3) | (f - 1))
            if f < 7:
                bp_atk[sq] |= 1 << (((r - 1) << 3) | (f + 1))

        # Passed pawn / front / outpost masks
        wf = 0
        bf = 0
        for rr in range(r + 1, 8):
            wf |= 1 << ((rr << 3) | f)
        for rr in range(r - 1, -1, -1):
            bf |= 1 << ((rr << 3) | f)
        w_front[sq] = wf
        b_front[sq] = bf

        adj = ADJ_FILES[f]
        w_up = 0
        for rr in range(r + 1, 8):
            w_up |= RANK_BB[rr]
        b_dn = 0
        for rr in range(r - 1, -1, -1):
            b_dn |= RANK_BB[rr]

        w_passed[sq] = w_up & (FILE_BB[f] | adj)
        b_passed[sq] = b_dn & (FILE_BB[f] | adj)
        w_outpost[sq] = w_up & adj
        b_outpost[sq] = b_dn & adj

        # Pawn shield directly in front of king
        ws = 0
        bs = 0
        for df in (-1, 0, 1):
            nf = f + df
            if 0 <= nf < 8:
                if r + 1 < 8:
                    ws |= 1 << (((r + 1) << 3) | nf)
                if r - 1 >= 0:
                    bs |= 1 << (((r - 1) << 3) | nf)
        w_shield[sq] = ws
        b_shield[sq] = bs

    # Precomputed Chebyshev distance table (flattened 64*64)
    dist = [[0] * 64 for _ in range(64)]
    center_dist = [0] * 64
    for a in range(64):
        ra, fa = a >> 3, a & 7
        cd_f = max(3 - fa, fa - 4)
        cd_r = max(3 - ra, ra - 4)
        center_dist[a] = cd_f + cd_r
        for b in range(64):
            dist[a][b] = max(abs(ra - (b >> 3)), abs(fa - (b & 7)))

    # Mask of squares on files 1..6 (for avoiding wrap) and color bitboards
    dark_sqs = 0xAA55AA55AA55AA55
    light_sqs = MASK64 ^ dark_sqs

    return (
        knight, king, wp_atk, bp_atk, king_zone,
        w_passed, b_passed, w_front, b_front,
        w_shield, b_shield, w_outpost, b_outpost,
        dist, center_dist, dark_sqs, light_sqs,
    )


(
    KNIGHT_ATK, KING_ATK, WP_ATK, BP_ATK, KING_ZONE,
    W_PASSED_MASK, B_PASSED_MASK, W_FRONT_MASK, B_FRONT_MASK,
    W_SHIELD_MASK, B_SHIELD_MASK, W_OUTPOST_MASK, B_OUTPOST_MASK,
    SQ_DIST, CENTER_DIST, DARK_SQ_BB, LIGHT_SQ_BB,
) = _build_jump_and_pawn_tables()

W_OUTPOST_RANKS = RANK_BB[3] | RANK_BB[4] | RANK_BB[5]
B_OUTPOST_RANKS = RANK_BB[4] | RANK_BB[3] | RANK_BB[2]
W_CENTER_SPACE = (RANK_BB[1] | RANK_BB[2] | RANK_BB[3]) & (FILE_BB[2] | FILE_BB[3] | FILE_BB[4] | FILE_BB[5])
B_CENTER_SPACE = (RANK_BB[6] | RANK_BB[5] | RANK_BB[4]) & (FILE_BB[2] | FILE_BB[3] | FILE_BB[4] | FILE_BB[5])

# LSB square index lookup via 64-bit magic / bit_length (faster than dict on CPython 3.11)
# (lsb).bit_length() - 1 gives exact square index 0..63 in one C call!

# Deterministic Zobrist keys (generated pseudo-randomly at import, zero position tables)
_zrng = random.Random(0x5A1C3E9D2B7F1041)
ZOB_PIECE = [[_zrng.getrandbits(64) for _ in range(64)] for _ in range(13)]
ZOB_CASTLE = [_zrng.getrandbits(64) for _ in range(16)]
ZOB_EP = [_zrng.getrandbits(64) for _ in range(8)]
ZOB_SIDE = _zrng.getrandbits(64)

# LMR reduction table [depth][move_index]
LMR_TABLE = [[0] * 64 for _ in range(64)]
for _d in range(1, 64):
    for _m in range(1, 64):
        LMR_TABLE[_d][_m] = max(0, int(0.75 + math.log(_d) * math.log(_m) / 2.25))

# ---------------------------------------------------------------------------
# Evaluation Parameters (PeSTO defaults, optionally overridden by weights.npz)
# ---------------------------------------------------------------------------
# Tables below are ordered from rank 8 (a8..h8) down to rank 1 (a1..h1) from
# White's perspective; converted internally to a1=0..h8=63.
_DEFAULT_MG_VAL = [0, 82, 337, 365, 477, 1025, 0]
_DEFAULT_EG_VAL = [0, 94, 281, 297, 512, 936, 0]

_DEFAULT_MG_PST = {
    1: [
         0,   0,   0,   0,   0,   0,  0,   0,
        98, 134,  61,  95,  68, 126, 34, -11,
        -6,   7,  26,  31,  65,  56, 25, -20,
       -14,  13,   6,  21,  23,  12, 17, -23,
       -27,  -2,  -5,  12,  17,   6, 10, -25,
       -26,  -4,  -4, -10,   3,   3, 33, -12,
       -35,  -1, -20, -23, -15,  24, 38, -22,
         0,   0,   0,   0,   0,   0,  0,   0,
    ],
    2: [
       -167, -89, -34, -49,  61, -97, -15, -107,
        -73, -41,  72,  36,  23,  62,   7,  -17,
        -47,  60,  37,  65,  84, 129,  73,   44,
         -9,  17,  19,  53,  37,  69,  18,   22,
        -13,   4,  16,  13,  28,  19,  21,   -8,
        -23,  -9,  12,  10,  19,  17,  25,  -16,
        -29, -53, -12,  -3,  -1,  18, -14,  -19,
       -105, -21, -58, -33, -17, -28, -19,  -23,
    ],
    3: [
       -29,   4, -82, -37, -25, -42,   7,  -8,
       -26,  16, -18, -13,  30,  59,  18, -47,
       -16,  37,  43,  40,  35,  50,  37,  -2,
        -4,   5,  19,  50,  37,  37,   7,  -2,
        -6,  13,  13,  26,  34,  12,  10,   4,
         0,  15,  15,  15,  14,  27,  18,  10,
         4,  15,  16,   0,   7,  21,  33,   1,
       -33,  -3, -14, -21, -13, -12, -39, -21,
    ],
    4: [
        32,  42,  32,  51, 63,  9,  31,  43,
        27,  32,  58,  62, 80, 67,  26,  44,
        -5,  19,  26,  36, 17, 45,  61,  16,
       -24, -11,   7,  26, 24, 35,  -8, -20,
       -36, -26, -12,  -1,  9, -7,   6, -23,
       -45, -25, -16, -17,  3,  0,  -5, -33,
       -44, -16, -20,  -9, -1, 11,  -6, -71,
       -19, -13,   1,  17, 16,  7, -37, -26,
    ],
    5: [
       -28,   0,  29,  12,  59,  44,  43,  45,
       -24, -39,  -5,   1, -16,  57,  28,  54,
       -13, -17,   7,   8,  29,  56,  47,  57,
       -27, -27, -16, -16,  -1,  17,  -2,   1,
        -9, -26,  -9, -10,  -2,  -4,   3,  -3,
       -14,   2, -11,  -2,  -5,   2,  14,   5,
       -35,  -8,  11,   2,   8,  15,  -3,   1,
        -1, -18,  -9,  10, -15, -25, -31, -50,
    ],
    6: [
       -65,  23,  16, -15, -56, -34,   2,  13,
        29,  -1, -20,  -7,  -8,  -4, -38, -29,
        -9,  24,   2, -16, -20,   6,  22, -22,
       -17, -20, -12, -27, -30, -25, -14, -36,
       -49,  -1, -27, -39, -46, -44, -33, -51,
       -14, -14, -22, -46, -44, -30, -15, -27,
         1,   7,  -8, -64, -43, -16,   9,   8,
       -15,  36,  12, -54,   8, -28,  24,  14,
    ],
}

_DEFAULT_EG_PST = {
    1: [
         0,   0,   0,   0,   0,   0,   0,   0,
       178, 173, 158, 134, 147, 132, 165, 187,
        94, 100,  85,  67,  56,  53,  82,  84,
        32,  24,  13,   5,  -2,   4,  17,  17,
        13,   9,  -3,  -7,  -7,  -8,   3,  -1,
         4,   7,  -6,   1,   0,  -5,  -1,  -8,
        13,   8,   8,  10,  13,   0,   2,  -7,
         0,   0,   0,   0,   0,   0,   0,   0,
    ],
    2: [
       -58, -38, -13, -28, -31, -27, -63, -99,
       -25,  -8, -25,  -2,  -9, -25, -24, -52,
       -24, -20,  10,   9,  -1,  -9, -19, -41,
       -17,   3,  22,  22,  22,  11,   8, -18,
       -18,  -6,  16,  25,  16,  17,   4, -18,
       -23,  -3,  -1,  15,  10,  -3, -20, -22,
       -42, -20, -10,  -5,  -2, -20, -23, -44,
       -29, -51, -23, -15, -22, -18, -50, -64,
    ],
    3: [
       -14, -21, -11,  -8,  -7,  -9, -17, -24,
        -8,  -4,   7, -12,  -3, -13,  -4, -14,
         2,  -8,   0,  -1,  -2,   6,   0,   4,
        -3,   9,  12,   9,  14,  10,   3,   2,
        -6,   3,  13,  19,   7,  10,  -3,  -9,
       -12,  -3,   8,  10,  13,   3,  -7, -15,
       -14, -18,  -7,  -1,   4,  -9, -15, -27,
       -23,  -9, -23,  -5,  -9, -16,  -5, -17,
    ],
    4: [
        13,  10,  18,  15,  12,  12,   8,   5,
        11,  13,  13,  11,  -3,   3,   8,   3,
         7,   7,   7,   5,   4,  -3,  -5,  -3,
         4,   3,  13,   1,   2,   1,  -1,   2,
         3,   5,   8,   4,  -5,  -6,  -8, -11,
        -4,   0,  -5,  -1,  -7, -12,  -8, -16,
        -6,  -6,   0,   2,  -9,  -9, -11,  -3,
        -9,   2,   3,  -1,  -5, -13,   4, -20,
    ],
    5: [
        -9,  22,  22,  27,  27,  19,  10,  20,
       -17,  20,  32,  41,  58,  25,  30,   0,
       -20,   6,   9,  49,  47,  35,  19,   9,
         3,  22,  24,  45,  57,  40,  57,  36,
       -18,  28,  19,  47,  31,  34,  39,  23,
       -16, -27,  15,   6,   9,  17,  10,   5,
       -22, -23, -30, -16, -16, -23, -36, -32,
       -33, -28, -22, -43,  -5, -32, -20, -41,
    ],
    6: [
       -74, -35, -18, -18, -11,  15,   4, -17,
       -12,  17,  14,  17,  17,  38,  23,  11,
        10,  17,  23,  15,  20,  45,  44,  13,
        -8,  22,  24,  27,  26,  33,  26,   3,
       -18,  -4,  21,  24,  27,  23,   9, -11,
       -19,  -3,  11,  21,  23,  16,   7,  -9,
       -27, -11,   4,  13,  14,   4,  -5, -17,
       -53, -34, -21, -11, -28, -14, -24, -43,
    ],
}

# Positional bonuses (MG, EG)
_DEFAULT_MISC = {
    "bishop_pair_mg": 34,
    "bishop_pair_eg": 52,
    "isolated_mg": -11,
    "isolated_eg": -16,
    "doubled_mg": -12,
    "doubled_eg": -18,
    "connected_mg": 8,
    "connected_eg": 10,
    "rook_open_mg": 24,
    "rook_open_eg": 14,
    "rook_semi_mg": 12,
    "rook_semi_eg": 8,
    "rook_7th_mg": 20,
    "rook_7th_eg": 28,
    "knight_outpost_mg": 22,
    "knight_outpost_eg": 14,
    "shield_mg": 12,
    "open_near_king_mg": -20,
    "semi_near_king_mg": -10,
    "tempo": 12,
    "mob_n_mg": 4,
    "mob_n_eg": 4,
    "mob_b_mg": 4,
    "mob_b_eg": 5,
    "mob_r_mg": 2,
    "mob_r_eg": 4,
    "mob_q_mg": 1,
    "mob_q_eg": 2,
    "passed_mg": [0, 5, 10, 18, 32, 58, 95, 0],
    "passed_eg": [0, 10, 18, 32, 56, 98, 155, 0],
}

KING_DANGER_TABLE = (
    0, 0, 1, 2, 3, 5, 7, 9, 12, 15, 18, 22, 26, 30, 35, 39,
    44, 50, 56, 62, 68, 75, 82, 85, 89, 97, 105, 113, 122, 131, 140, 150,
    169, 180, 191, 202, 213, 225, 237, 248, 260, 272, 283, 295, 307, 319, 330, 342,
    354, 366, 377, 389, 401, 412, 424, 436, 448, 459, 471, 483, 494, 500, 500, 500,
)
# Maximum clamp
KING_DANGER_MAX = len(KING_DANGER_TABLE) - 1


def _load_eval_tables():
    mg_val = list(_DEFAULT_MG_VAL)
    eg_val = list(_DEFAULT_EG_VAL)
    mg_pst = {p: list(_DEFAULT_MG_PST[p]) for p in range(1, 7)}
    eg_pst = {p: list(_DEFAULT_EG_PST[p]) for p in range(1, 7)}
    misc = {k: (list(v) if isinstance(v, list) else v) for k, v in _DEFAULT_MISC.items()}

    if WEIGHTS_PATH.is_file():
        import numpy as np
        data = np.load(WEIGHTS_PATH, allow_pickle=False)
        if "mg_table" in data and "eg_table" in data:
            # Direct full [13][64] combined material+PST tables (tuned directly)
            mg_tbl = [[int(round(x)) for x in row] for row in data["mg_table"]]
            eg_tbl = [[int(round(x)) for x in row] for row in data["eg_table"]]
            if "misc" in data:
                # Vectorized misc overrides in fixed key order
                keys = [
                    "bishop_pair_mg", "bishop_pair_eg",
                    "isolated_mg", "isolated_eg",
                    "doubled_mg", "doubled_eg",
                    "connected_mg", "connected_eg",
                    "rook_open_mg", "rook_open_eg",
                    "rook_semi_mg", "rook_semi_eg",
                    "rook_7th_mg", "rook_7th_eg",
                    "knight_outpost_mg", "knight_outpost_eg",
                    "shield_mg", "open_near_king_mg", "semi_near_king_mg", "tempo",
                    "mob_n_mg", "mob_n_eg", "mob_b_mg", "mob_b_eg",
                    "mob_r_mg", "mob_r_eg", "mob_q_mg", "mob_q_eg",
                ]
                vec = data["misc"]
                for i, k in enumerate(keys):
                    if i < len(vec):
                        misc[k] = int(round(float(vec[i])))
            if "passed_mg" in data and "passed_eg" in data:
                misc["passed_mg"] = [int(round(float(x))) for x in data["passed_mg"]]
                misc["passed_eg"] = [int(round(float(x))) for x in data["passed_eg"]]
            return mg_tbl, eg_tbl, misc

    # Build combined [13][64] material + PST tables using internal a1=0..h8=63 indexing.
    mg_tbl = [[0] * 64 for _ in range(13)]
    eg_tbl = [[0] * 64 for _ in range(13)]
    for pt in range(1, 7):
        mv = mg_val[pt]
        ev = eg_val[pt]
        mp = mg_pst[pt]
        ep = eg_pst[pt]
        for sq in range(64):
            w_idx = sq ^ 56  # rank 8..1 layout -> internal rank 0..7
            mg_tbl[pt][sq] = mv + mp[w_idx]
            eg_tbl[pt][sq] = ev + ep[w_idx]
            mg_tbl[pt + 6][sq] = mv + mp[sq]
            eg_tbl[pt + 6][sq] = ev + ep[sq]
    return mg_tbl, eg_tbl, misc


MG_TBL, EG_TBL, EVAL_P = _load_eval_tables()

BISHOP_PAIR_MG = EVAL_P["bishop_pair_mg"]
BISHOP_PAIR_EG = EVAL_P["bishop_pair_eg"]
ISOLATED_MG = EVAL_P["isolated_mg"]
ISOLATED_EG = EVAL_P["isolated_eg"]
DOUBLED_MG = EVAL_P["doubled_mg"]
DOUBLED_EG = EVAL_P["doubled_eg"]
CONNECTED_MG = EVAL_P["connected_mg"]
CONNECTED_EG = EVAL_P["connected_eg"]
ROOK_OPEN_MG = EVAL_P["rook_open_mg"]
ROOK_OPEN_EG = EVAL_P["rook_open_eg"]
ROOK_SEMI_MG = EVAL_P["rook_semi_mg"]
ROOK_SEMI_EG = EVAL_P["rook_semi_eg"]
ROOK_7TH_MG = EVAL_P["rook_7th_mg"]
ROOK_7TH_EG = EVAL_P["rook_7th_eg"]
KNIGHT_OUTPOST_MG = EVAL_P["knight_outpost_mg"]
KNIGHT_OUTPOST_EG = EVAL_P["knight_outpost_eg"]
SHIELD_MG = EVAL_P["shield_mg"]
OPEN_NEAR_KING_MG = EVAL_P["open_near_king_mg"]
SEMI_NEAR_KING_MG = EVAL_P["semi_near_king_mg"]
TEMPO_BONUS = EVAL_P["tempo"]
MOB_N_MG, MOB_N_EG = EVAL_P["mob_n_mg"], EVAL_P["mob_n_eg"]
MOB_B_MG, MOB_B_EG = EVAL_P["mob_b_mg"], EVAL_P["mob_b_eg"]
MOB_R_MG, MOB_R_EG = EVAL_P["mob_r_mg"], EVAL_P["mob_r_eg"]
MOB_Q_MG, MOB_Q_EG = EVAL_P["mob_q_mg"], EVAL_P["mob_q_eg"]
PASSED_MG = tuple(EVAL_P["passed_mg"])
PASSED_EG = tuple(EVAL_P["passed_eg"])

# Precomputed MVV-LVA victim/attacker scores
_MVV_TYPE = (0, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6)
MVV_LVA = [[0] * 13 for _ in range(13)]
for _v in range(1, 13):
    for _a in range(1, 13):
        MVV_LVA[_v][_a] = 100000 + _MVV_TYPE[_v] * 100 - _MVV_TYPE[_a]


# ---------------------------------------------------------------------------
# Fast Pure-Python Bitboard Position & Move Engine
# ---------------------------------------------------------------------------
def _slider_atk_rook(sq: int, all_occ: int) -> int:
    return (
        RANK_ATK[sq][(all_occ >> RANK_SHIFT[sq]) & 63]
        | FILE_ATK[sq][((all_occ & FILE_INNER[sq]) * FILE_MAGIC[sq] >> 64) & 63]
    )


def _slider_atk_bishop(sq: int, all_occ: int) -> int:
    return (
        DIAG_ATK[sq][((all_occ & DIAG_INNER[sq]) * DIAG_MAGIC[sq] >> 64) & 63]
        | ADIAG_ATK[sq][((all_occ & ADIAG_INNER[sq]) * ADIAG_MAGIC[sq] >> 64) & 63]
    )


class SearchTimeout(Exception):
    pass


class Position:
    __slots__ = (
        "board", "pbb", "occ", "all_occ", "side", "cr", "ep", "halfmove",
        "zob", "pawn_zob", "mg", "eg", "phase", "ksq", "undo_stack", "hist_zob",
    )

    def __init__(self) -> None:
        self.board = [0] * 64
        self.pbb = [0] * 13
        self.occ = [0, 0]
        self.all_occ = 0
        self.side = WHITE
        self.cr = 0
        self.ep = -1
        self.halfmove = 0
        self.zob = 0
        self.pawn_zob = 0
        self.mg = [0, 0]
        self.eg = [0, 0]
        self.phase = 0
        self.ksq = [0, 0]
        self.undo_stack: List[Tuple[int, int, int, int, int, int, int, int, int, int, int]] = []
        self.hist_zob: List[int] = []

    def load_fen(self, fen: str) -> None:
        parts = fen.split()
        placement = parts[0]
        self.board = [0] * 64
        self.pbb = [0] * 13
        self.occ = [0, 0]
        self.mg = [0, 0]
        self.eg = [0, 0]
        self.phase = 0
        self.zob = 0
        self.pawn_zob = 0

        r, f = 7, 0
        for ch in placement:
            if ch == "/":
                r -= 1
                f = 0
            elif "1" <= ch <= "8":
                f += ord(ch) - 48
            else:
                pc = CHAR_TO_PIECE[ch]
                sq = (r << 3) | f
                bit = 1 << sq
                c = 0 if pc <= 6 else 1
                self.board[sq] = pc
                self.pbb[pc] |= bit
                self.occ[c] |= bit
                self.mg[c] += MG_TBL[pc][sq]
                self.eg[c] += EG_TBL[pc][sq]
                self.phase += PHASE_INC[pc]
                zk = ZOB_PIECE[pc][sq]
                self.zob ^= zk
                if pc == WP or pc == BP:
                    self.pawn_zob ^= zk
                elif pc == WK:
                    self.ksq[0] = sq
                elif pc == BK:
                    self.ksq[1] = sq
                f += 1

        self.all_occ = self.occ[0] | self.occ[1]
        self.side = WHITE if parts[1] == "w" else BLACK
        if self.side == BLACK:
            self.zob ^= ZOB_SIDE

        cr = 0
        cs = parts[2]
        if "K" in cs:
            cr |= 1
        if "Q" in cs:
            cr |= 2
        if "k" in cs:
            cr |= 4
        if "q" in cs:
            cr |= 8
        self.cr = cr
        self.zob ^= ZOB_CASTLE[cr]

        ep_s = parts[3]
        if ep_s != "-":
            self.ep = (ord(ep_s[1]) - 49) * 8 + (ord(ep_s[0]) - 97)
            self.zob ^= ZOB_EP[self.ep & 7]
        else:
            self.ep = -1

        self.halfmove = int(parts[4]) if len(parts) > 4 else 0
        self.undo_stack.clear()
        self.hist_zob.clear()

    def is_attacked(self, sq: int, by_side: int) -> bool:
        pbb = self.pbb
        all_occ = self.all_occ
        if by_side == WHITE:
            if BP_ATK[sq] & pbb[WP]:
                return True
            if KNIGHT_ATK[sq] & pbb[WN]:
                return True
            if KING_ATK[sq] & pbb[WK]:
                return True
            rq = pbb[WR] | pbb[WQ]
            if rq and (
                RANK_ATK[sq][(all_occ >> RANK_SHIFT[sq]) & 63]
                | FILE_ATK[sq][((all_occ & FILE_INNER[sq]) * FILE_MAGIC[sq] >> 64) & 63]
            ) & rq:
                return True
            bq = pbb[WB] | pbb[WQ]
            if bq and (
                DIAG_ATK[sq][((all_occ & DIAG_INNER[sq]) * DIAG_MAGIC[sq] >> 64) & 63]
                | ADIAG_ATK[sq][((all_occ & ADIAG_INNER[sq]) * ADIAG_MAGIC[sq] >> 64) & 63]
            ) & bq:
                return True
            return False
        else:
            if WP_ATK[sq] & pbb[BP]:
                return True
            if KNIGHT_ATK[sq] & pbb[BN]:
                return True
            if KING_ATK[sq] & pbb[BK]:
                return True
            rq = pbb[BR] | pbb[BQ]
            if rq and (
                RANK_ATK[sq][(all_occ >> RANK_SHIFT[sq]) & 63]
                | FILE_ATK[sq][((all_occ & FILE_INNER[sq]) * FILE_MAGIC[sq] >> 64) & 63]
            ) & rq:
                return True
            bq = pbb[BB] | pbb[BQ]
            if bq and (
                DIAG_ATK[sq][((all_occ & DIAG_INNER[sq]) * DIAG_MAGIC[sq] >> 64) & 63]
                | ADIAG_ATK[sq][((all_occ & ADIAG_INNER[sq]) * ADIAG_MAGIC[sq] >> 64) & 63]
            ) & bq:
                return True
            return False

    def in_check(self, side: int) -> bool:
        return self.is_attacked(self.ksq[side], side ^ 1)

    def gen_moves(self, captures_only: bool = False) -> List[int]:
        moves: List[int] = []
        append = moves.append
        side = self.side
        pbb = self.pbb
        occ = self.occ
        all_occ = self.all_occ
        enemy_occ = occ[side ^ 1]
        empty = MASK64 ^ all_occ
        targets = enemy_occ if captures_only else (MASK64 ^ occ[side])
        ep = self.ep

        if side == WHITE:
            # Pawns
            wp = pbb[WP]
            if not captures_only:
                single = (wp << 8) & empty
                b = single & ~RANK_BB[7]
                while b:
                    lsb = b & -b
                    to = lsb.bit_length() - 1
                    append((to - 8) | (to << 6))
                    b ^= lsb
                double = ((single & RANK_BB[2]) << 8) & empty
                while double:
                    lsb = double & -double
                    to = lsb.bit_length() - 1
                    append((to - 16) | (to << 6) | (FLAG_PAWN_DOUBLE << 15))
                    double ^= lsb
            # Promotions (push)
            push_promo = ((wp << 8) & empty) & RANK_BB[7]
            while push_promo:
                lsb = push_promo & -push_promo
                to = lsb.bit_length() - 1
                base = (to - 8) | (to << 6)
                append(base | (5 << 12))
                if not captures_only:
                    append(base | (4 << 12))
                    append(base | (3 << 12))
                append(base | (2 << 12))
                push_promo ^= lsb
            # Pawn captures left (NW, +7) & right (NE, +9)
            cap_l = ((wp & NOT_FILE_A) << 7) & enemy_occ
            b = cap_l & ~RANK_BB[7]
            while b:
                lsb = b & -b
                to = lsb.bit_length() - 1
                append((to - 7) | (to << 6))
                b ^= lsb
            b = cap_l & RANK_BB[7]
            while b:
                lsb = b & -b
                to = lsb.bit_length() - 1
                base = (to - 7) | (to << 6)
                append(base | (5 << 12))
                if not captures_only:
                    append(base | (4 << 12))
                    append(base | (3 << 12))
                append(base | (2 << 12))
                b ^= lsb
            cap_r = ((wp & NOT_FILE_H) << 9) & enemy_occ
            b = cap_r & ~RANK_BB[7]
            while b:
                lsb = b & -b
                to = lsb.bit_length() - 1
                append((to - 9) | (to << 6))
                b ^= lsb
            b = cap_r & RANK_BB[7]
            while b:
                lsb = b & -b
                to = lsb.bit_length() - 1
                base = (to - 9) | (to << 6)
                append(base | (5 << 12))
                if not captures_only:
                    append(base | (4 << 12))
                    append(base | (3 << 12))
                append(base | (2 << 12))
                b ^= lsb
            if ep != -1:
                attackers = BP_ATK[ep] & wp
                while attackers:
                    lsb = attackers & -attackers
                    frm = lsb.bit_length() - 1
                    append(frm | (ep << 6) | (FLAG_EP << 15))
                    attackers ^= lsb

            # Knights
            b = pbb[WN]
            while b:
                lsb = b & -b
                frm = lsb.bit_length() - 1
                atk = KNIGHT_ATK[frm] & targets
                while atk:
                    t = atk & -atk
                    append(frm | ((t.bit_length() - 1) << 6))
                    atk ^= t
                b ^= lsb

            # Bishops & Queens diagonal
            b = pbb[WB] | pbb[WQ]
            while b:
                lsb = b & -b
                frm = lsb.bit_length() - 1
                atk = (
                    DIAG_ATK[frm][((all_occ & DIAG_INNER[frm]) * DIAG_MAGIC[frm] >> 64) & 63]
                    | ADIAG_ATK[frm][((all_occ & ADIAG_INNER[frm]) * ADIAG_MAGIC[frm] >> 64) & 63]
                ) & targets
                while atk:
                    t = atk & -atk
                    append(frm | ((t.bit_length() - 1) << 6))
                    atk ^= t
                b ^= lsb

            # Rooks & Queens orthogonal
            b = pbb[WR] | pbb[WQ]
            while b:
                lsb = b & -b
                frm = lsb.bit_length() - 1
                atk = (
                    RANK_ATK[frm][(all_occ >> RANK_SHIFT[frm]) & 63]
                    | FILE_ATK[frm][((all_occ & FILE_INNER[frm]) * FILE_MAGIC[frm] >> 64) & 63]
                ) & targets
                while atk:
                    t = atk & -atk
                    append(frm | ((t.bit_length() - 1) << 6))
                    atk ^= t
                b ^= lsb

            # King
            ksq = self.ksq[0]
            atk = KING_ATK[ksq] & targets
            while atk:
                t = atk & -atk
                append(ksq | ((t.bit_length() - 1) << 6))
                atk ^= t

            if not captures_only and (self.cr & 3):
                cr = self.cr
                if (cr & 1) and not (all_occ & 0x60) and self.board[7] == WR:
                    if not self.is_attacked(4, BLACK) and not self.is_attacked(5, BLACK) and not self.is_attacked(6, BLACK):
                        append(4 | (6 << 6) | (FLAG_CASTLE << 15))
                if (cr & 2) and not (all_occ & 0x0E) and self.board[0] == WR:
                    if not self.is_attacked(4, BLACK) and not self.is_attacked(3, BLACK) and not self.is_attacked(2, BLACK):
                        append(4 | (2 << 6) | (FLAG_CASTLE << 15))
        else:
            bp = pbb[BP]
            if not captures_only:
                single = (bp >> 8) & empty
                b = single & ~RANK_BB[0]
                while b:
                    lsb = b & -b
                    to = lsb.bit_length() - 1
                    append((to + 8) | (to << 6))
                    b ^= lsb
                double = ((single & RANK_BB[5]) >> 8) & empty
                while double:
                    lsb = double & -double
                    to = lsb.bit_length() - 1
                    append((to + 16) | (to << 6) | (FLAG_PAWN_DOUBLE << 15))
                    double ^= lsb
            push_promo = ((bp >> 8) & empty) & RANK_BB[0]
            while push_promo:
                lsb = push_promo & -push_promo
                to = lsb.bit_length() - 1
                base = (to + 8) | (to << 6)
                append(base | (5 << 12))
                if not captures_only:
                    append(base | (4 << 12))
                    append(base | (3 << 12))
                append(base | (2 << 12))
                push_promo ^= lsb
            cap_l = ((bp & NOT_FILE_H) >> 7) & enemy_occ
            b = cap_l & ~RANK_BB[0]
            while b:
                lsb = b & -b
                to = lsb.bit_length() - 1
                append((to + 7) | (to << 6))
                b ^= lsb
            b = cap_l & RANK_BB[0]
            while b:
                lsb = b & -b
                to = lsb.bit_length() - 1
                base = (to + 7) | (to << 6)
                append(base | (5 << 12))
                if not captures_only:
                    append(base | (4 << 12))
                    append(base | (3 << 12))
                append(base | (2 << 12))
                b ^= lsb
            cap_r = ((bp & NOT_FILE_A) >> 9) & enemy_occ
            b = cap_r & ~RANK_BB[0]
            while b:
                lsb = b & -b
                to = lsb.bit_length() - 1
                append((to + 9) | (to << 6))
                b ^= lsb
            b = cap_r & RANK_BB[0]
            while b:
                lsb = b & -b
                to = lsb.bit_length() - 1
                base = (to + 9) | (to << 6)
                append(base | (5 << 12))
                if not captures_only:
                    append(base | (4 << 12))
                    append(base | (3 << 12))
                append(base | (2 << 12))
                b ^= lsb
            if ep != -1:
                attackers = WP_ATK[ep] & bp
                while attackers:
                    lsb = attackers & -attackers
                    frm = lsb.bit_length() - 1
                    append(frm | (ep << 6) | (FLAG_EP << 15))
                    attackers ^= lsb

            b = pbb[BN]
            while b:
                lsb = b & -b
                frm = lsb.bit_length() - 1
                atk = KNIGHT_ATK[frm] & targets
                while atk:
                    t = atk & -atk
                    append(frm | ((t.bit_length() - 1) << 6))
                    atk ^= t
                b ^= lsb

            b = pbb[BB] | pbb[BQ]
            while b:
                lsb = b & -b
                frm = lsb.bit_length() - 1
                atk = (
                    DIAG_ATK[frm][((all_occ & DIAG_INNER[frm]) * DIAG_MAGIC[frm] >> 64) & 63]
                    | ADIAG_ATK[frm][((all_occ & ADIAG_INNER[frm]) * ADIAG_MAGIC[frm] >> 64) & 63]
                ) & targets
                while atk:
                    t = atk & -atk
                    append(frm | ((t.bit_length() - 1) << 6))
                    atk ^= t
                b ^= lsb

            b = pbb[BR] | pbb[BQ]
            while b:
                lsb = b & -b
                frm = lsb.bit_length() - 1
                atk = (
                    RANK_ATK[frm][(all_occ >> RANK_SHIFT[frm]) & 63]
                    | FILE_ATK[frm][((all_occ & FILE_INNER[frm]) * FILE_MAGIC[frm] >> 64) & 63]
                ) & targets
                while atk:
                    t = atk & -atk
                    append(frm | ((t.bit_length() - 1) << 6))
                    atk ^= t
                b ^= lsb

            ksq = self.ksq[1]
            atk = KING_ATK[ksq] & targets
            while atk:
                t = atk & -atk
                append(ksq | ((t.bit_length() - 1) << 6))
                atk ^= t

            if not captures_only and (self.cr & 12):
                cr = self.cr
                if (cr & 4) and not (all_occ & 0x6000000000000000) and self.board[63] == BR:
                    if not self.is_attacked(60, WHITE) and not self.is_attacked(61, WHITE) and not self.is_attacked(62, WHITE):
                        append(60 | (62 << 6) | (FLAG_CASTLE << 15))
                if (cr & 8) and not (all_occ & 0x0E00000000000000) and self.board[56] == BR:
                    if not self.is_attacked(60, WHITE) and not self.is_attacked(59, WHITE) and not self.is_attacked(58, WHITE):
                        append(60 | (58 << 6) | (FLAG_CASTLE << 15))

        return moves

    def make_move(self, mv: int) -> bool:
        frm = mv & 63
        to = (mv >> 6) & 63
        promo = (mv >> 12) & 7
        flag = (mv >> 15) & 7

        board = self.board
        pbb = self.pbb
        occ = self.occ
        side = self.side
        opp = side ^ 1
        pc = board[frm]
        cap = board[to]

        self.hist_zob.append(self.zob)
        self.undo_stack.append((
            mv, cap, self.cr, self.ep, self.halfmove,
            self.zob, self.pawn_zob,
            self.mg[0], self.mg[1], self.eg[0], self.eg[1],
        ))
        # Save phase separately by recomputing reverse or delta below (fast!)
        # Actually store phase change via cap & promo directly on unmake.

        zob = self.zob
        pzob = self.pawn_zob
        if self.ep != -1:
            zob ^= ZOB_EP[self.ep & 7]
            self.ep = -1

        zob ^= ZOB_CASTLE[self.cr]
        self.cr &= CASTLE_MASK[frm] & CASTLE_MASK[to]
        zob ^= ZOB_CASTLE[self.cr]

        fbit = SQ_BB[frm]
        tbit = SQ_BB[to]

        # Move piece off frm
        board[frm] = EMPTY
        pbb[pc] ^= fbit
        occ[side] ^= fbit
        zk_f = ZOB_PIECE[pc][frm]
        zob ^= zk_f
        self.mg[side] -= MG_TBL[pc][frm]
        self.eg[side] -= EG_TBL[pc][frm]
        is_pawn = (pc == WP or pc == BP)
        if is_pawn:
            pzob ^= zk_f

        # Handle capture
        if cap:
            pbb[cap] ^= tbit
            occ[opp] ^= tbit
            zk_c = ZOB_PIECE[cap][to]
            zob ^= zk_c
            self.mg[opp] -= MG_TBL[cap][to]
            self.eg[opp] -= EG_TBL[cap][to]
            self.phase -= PHASE_INC[cap]
            if cap == WP or cap == BP:
                pzob ^= zk_c
            self.halfmove = 0
        elif flag == FLAG_EP:
            csq = to - 8 if side == WHITE else to + 8
            cpc = BP if side == WHITE else WP
            cbit = SQ_BB[csq]
            board[csq] = EMPTY
            pbb[cpc] ^= cbit
            occ[opp] ^= cbit
            zk_c = ZOB_PIECE[cpc][csq]
            zob ^= zk_c
            pzob ^= zk_c
            self.mg[opp] -= MG_TBL[cpc][csq]
            self.eg[opp] -= EG_TBL[cpc][csq]
            self.halfmove = 0
        elif is_pawn:
            self.halfmove = 0
        else:
            self.halfmove += 1

        # Place piece on to (possibly promoted)
        placed = (promo + (6 if side == BLACK else 0)) if promo else pc
        board[to] = placed
        pbb[placed] ^= tbit
        occ[side] ^= tbit
        zk_t = ZOB_PIECE[placed][to]
        zob ^= zk_t
        self.mg[side] += MG_TBL[placed][to]
        self.eg[side] += EG_TBL[placed][to]
        if promo:
            self.phase += PHASE_INC[placed] - PHASE_INC[pc]
        elif is_pawn:
            pzob ^= zk_t

        # Special move updates
        if flag == FLAG_PAWN_DOUBLE:
            ep_sq = (frm + to) >> 1
            self.ep = ep_sq
            zob ^= ZOB_EP[ep_sq & 7]
        elif pc == WK:
            self.ksq[0] = to
            if flag == FLAG_CASTLE:
                if to == 6:
                    rf, rt = 7, 5
                else:
                    rf, rt = 0, 3
                rb = SQ_BB[rf] | SQ_BB[rt]
                board[rf] = EMPTY
                board[rt] = WR
                pbb[WR] ^= rb
                occ[0] ^= rb
                zob ^= ZOB_PIECE[WR][rf] ^ ZOB_PIECE[WR][rt]
                self.mg[0] += MG_TBL[WR][rt] - MG_TBL[WR][rf]
                self.eg[0] += EG_TBL[WR][rt] - EG_TBL[WR][rf]
        elif pc == BK:
            self.ksq[1] = to
            if flag == FLAG_CASTLE:
                if to == 62:
                    rf, rt = 63, 61
                else:
                    rf, rt = 56, 59
                rb = SQ_BB[rf] | SQ_BB[rt]
                board[rf] = EMPTY
                board[rt] = BR
                pbb[BR] ^= rb
                occ[1] ^= rb
                zob ^= ZOB_PIECE[BR][rf] ^ ZOB_PIECE[BR][rt]
                self.mg[1] += MG_TBL[BR][rt] - MG_TBL[BR][rf]
                self.eg[1] += EG_TBL[BR][rt] - EG_TBL[BR][rf]

        self.all_occ = occ[0] | occ[1]
        self.zob = zob ^ ZOB_SIDE
        self.pawn_zob = pzob
        self.side = opp

        if self.is_attacked(self.ksq[side], opp):
            self.unmake_move()
            return False
        return True

    def unmake_move(self) -> None:
        mv, cap, cr, ep, hm, zob, pzob, mg0, mg1, eg0, eg1 = self.undo_stack.pop()
        self.hist_zob.pop()

        frm = mv & 63
        to = (mv >> 6) & 63
        promo = (mv >> 12) & 7
        flag = (mv >> 15) & 7

        side = self.side ^ 1
        opp = self.side
        self.side = side
        board = self.board
        pbb = self.pbb
        occ = self.occ

        placed = board[to]
        pc = ((WP if side == WHITE else BP) if promo else placed)
        fbit = SQ_BB[frm]
        tbit = SQ_BB[to]

        pbb[placed] ^= tbit
        occ[side] ^= tbit
        if promo:
            self.phase -= PHASE_INC[placed] - PHASE_INC[pc]

        board[frm] = pc
        pbb[pc] ^= fbit
        occ[side] ^= fbit

        if cap:
            board[to] = cap
            pbb[cap] ^= tbit
            occ[opp] ^= tbit
            self.phase += PHASE_INC[cap]
        else:
            board[to] = EMPTY
            if flag == FLAG_EP:
                csq = to - 8 if side == WHITE else to + 8
                cpc = BP if side == WHITE else WP
                cbit = SQ_BB[csq]
                board[csq] = cpc
                pbb[cpc] ^= cbit
                occ[opp] ^= cbit

        if pc == WK:
            self.ksq[0] = frm
            if flag == FLAG_CASTLE:
                if to == 6:
                    rf, rt = 7, 5
                else:
                    rf, rt = 0, 3
                rb = SQ_BB[rf] | SQ_BB[rt]
                board[rt] = EMPTY
                board[rf] = WR
                pbb[WR] ^= rb
                occ[0] ^= rb
        elif pc == BK:
            self.ksq[1] = frm
            if flag == FLAG_CASTLE:
                if to == 62:
                    rf, rt = 63, 61
                else:
                    rf, rt = 56, 59
                rb = SQ_BB[rf] | SQ_BB[rt]
                board[rt] = EMPTY
                board[rf] = BR
                pbb[BR] ^= rb
                occ[1] ^= rb

        self.all_occ = occ[0] | occ[1]
        self.cr = cr
        self.ep = ep
        self.halfmove = hm
        self.zob = zob
        self.pawn_zob = pzob
        self.mg[0] = mg0
        self.mg[1] = mg1
        self.eg[0] = eg0
        self.eg[1] = eg1

    def make_null(self) -> int:
        old_ep = self.ep
        self.hist_zob.append(self.zob)
        if old_ep != -1:
            self.zob ^= ZOB_EP[old_ep & 7]
            self.ep = -1
        self.zob ^= ZOB_SIDE
        self.side ^= 1
        return old_ep

    def unmake_null(self, old_ep: int) -> None:
        self.side ^= 1
        self.zob ^= ZOB_SIDE
        if old_ep != -1:
            self.ep = old_ep
            self.zob ^= ZOB_EP[old_ep & 7]
        self.hist_zob.pop()

    def has_non_pawn(self, side: int) -> bool:
        pbb = self.pbb
        if side == WHITE:
            return bool(pbb[WN] | pbb[WB] | pbb[WR] | pbb[WQ])
        return bool(pbb[BN] | pbb[BB] | pbb[BR] | pbb[BQ])

    def attackers_to(self, sq: int, all_occ: int) -> int:
        pbb = self.pbb
        rq = pbb[WR] | pbb[WQ] | pbb[BR] | pbb[BQ]
        bq = pbb[WB] | pbb[WQ] | pbb[BB] | pbb[BQ]
        return (
            (BP_ATK[sq] & pbb[WP])
            | (WP_ATK[sq] & pbb[BP])
            | (KNIGHT_ATK[sq] & (pbb[WN] | pbb[BN]))
            | (KING_ATK[sq] & (pbb[WK] | pbb[BK]))
            | (
                (
                    RANK_ATK[sq][(all_occ >> RANK_SHIFT[sq]) & 63]
                    | FILE_ATK[sq][((all_occ & FILE_INNER[sq]) * FILE_MAGIC[sq] >> 64) & 63]
                )
                & rq
            )
            | (
                (
                    DIAG_ATK[sq][((all_occ & DIAG_INNER[sq]) * DIAG_MAGIC[sq] >> 64) & 63]
                    | ADIAG_ATK[sq][((all_occ & ADIAG_INNER[sq]) * ADIAG_MAGIC[sq] >> 64) & 63]
                )
                & bq
            )
        )

    def see(self, mv: int) -> int:
        """Static Exchange Evaluation for capture/promotion moves."""
        frm = mv & 63
        to = (mv >> 6) & 63
        promo = (mv >> 12) & 7
        flag = (mv >> 15) & 7

        board = self.board
        pbb = self.pbb
        attacker_pc = board[frm]
        if flag == FLAG_EP:
            gain = [100]
        else:
            gain = [SEE_VAL[board[to]]]
        if promo:
            gain[0] += SEE_VAL[promo] - 100
            attacker_val = SEE_VAL[promo]
        else:
            attacker_val = SEE_VAL[attacker_pc]

        occ = self.all_occ ^ SQ_BB[frm]
        if flag == FLAG_EP:
            ep_cap_sq = to - 8 if self.side == WHITE else to + 8
            occ ^= SQ_BB[ep_cap_sq]

        side = self.side ^ 1
        rq = pbb[WR] | pbb[WQ] | pbb[BR] | pbb[BQ]
        bq = pbb[WB] | pbb[WQ] | pbb[BB] | pbb[BQ]
        att = (
            (BP_ATK[to] & pbb[WP])
            | (WP_ATK[to] & pbb[BP])
            | (KNIGHT_ATK[to] & (pbb[WN] | pbb[BN]))
            | (KING_ATK[to] & (pbb[WK] | pbb[BK]))
            | (
                (
                    RANK_ATK[to][(occ >> RANK_SHIFT[to]) & 63]
                    | FILE_ATK[to][((occ & FILE_INNER[to]) * FILE_MAGIC[to] >> 64) & 63]
                )
                & rq
            )
            | (
                (
                    DIAG_ATK[to][((occ & DIAG_INNER[to]) * DIAG_MAGIC[to] >> 64) & 63]
                    | ADIAG_ATK[to][((occ & ADIAG_INNER[to]) * ADIAG_MAGIC[to] >> 64) & 63]
                )
                & bq
            )
        ) & occ

        depth = 0
        while True:
            side_occ = self.occ[side] & occ
            side_att = att & side_occ
            if not side_att:
                break
            # Find least valuable attacker
            lva_sq = -1
            lva_val = 0
            if side == WHITE:
                for p in (WP, WN, WB, WR, WQ, WK):
                    m = side_att & pbb[p]
                    if m:
                        lva_sq = (m & -m).bit_length() - 1
                        lva_val = SEE_VAL[p]
                        break
            else:
                for p in (BP, BN, BB, BR, BQ, BK):
                    m = side_att & pbb[p]
                    if m:
                        lva_sq = (m & -m).bit_length() - 1
                        lva_val = SEE_VAL[p]
                        break
            if lva_sq == -1:
                break
            depth += 1
            gain.append(attacker_val - gain[depth - 1])
            if max(-gain[depth - 1], gain[depth]) < 0:
                break
            attacker_val = lva_val
            occ ^= SQ_BB[lva_sq]
            # Expose x-ray sliders
            att |= (
                (
                    RANK_ATK[to][(occ >> RANK_SHIFT[to]) & 63]
                    | FILE_ATK[to][((occ & FILE_INNER[to]) * FILE_MAGIC[to] >> 64) & 63]
                )
                & rq
            ) | (
                (
                    DIAG_ATK[to][((occ & DIAG_INNER[to]) * DIAG_MAGIC[to] >> 64) & 63]
                    | ADIAG_ATK[to][((occ & ADIAG_INNER[to]) * ADIAG_MAGIC[to] >> 64) & 63]
                )
                & bq
            )
            att &= occ
            side ^= 1

        while depth > 0:
            depth -= 1
            gain[depth] = -max(-gain[depth], gain[depth + 1])
        return gain[0]

    def move_to_uci(self, mv: int) -> str:
        frm = mv & 63
        to = (mv >> 6) & 63
        promo = (mv >> 12) & 7
        return (
            chr(97 + (frm & 7))
            + chr(49 + (frm >> 3))
            + chr(97 + (to & 7))
            + chr(49 + (to >> 3))
            + PROMO_CHAR[promo]
        )


# ---------------------------------------------------------------------------
# Engine (Evaluation + Search + Cross-call Repetition Tracker)
# ---------------------------------------------------------------------------
class Engine:
    def __init__(self) -> None:
        # Ephemeral in-search transposition table (allocated empty, zero lookup files)
        self.tt_key = [0] * TT_SIZE
        self.tt_val = [0] * TT_SIZE
        self.tt_eval = [-INF] * TT_SIZE
        self.tt_depth = [-1] * TT_SIZE
        self.tt_flag = [0] * TT_SIZE
        self.tt_move = [0] * TT_SIZE
        self.tt_age = [0] * TT_SIZE
        self.gen = 0

        # Ephemeral pawn structure cache keyed by pawn Zobrist
        self.pawn_cache: Dict[int, Tuple[int, int, int, int]] = {}

        # Search heuristics
        self.killers = [[0, 0] for _ in range(96)]
        self.history = [[0] * 64 for _ in range(13)]
        self.counter = [[0] * 64 for _ in range(13)]
        self.eval_stack = [-INF] * 96
        self.nodes = 0
        self.deadline = 0.0
        self.timed_out = False

        # Cross-call game repetition tracking
        self.game_zobs: List[int] = []
        self.last_board_fen: Optional[str] = None
        self.last_pos: Optional[Position] = None
        self.last_our_move: int = 0
        self.last_fullmove = 0

    def _reset_heuristics(self) -> None:
        self.gen = (self.gen + 1) & 0xFF
        for k in self.killers:
            k[0] = 0
            k[1] = 0
        for row in self.history:
            for i in range(64):
                row[i] >>= 3  # Gentle aging preserves useful ordering across moves
        if len(self.pawn_cache) > 65536:
            self.pawn_cache.clear()

    def _update_game_history(self, fen: str, pos: Position) -> None:
        parts = fen.split()
        fullmove = int(parts[5]) if len(parts) > 5 else 1
        reset = False
        if self.last_pos is None or fullmove < self.last_fullmove or (fullmove == 1 and parts[1] == "w"):
            reset = True
        elif fullmove > self.last_fullmove + 2:
            reset = True
        else:
            # Fast bitboard continuation check: apply our previous move + 1 opponent move
            matched = False
            lp = self.last_pos
            saved_z = lp.zob
            if self.last_our_move:
                snap = Position()
                snap.load_fen(self.last_board_fen)  # type: ignore[arg-type]
                if snap.make_move(self.last_our_move):
                    if snap.zob == pos.zob:
                        matched = True
                    else:
                        for om in snap.gen_moves(False):
                            if snap.make_move(om):
                                if snap.zob == pos.zob:
                                    matched = True
                                    snap.unmake_move()
                                    break
                                snap.unmake_move()
            if not matched:
                # Fallback: 1-ply check (e.g. first reply or altered state)
                snap = Position()
                snap.load_fen(self.last_board_fen)  # type: ignore[arg-type]
                if snap.zob == pos.zob:
                    matched = True
                else:
                    for om in snap.gen_moves(False):
                        if snap.make_move(om):
                            if snap.zob == pos.zob:
                                matched = True
                                snap.unmake_move()
                                break
                            snap.unmake_move()
            _ = saved_z
            if not matched:
                reset = True

        if reset:
            self.game_zobs.clear()
            self.tt_depth = [-1] * TT_SIZE
            self.tt_eval = [-INF] * TT_SIZE
            self.pawn_cache.clear()
            for row in self.history:
                for i in range(64):
                    row[i] = 0
            for row in self.counter:
                for i in range(64):
                    row[i] = 0
        self.last_board_fen = fen
        self.last_pos = pos
        self.last_fullmove = fullmove
        if pos.halfmove == 0:
            self.game_zobs = [pos.zob]
        else:
            self.game_zobs.append(pos.zob)
        pos.hist_zob = list(self.game_zobs[:-1])

    def _eval_pawns(self, pos: Position) -> Tuple[int, int, int, int]:
        pz = pos.pawn_zob
        cached = self.pawn_cache.get(pz)
        if cached is not None:
            return cached

        wp = pos.pbb[WP]
        bp = pos.pbb[BP]
        wp_att = ((wp & NOT_FILE_A) << 7) | ((wp & NOT_FILE_H) << 9)
        bp_att = ((bp & NOT_FILE_H) >> 7) | ((bp & NOT_FILE_A) >> 9)

        mg = 0
        eg = 0

        # File counts for doubled pawns
        b = wp
        while b:
            lsb = b & -b
            sq = lsb.bit_length() - 1
            r, f = sq >> 3, sq & 7
            if not (wp & ADJ_FILES[f]):
                mg += ISOLATED_MG
                eg += ISOLATED_EG
            if wp & W_FRONT_MASK[sq]:
                mg += DOUBLED_MG
                eg += DOUBLED_EG
            if not (bp & W_PASSED_MASK[sq]):
                mg += PASSED_MG[r]
                eg += PASSED_EG[r]
            if lsb & wp_att:
                mg += CONNECTED_MG
                eg += CONNECTED_EG
            elif r >= 1 and (RANK_BB[r] & ADJ_FILES[f] & wp):
                mg += CONNECTED_MG >> 1
                eg += CONNECTED_EG >> 1
            b ^= lsb

        b = bp
        while b:
            lsb = b & -b
            sq = lsb.bit_length() - 1
            r, f = sq >> 3, sq & 7
            rel_r = 7 - r
            if not (bp & ADJ_FILES[f]):
                mg -= ISOLATED_MG
                eg -= ISOLATED_EG
            if bp & B_FRONT_MASK[sq]:
                mg -= DOUBLED_MG
                eg -= DOUBLED_EG
            if not (wp & B_PASSED_MASK[sq]):
                mg -= PASSED_MG[rel_r]
                eg -= PASSED_EG[rel_r]
            if lsb & bp_att:
                mg -= CONNECTED_MG
                eg -= CONNECTED_EG
            elif rel_r >= 1 and (RANK_BB[r] & ADJ_FILES[f] & bp):
                mg -= CONNECTED_MG >> 1
                eg -= CONNECTED_EG >> 1
            b ^= lsb

        res = (mg, eg, wp_att, bp_att)
        self.pawn_cache[pz] = res
        return res

    def evaluate(self, pos: Position) -> int:
        pbb = pos.pbb
        occ = pos.occ
        all_occ = pos.all_occ
        phase = pos.phase
        if phase > 24:
            phase = 24

        mg = pos.mg[0] - pos.mg[1]
        eg = pos.eg[0] - pos.eg[1]

        # Pawn structure (cached)
        pmg, peg, wp_att, bp_att = self._eval_pawns(pos)
        mg += pmg
        eg += peg

        wp = pbb[WP]
        bp = pbb[BP]
        # Bishop pair
        if pbb[WB] & (pbb[WB] - 1):
            mg += BISHOP_PAIR_MG
            eg += BISHOP_PAIR_EG
        if pbb[BB] & (pbb[BB] - 1):
            mg -= BISHOP_PAIR_MG
            eg -= BISHOP_PAIR_EG

        # Passed pawn king proximity, protection & rook-behind bonus
        wksq = pos.ksq[0]
        bksq = pos.ksq[1]
        if phase <= 16:
            b = wp
            while b:
                lsb = b & -b
                sq = lsb.bit_length() - 1
                if not (bp & W_PASSED_MASK[sq]):
                    r = sq >> 3
                    if r >= 4:
                        eg += (SQ_DIST[bksq][sq + 8] * 4 - SQ_DIST[wksq][sq + 8] * 2) * (r - 3)
                        if pos.board[sq + 8] == EMPTY:
                            eg += (r - 3) * 8
                        if lsb & wp_att:
                            mg += (r - 3) * 8
                            eg += (r - 3) * 14
                        if pbb[WR] & FILE_BB[sq & 7] & B_FRONT_MASK[sq]:
                            eg += 16
                b ^= lsb
            b = bp
            while b:
                lsb = b & -b
                sq = lsb.bit_length() - 1
                if not (wp & B_PASSED_MASK[sq]):
                    rel_r = 7 - (sq >> 3)
                    if rel_r >= 4:
                        eg -= (SQ_DIST[wksq][sq - 8] * 4 - SQ_DIST[bksq][sq - 8] * 2) * (rel_r - 3)
                        if pos.board[sq - 8] == EMPTY:
                            eg -= (rel_r - 3) * 8
                        if lsb & bp_att:
                            mg -= (rel_r - 3) * 8
                            eg -= (rel_r - 3) * 14
                        if pbb[BR] & FILE_BB[sq & 7] & W_FRONT_MASK[sq]:
                            eg -= 16
                b ^= lsb

        # Piece mobility, rook files/7th, knight outposts, king safety attack units
        w_safe = ~(occ[0] | bp_att) & MASK64
        b_safe = ~(occ[1] | wp_att) & MASK64
        w_kz = KING_ZONE[WHITE][wksq]
        b_kz = KING_ZONE[BLACK][bksq]
        w_att_units = 0
        b_att_units = 0
        w_att_cnt = 0
        b_att_cnt = 0

        # Knights
        b = pbb[WN]
        while b:
            lsb = b & -b
            sq = lsb.bit_length() - 1
            atk = KNIGHT_ATK[sq]
            m = (atk & w_safe).bit_count() - 4
            mg += m * MOB_N_MG
            eg += m * MOB_N_EG
            if (lsb & W_OUTPOST_RANKS) and (lsb & wp_att) and not (bp & W_OUTPOST_MASK[sq]):
                mg += KNIGHT_OUTPOST_MG
                eg += KNIGHT_OUTPOST_EG
            if atk & b_kz:
                w_att_units += 2
                w_att_cnt += 1
            b ^= lsb

        b = pbb[BN]
        while b:
            lsb = b & -b
            sq = lsb.bit_length() - 1
            atk = KNIGHT_ATK[sq]
            m = (atk & b_safe).bit_count() - 4
            mg -= m * MOB_N_MG
            eg -= m * MOB_N_EG
            if (lsb & B_OUTPOST_RANKS) and (lsb & bp_att) and not (wp & B_OUTPOST_MASK[sq]):
                mg -= KNIGHT_OUTPOST_MG
                eg -= KNIGHT_OUTPOST_EG
            if atk & w_kz:
                b_att_units += 2
                b_att_cnt += 1
            b ^= lsb

        # Bishops
        b = pbb[WB]
        while b:
            lsb = b & -b
            sq = lsb.bit_length() - 1
            atk = (
                DIAG_ATK[sq][((all_occ & DIAG_INNER[sq]) * DIAG_MAGIC[sq] >> 64) & 63]
                | ADIAG_ATK[sq][((all_occ & ADIAG_INNER[sq]) * ADIAG_MAGIC[sq] >> 64) & 63]
            )
            m = (atk & w_safe).bit_count() - 6
            mg += m * MOB_B_MG
            eg += m * MOB_B_EG
            if atk & b_kz:
                w_att_units += 2
                w_att_cnt += 1
            b ^= lsb

        b = pbb[BB]
        while b:
            lsb = b & -b
            sq = lsb.bit_length() - 1
            atk = (
                DIAG_ATK[sq][((all_occ & DIAG_INNER[sq]) * DIAG_MAGIC[sq] >> 64) & 63]
                | ADIAG_ATK[sq][((all_occ & ADIAG_INNER[sq]) * ADIAG_MAGIC[sq] >> 64) & 63]
            )
            m = (atk & b_safe).bit_count() - 6
            mg -= m * MOB_B_MG
            eg -= m * MOB_B_EG
            if atk & w_kz:
                b_att_units += 2
                b_att_cnt += 1
            b ^= lsb

        # Rooks
        b = pbb[WR]
        while b:
            lsb = b & -b
            sq = lsb.bit_length() - 1
            atk = (
                RANK_ATK[sq][(all_occ >> RANK_SHIFT[sq]) & 63]
                | FILE_ATK[sq][((all_occ & FILE_INNER[sq]) * FILE_MAGIC[sq] >> 64) & 63]
            )
            m = (atk & w_safe).bit_count() - 7
            mg += m * MOB_R_MG
            eg += m * MOB_R_EG
            fmask = FILE_BB[sq & 7]
            if not (wp & fmask):
                if not (bp & fmask):
                    mg += ROOK_OPEN_MG
                    eg += ROOK_OPEN_EG
                else:
                    mg += ROOK_SEMI_MG
                    eg += ROOK_SEMI_EG
            if (sq >> 3) == 6 and ((bksq >> 3) == 7 or (bp & RANK_BB[6])):
                mg += ROOK_7TH_MG
                eg += ROOK_7TH_EG
            if atk & b_kz:
                w_att_units += 3
                w_att_cnt += 1
            b ^= lsb

        b = pbb[BR]
        while b:
            lsb = b & -b
            sq = lsb.bit_length() - 1
            atk = (
                RANK_ATK[sq][(all_occ >> RANK_SHIFT[sq]) & 63]
                | FILE_ATK[sq][((all_occ & FILE_INNER[sq]) * FILE_MAGIC[sq] >> 64) & 63]
            )
            m = (atk & b_safe).bit_count() - 7
            mg -= m * MOB_R_MG
            eg -= m * MOB_R_EG
            fmask = FILE_BB[sq & 7]
            if not (bp & fmask):
                if not (wp & fmask):
                    mg -= ROOK_OPEN_MG
                    eg -= ROOK_OPEN_EG
                else:
                    mg -= ROOK_SEMI_MG
                    eg -= ROOK_SEMI_EG
            if (sq >> 3) == 1 and ((wksq >> 3) == 0 or (wp & RANK_BB[1])):
                mg -= ROOK_7TH_MG
                eg -= ROOK_7TH_EG
            if atk & w_kz:
                b_att_units += 3
                b_att_cnt += 1
            b ^= lsb

        # Queens
        b = pbb[WQ]
        while b:
            lsb = b & -b
            sq = lsb.bit_length() - 1
            atk = (
                RANK_ATK[sq][(all_occ >> RANK_SHIFT[sq]) & 63]
                | FILE_ATK[sq][((all_occ & FILE_INNER[sq]) * FILE_MAGIC[sq] >> 64) & 63]
                | DIAG_ATK[sq][((all_occ & DIAG_INNER[sq]) * DIAG_MAGIC[sq] >> 64) & 63]
                | ADIAG_ATK[sq][((all_occ & ADIAG_INNER[sq]) * ADIAG_MAGIC[sq] >> 64) & 63]
            )
            m = (atk & w_safe).bit_count() - 12
            mg += m * MOB_Q_MG
            eg += m * MOB_Q_EG
            if atk & b_kz:
                w_att_units += 5
                w_att_cnt += 1
            b ^= lsb

        b = pbb[BQ]
        while b:
            lsb = b & -b
            sq = lsb.bit_length() - 1
            atk = (
                RANK_ATK[sq][(all_occ >> RANK_SHIFT[sq]) & 63]
                | FILE_ATK[sq][((all_occ & FILE_INNER[sq]) * FILE_MAGIC[sq] >> 64) & 63]
                | DIAG_ATK[sq][((all_occ & DIAG_INNER[sq]) * DIAG_MAGIC[sq] >> 64) & 63]
                | ADIAG_ATK[sq][((all_occ & ADIAG_INNER[sq]) * ADIAG_MAGIC[sq] >> 64) & 63]
            )
            m = (atk & b_safe).bit_count() - 12
            mg -= m * MOB_Q_MG
            eg -= m * MOB_Q_EG
            if atk & w_kz:
                b_att_units += 5
                b_att_cnt += 1
            b ^= lsb

        # King safety (middlegame)
        if phase > 4:
            if w_att_cnt >= 2 or (w_att_cnt >= 1 and pbb[WQ]):
                mg += KING_DANGER_TABLE[min(KING_DANGER_MAX, w_att_units * 2)]
            if b_att_cnt >= 2 or (b_att_cnt >= 1 and pbb[BQ]):
                mg -= KING_DANGER_TABLE[min(KING_DANGER_MAX, b_att_units * 2)]

            # Pawn shield and open files around castled/back-rank king
            if (wksq >> 3) <= 1:
                mg += (wp & W_SHIELD_MASK[wksq]).bit_count() * SHIELD_MG
                kf = wksq & 7
                for df in (-1, 0, 1):
                    nf = kf + df
                    if 0 <= nf < 8:
                        fm = FILE_BB[nf]
                        if not (wp & fm):
                            mg += OPEN_NEAR_KING_MG if not (bp & fm) else SEMI_NEAR_KING_MG
            if (bksq >> 3) >= 6:
                mg -= (bp & B_SHIELD_MASK[bksq]).bit_count() * SHIELD_MG
                kf = bksq & 7
                for df in (-1, 0, 1):
                    nf = kf + df
                    if 0 <= nf < 8:
                        fm = FILE_BB[nf]
                        if not (bp & fm):
                            mg -= OPEN_NEAR_KING_MG if not (wp & fm) else SEMI_NEAR_KING_MG

        # Lone-king mop-up bonus in low-material endgames
        if phase <= 6 and not (wp | bp):
            if pos.mg[0] > pos.mg[1] + 250:
                eg += CENTER_DIST[bksq] * 12 + (14 - SQ_DIST[wksq][bksq]) * 6
            elif pos.mg[1] > pos.mg[0] + 250:
                eg -= CENTER_DIST[wksq] * 12 + (14 - SQ_DIST[wksq][bksq]) * 6

        score = (mg * phase + eg * (24 - phase)) // 24

        # Opposite-colored bishops drawish scaling in pure bishop endgames
        if (
            phase <= 8
            and pbb[WB] and pbb[BB]
            and not (pbb[WB] & (pbb[WB] - 1))
            and not (pbb[BB] & (pbb[BB] - 1))
            and not (pbb[WN] | pbb[BN] | pbb[WR] | pbb[BR] | pbb[WQ] | pbb[BQ])
            and bool(pbb[WB] & DARK_SQ_BB) != bool(pbb[BB] & DARK_SQ_BB)
        ):
            score = (score * 5) >> 3

        # Dampen winning scores as halfmove approaches the 50-move draw
        if pos.halfmove > 40:
            score = (score * (100 - pos.halfmove)) // 60

        return (score if pos.side == WHITE else -score) + TEMPO_BONUS

    def _score_moves(
        self, pos: Position, moves: List[int], tt_move: int, ply: int, prev_mv: int
    ) -> List[Tuple[int, int]]:
        board = pos.board
        k0 = self.killers[ply][0]
        k1 = self.killers[ply][1]
        cm = 0
        if prev_mv:
            pto = (prev_mv >> 6) & 63
            ppc = board[pto]
            if ppc:
                cm = self.counter[ppc][pto]
        hist = self.history
        scored: List[Tuple[int, int]] = []
        append = scored.append
        for mv in moves:
            if mv == tt_move:
                append((10_000_000, mv))
                continue
            frm = mv & 63
            to = (mv >> 6) & 63
            promo = (mv >> 12) & 7
            flag = (mv >> 15) & 7
            cap = board[to]
            if cap or flag == FLAG_EP:
                victim = (WP if flag == FLAG_EP else cap)
                mvv = MVV_LVA[victim][board[frm]]
                # Only run full SEE when victim is strictly less valuable than attacker
                if SEE_VAL[board[frm]] > SEE_VAL[victim]:
                    sval = pos.see(mv)
                    if sval < 0:
                        append((-500000 + sval + mvv // 1000, mv))
                    else:
                        append((900000 + mvv + sval, mv))
                else:
                    append((1000000 + mvv, mv))
            elif promo:
                append((950000 if promo == 5 else 800000 + promo * 100, mv))
            elif mv == k0:
                append((750000, mv))
            elif mv == k1:
                append((740000, mv))
            elif mv == cm:
                append((720000, mv))
            else:
                append((hist[board[frm]][to], mv))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored

    def _check_time(self) -> None:
        if (self.nodes & 511) == 0 and time.perf_counter() >= self.deadline:
            self.timed_out = True
            raise SearchTimeout

    def _is_draw(self, pos: Position) -> bool:
        if pos.halfmove >= 100:
            return True
        # Insufficient material
        pbb = pos.pbb
        if not (pbb[WP] | pbb[BP] | pbb[WR] | pbb[BR] | pbb[WQ] | pbb[BQ]):
            minors = (pbb[WN] | pbb[WB] | pbb[BN] | pbb[BB]).bit_count()
            if minors <= 1:
                return True
        # Repetition check across recent reversible history
        hz = pos.hist_zob
        n = len(hz)
        limit = max(0, n - pos.halfmove)
        zob = pos.zob
        for i in range(n - 2, limit - 1, -2):
            if hz[i] == zob:
                return True
        return False

    def qsearch(self, pos: Position, alpha: int, beta: int, ply: int) -> int:
        self.nodes += 1
        self._check_time()

        if ply >= 90:
            return self.evaluate(pos)

        if self._is_draw(pos):
            return 0

        zob = pos.zob
        idx = zob & TT_MASK
        tt_move = 0
        cached_eval = -INF
        if self.tt_key[idx] == zob and self.tt_depth[idx] >= 0:
            tt_move = self.tt_move[idx]
            cached_eval = self.tt_eval[idx]
            tv = self.tt_val[idx]
            if tv > MATE_BOUND:
                tv -= ply
            elif tv < -MATE_BOUND:
                tv += ply
            tf = self.tt_flag[idx]
            if tf == TT_EXACT:
                return tv
            if tf == TT_LOWER and tv >= beta:
                return tv
            if tf == TT_UPPER and tv <= alpha:
                return tv

        orig_alpha = alpha
        in_chk = pos.in_check(pos.side)
        stand_pat = -INF
        if not in_chk:
            stand_pat = cached_eval if cached_eval != -INF else self.evaluate(pos)
            if stand_pat >= beta:
                return beta
            if stand_pat > alpha:
                alpha = stand_pat

        moves = pos.gen_moves(captures_only=not in_chk)
        board = pos.board
        scored: List[Tuple[int, int]] = []
        for mv in moves:
            frm = mv & 63
            to = (mv >> 6) & 63
            promo = (mv >> 12) & 7
            flag = (mv >> 15) & 7
            cap = board[to]
            if not in_chk:
                gain = SEE_VAL[cap] if cap else (100 if flag == FLAG_EP else 0)
                if promo:
                    gain += SEE_VAL[promo] - 100
                if pos.phase > 4 and stand_pat + gain + 190 < alpha:
                    continue
                if (cap or flag == FLAG_EP or promo) and pos.see(mv) < 0:
                    continue
            if mv == tt_move:
                s = 10_000_000
            else:
                victim = (WP if flag == FLAG_EP else cap)
                s = MVV_LVA[victim][board[frm]] if victim else (900000 if promo == 5 else 0)
            scored.append((s, mv))
        scored.sort(key=lambda x: x[0], reverse=True)

        legal = 0
        best_score = stand_pat
        best_mv = 0
        for _, mv in scored:
            if not pos.make_move(mv):
                continue
            legal += 1
            score = -self.qsearch(pos, -beta, -alpha, ply + 1)
            pos.unmake_move()
            if score > best_score:
                best_score = score
                best_mv = mv
                if score >= beta:
                    if self.tt_key[idx] != zob or self.tt_depth[idx] <= 0:
                        self.tt_key[idx] = zob
                        self.tt_val[idx] = score
                        self.tt_eval[idx] = stand_pat
                        self.tt_depth[idx] = 0
                        self.tt_flag[idx] = TT_LOWER
                        self.tt_move[idx] = mv
                        self.tt_age[idx] = self.gen
                    return beta
                if score > alpha:
                    alpha = score

        if in_chk and legal == 0:
            return -MATE + ply
        if self.tt_key[idx] != zob or self.tt_depth[idx] <= 0:
            self.tt_key[idx] = zob
            self.tt_val[idx] = alpha
            self.tt_eval[idx] = stand_pat
            self.tt_depth[idx] = 0
            self.tt_flag[idx] = TT_EXACT if alpha > orig_alpha else TT_UPPER
            self.tt_move[idx] = best_mv
            self.tt_age[idx] = self.gen
        return alpha

    def negamax(
        self,
        pos: Position,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
        allow_null: bool,
        prev_mv: int,
    ) -> int:
        self.nodes += 1
        self._check_time()

        pv_node = (beta - alpha) > 1
        if ply > 0 and self._is_draw(pos):
            return 0

        # Mate distance pruning
        alpha = max(alpha, -MATE + ply)
        beta = min(beta, MATE - ply - 1)
        if alpha >= beta:
            return alpha

        in_chk = pos.in_check(pos.side)
        if in_chk and ply < 36:
            depth += 1

        if depth <= 0 or ply >= 88:
            return self.qsearch(pos, alpha, beta, ply)

        # Transposition table lookup
        zob = pos.zob
        idx = zob & TT_MASK
        tt_move = 0
        cached_eval = -INF
        if self.tt_key[idx] == zob and self.tt_depth[idx] >= 0:
            tt_move = self.tt_move[idx]
            cached_eval = self.tt_eval[idx]
            if not pv_node and self.tt_depth[idx] >= depth:
                tv = self.tt_val[idx]
                if tv > MATE_BOUND:
                    tv -= ply
                elif tv < -MATE_BOUND:
                    tv += ply
                tf = self.tt_flag[idx]
                if tf == TT_EXACT:
                    return tv
                if tf == TT_LOWER and tv >= beta:
                    return tv
                if tf == TT_UPPER and tv <= alpha:
                    return tv

        # Static eval + improving flag for sharper pruning/reductions
        static_eval = -INF
        improving = False
        if not in_chk:
            static_eval = cached_eval if cached_eval != -INF else self.evaluate(pos)
            self.eval_stack[ply] = static_eval
            if ply >= 2 and self.eval_stack[ply - 2] != -INF:
                improving = static_eval > self.eval_stack[ply - 2]
        else:
            self.eval_stack[ply] = -INF

        if not in_chk and not pv_node:
            # Reverse Futility Pruning
            if depth <= 5 and abs(beta) < MATE_BOUND:
                margin = (76 if not improving else 88) * depth
                if static_eval - margin >= beta:
                    return static_eval

            # Razoring at low depths
            if depth <= 2 and static_eval + 190 * depth < alpha and abs(alpha) < MATE_BOUND:
                rq = self.qsearch(pos, alpha, beta, ply)
                if rq <= alpha:
                    return rq

            # Dynamic Null Move Pruning (+ verification at high depth)
            if (
                allow_null
                and depth >= 3
                and static_eval >= beta
                and pos.has_non_pawn(pos.side)
                and abs(beta) < MATE_BOUND
            ):
                r = 3 + depth // 6 + min(3, (static_eval - beta) // 200)
                old_ep = pos.make_null()
                score = -self.negamax(pos, depth - 1 - r, -beta, -beta + 1, ply + 1, False, 0)
                pos.unmake_null(old_ep)
                if score >= beta:
                    if depth >= 10 and score < MATE_BOUND:
                        v = self.negamax(pos, depth - 1 - r, beta - 1, beta, ply, False, prev_mv)
                        if v >= beta:
                            return beta
                    else:
                        return beta if score > MATE_BOUND else score

        # Internal Iterative Reduction when no TT move is known
        if tt_move == 0 and depth >= 4:
            depth -= 1

        moves = pos.gen_moves(captures_only=False)
        scored = self._score_moves(pos, moves, tt_move, ply, prev_mv)
        board = pos.board
        orig_alpha = alpha
        best_score = -INF
        best_mv = 0
        legal = 0
        quiets_tried: List[Tuple[int, int]] = []
        hist = self.history

        for _, mv in scored:
            frm = mv & 63
            to = (mv >> 6) & 63
            promo = (mv >> 12) & 7
            flag = (mv >> 15) & 7
            is_cap = (board[to] != EMPTY) or (flag == FLAG_EP)
            is_tactical = is_cap or (promo != 0)
            pc = board[frm]

            # Late Move & Futility Pruning on quiet moves (conservative margins protect tactics)
            if (
                not pv_node
                and not in_chk
                and not is_tactical
                and legal > 0
                and abs(alpha) < MATE_BOUND
            ):
                if depth <= 2 and legal >= ((5 if improving else 4) + 4 * depth):
                    continue
                if depth <= 3 and static_eval != -INF and static_eval + 115 * depth + (30 if improving else 0) <= alpha:
                    continue

            if not pos.make_move(mv):
                continue
            legal += 1
            gives_chk = pos.in_check(pos.side)

            if legal == 1:
                score = -self.negamax(pos, depth - 1, -beta, -alpha, ply + 1, True, mv)
            else:
                red = 0
                if (
                    depth >= 3
                    and legal >= 4
                    and not in_chk
                    and not gives_chk
                    and not is_tactical
                    and mv != self.killers[ply][0]
                    and mv != self.killers[ply][1]
                ):
                    red = LMR_TABLE[min(depth, 63)][min(legal, 63)]
                    if pv_node:
                        red -= 1
                    red -= hist[pc][to] // 10000
                    red = max(0, min(red, depth - 2))

                score = -self.negamax(pos, depth - 1 - red, -alpha - 1, -alpha, ply + 1, True, mv)
                if score > alpha and red > 0:
                    score = -self.negamax(pos, depth - 1, -alpha - 1, -alpha, ply + 1, True, mv)
                if score > alpha and score < beta:
                    score = -self.negamax(pos, depth - 1, -beta, -alpha, ply + 1, True, mv)

            pos.unmake_move()

            if score > best_score:
                best_score = score
                best_mv = mv
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        if not is_tactical:
                            if self.killers[ply][0] != mv:
                                self.killers[ply][1] = self.killers[ply][0]
                                self.killers[ply][0] = mv
                            bonus = min(1600, depth * depth * 12)
                            h = hist[pc][to] + bonus - (hist[pc][to] * bonus) // 32768
                            hist[pc][to] = h
                            # History malus: penalize quiet moves that failed to cut off
                            for qpc, qto in quiets_tried:
                                qh = hist[qpc][qto] - bonus - (hist[qpc][qto] * bonus) // 32768
                                hist[qpc][qto] = max(-30000, qh)
                            if prev_mv:
                                pto = (prev_mv >> 6) & 63
                                ppc = board[pto]
                                if ppc:
                                    self.counter[ppc][pto] = mv
                        break
            if not is_tactical:
                quiets_tried.append((pc, to))

        if legal == 0:
            return -MATE + ply if in_chk else 0

        # Store result in TT (preserve exact entries and keep old move if empty)
        store_val = best_score
        if store_val > MATE_BOUND:
            store_val += ply
        elif store_val < -MATE_BOUND:
            store_val -= ply

        if best_score <= orig_alpha:
            flag = TT_UPPER
        elif best_score >= beta:
            flag = TT_LOWER
        else:
            flag = TT_EXACT

        same_key = self.tt_key[idx] == zob
        if (
            not same_key
            or self.tt_age[idx] != self.gen
            or depth >= self.tt_depth[idx]
            or (flag == TT_EXACT and self.tt_flag[idx] != TT_EXACT)
        ):
            self.tt_key[idx] = zob
            self.tt_val[idx] = store_val
            if static_eval != -INF:
                self.tt_eval[idx] = static_eval
            self.tt_depth[idx] = depth
            self.tt_flag[idx] = flag
            if best_mv or not same_key:
                self.tt_move[idx] = best_mv
            self.tt_age[idx] = self.gen

        return best_score

    def search(self, fen: str, time_limit: float = 0.84, max_depth: int = 32) -> Tuple[str, int, int]:
        pos = Position()
        pos.load_fen(fen)
        self._reset_heuristics()
        self._update_game_history(fen, pos)

        # Generate and filter legal root moves immediately for instant fallback
        root_legal = [mv for mv in pos.gen_moves(False) if pos.make_move(mv) and (pos.unmake_move() or True)]
        if not root_legal:
            return "0000", 0, 0
        if len(root_legal) == 1:
            return pos.move_to_uci(root_legal[0]), 0, 1

        self.nodes = 0
        self.timed_out = False
        self.deadline = time.perf_counter() + time_limit
        start_t = time.perf_counter()

        best_move = root_legal[0]
        best_score = 0
        prev_score = 0
        completed_depth = 0
        pv_move = 0

        prev_best_mv = 0
        stable_cnt = 0

        for depth in range(1, max_depth + 1):
            if depth >= 4:
                window = 30
                alpha = max(-INF, prev_score - window)
                beta = min(INF, prev_score + window)
            else:
                alpha, beta = -INF, INF
                window = INF

            try:
                while True:
                    cur_alpha = alpha
                    cur_best_mv = 0
                    cur_best_score = -INF
                    ordered = self._score_moves(pos, root_legal, pv_move, 0, 0)
                    for i, (_, mv) in enumerate(ordered):
                        pos.make_move(mv)
                        if i == 0:
                            sc = -self.negamax(pos, depth - 1, -beta, -cur_alpha, 1, True, mv)
                        else:
                            sc = -self.negamax(pos, depth - 1, -cur_alpha - 1, -cur_alpha, 1, True, mv)
                            if sc > cur_alpha and sc < beta:
                                sc = -self.negamax(pos, depth - 1, -beta, -cur_alpha, 1, True, mv)
                        pos.unmake_move()
                        if sc > cur_best_score:
                            cur_best_score = sc
                            cur_best_mv = mv
                            if sc > cur_alpha:
                                cur_alpha = sc
                                if cur_alpha >= beta:
                                    break

                    if cur_best_score <= alpha and alpha > -INF:
                        window *= 3
                        alpha = max(-INF, cur_best_score - window) if window < 2000 else -INF
                        if cur_best_mv:
                            pv_move = cur_best_mv
                        continue
                    if cur_best_score >= beta and beta < INF:
                        window *= 3
                        beta = min(INF, cur_best_score + window) if window < 2000 else INF
                        if cur_best_mv:
                            pv_move = cur_best_mv
                        continue

                    if cur_best_mv == prev_best_mv:
                        stable_cnt += 1
                    else:
                        stable_cnt = 0
                        prev_best_mv = cur_best_mv
                    best_move = cur_best_mv
                    best_score = cur_best_score
                    drop = prev_score - cur_best_score
                    prev_score = cur_best_score
                    pv_move = cur_best_mv
                    completed_depth = depth
                    break

                if best_move in root_legal:
                    root_legal.remove(best_move)
                    root_legal.insert(0, best_move)

                if abs(best_score) > MATE_BOUND and depth >= 3:
                    break
                elapsed = time.perf_counter() - start_t
                # Adaptive stop: exit early on stable PV, dig deeper on score drop
                soft_frac = 0.42 if (stable_cnt >= 3 and drop <= 20) else (0.62 if drop > 40 else 0.50)
                if elapsed > time_limit * soft_frac and depth >= 4:
                    break
            except SearchTimeout:
                break

        self.last_our_move = best_move
        return pos.move_to_uci(best_move), best_score, completed_depth


# Instantiate once at import time
_ENGINE = Engine()
_MOVE_BUDGET = 0.72  # Conservative headroom below 1.0 s Docker single-core limit


def get_move(fen: str) -> str:
    board = chess.Board(fen)
    legal_ucis = {m.uci() for m in board.legal_moves}
    try:
        uci, _, _ = _ENGINE.search(fen, time_limit=_MOVE_BUDGET)
        if uci in legal_ucis:
            return uci
    except Exception:
        pass
    return next(iter(board.legal_moves)).uci()


if __name__ == "__main__":
    t0 = time.perf_counter()
    mv = get_move(chess.STARTING_FEN)
    print(f"Startpos move: {mv} ({(time.perf_counter() - t0) * 1000:.1f} ms)")

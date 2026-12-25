#!/usr/bin/env python3
"""Experiment 2 — Step A: Build zero-game-overlap 'First-10-Moves' Chess Dataset.

Reads real PGN games from local lc0 calibration/match PGNs, splits strictly by
game (70% train / 15% val / 15% test, fixed seed, zero game overlap, and
deduplicated by opening game-move sequence), extracts plies 1..20 (first 10
full moves), and encodes each position in side-to-move perspective:

  X: [N, 64, 19] float32
     0..5   : us pieces   (P, N, B, R, Q, K)
     6..11  : them pieces (P, N, B, R, Q, K)
     12..15 : castling rights (us OO, us OOO, them OO, them OOO) broadcast
     16     : en-passant square indicator
     17     : normalized ply / 20.0
     18     : side-to-move is black (0 or 1)
  y_move  : [N] int32  in [0, 4096)  (from_sq * 64 + to_sq in STM-flipped coords)
  y_wdl   : [N] int32  in {0: loss, 1: draw, 2: win} from STM perspective
  legal_mask : [N, 4096] uint8 packed? Stored compactly as CSR legal moves per pos!
  is_tactical : [N] uint8 (1 if position is in check or best/played move is capture/check)
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import chess
import chess.pgn
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "data_exp2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PGN_FILES = [
    Path(r"C:\Users\Contrad\Documents\Code\repos\lc0\quantized-nets-exp\calibration\sprt_dagfix_vs12a3852_local.pgn"),
    Path(r"C:\Users\Contrad\Documents\Code\repos\lc0\qcal-staging\stage-wave3\w3_t1_blas_30s.pgn"),
    Path(r"C:\Users\Contrad\Documents\Code\repos\lc0\qcal-staging\stage-wave3\w3_t1_dml_30s.pgn"),
    Path(r"C:\Users\Contrad\Documents\Code\repos\lc0\qcal-staging\stage-wave3\w3_t1_sycl_30s.pgn"),
    Path(r"C:\Users\Contrad\Documents\Code\repos\lc0\qcal-staging\sage_attn\fc_w3_sage_30s.pgn"),
    Path(r"C:\Users\Contrad\Documents\Code\repos\lc0\qcal-staging\sage_attn\fc_sycl_w3_sage_30s.pgn"),
    Path(r"C:\Users\Contrad\Documents\Code\repos\lc0\qcal-staging\stage4c\sycl_t74-v2-vs-v1-3s.pgn"),
    Path(r"C:\Users\Contrad\Documents\Code\repos\lc0\qcal-staging\stage4c\t79-v2-vs-v1-30s-dml.pgn"),
]

PIECE_TYPES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]
MAX_PLIES = 20  # First 10 full moves


def flip_sq(sq: int, flip: bool) -> int:
    return (sq ^ 56) if flip else sq


def encode_board(board: chess.Board, ply: int) -> np.ndarray:
    """Encode board in side-to-move orientation into [64, 19] float32."""
    feats = np.zeros((64, 19), dtype=np.float32)
    us = board.turn
    them = not us
    flip = (us == chess.BLACK)
    for idx, pt in enumerate(PIECE_TYPES):
        for sq in board.pieces(pt, us):
            feats[flip_sq(sq, flip), idx] = 1.0
        for sq in board.pieces(pt, them):
            feats[flip_sq(sq, flip), 6 + idx] = 1.0
    if board.has_kingside_castling_rights(us):
        feats[:, 12] = 1.0
    if board.has_queenside_castling_rights(us):
        feats[:, 13] = 1.0
    if board.has_kingside_castling_rights(them):
        feats[:, 14] = 1.0
    if board.has_queenside_castling_rights(them):
        feats[:, 15] = 1.0
    if board.ep_square is not None:
        feats[flip_sq(board.ep_square, flip), 16] = 1.0
    feats[:, 17] = float(ply) / float(MAX_PLIES)
    feats[:, 18] = 1.0 if flip else 0.0
    return feats


def parse_result_white(res: str) -> int:
    if res == "1-0":
        return 2
    if res == "0-1":
        return 0
    return 1


def extract_games(max_games: int = 1600) -> List[Dict]:
    games = []
    seen_sigs = set()
    for pgn_path in PGN_FILES:
        if not pgn_path.exists():
            continue
        with open(pgn_path, "r", encoding="utf-8", errors="ignore") as f:
            while len(games) < max_games:
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                res_str = game.headers.get("Result", "*")
                if res_str not in ("1-0", "0-1", "1/2-1/2"):
                    continue
                board = game.board()
                # Skip non-standard FEN starts if they already start deep (>20 plies)
                moves = list(game.mainline_moves())
                if len(moves) < 16:
                    continue
                # Take up to first 20 plies from game's starting position
                prefix = moves[:MAX_PLIES]
                sig_str = board.fen() + "|" + " ".join(m.uci() for m in prefix)
                sig = hashlib.sha1(sig_str.encode("ascii")).hexdigest()
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                games.append({
                    "fen": board.fen(),
                    "moves": [m.uci() for m in prefix],
                    "result_white": parse_result_white(res_str),
                    "source": pgn_path.name,
                })
    return games


def build_split(games: List[Dict]) -> Dict[str, np.ndarray]:
    xs, y_move, y_wdl, tactical = [], [], [], []
    legal_indices = []
    legal_offsets = [0]

    for g in games:
        board = chess.Board(g["fen"])
        res_w = g["result_white"]
        for ply, uci in enumerate(g["moves"]):
            mv = chess.Move.from_uci(uci)
            if mv not in board.legal_moves:
                break
            flip = (board.turn == chess.BLACK)
            x = encode_board(board, ply)
            f_sq = flip_sq(mv.from_square, flip)
            t_sq = flip_sq(mv.to_square, flip)
            m_idx = f_sq * 64 + t_sq

            legals = sorted({flip_sq(lm.from_square, flip) * 64 + flip_sq(lm.to_square, flip)
                             for lm in board.legal_moves})
            is_tac = 1 if (board.is_check() or board.is_capture(mv) or board.gives_check(mv)) else 0
            wdl = res_w if board.turn == chess.WHITE else (2 - res_w)

            xs.append(x)
            y_move.append(m_idx)
            y_wdl.append(wdl)
            tactical.append(is_tac)
            legal_indices.extend(legals)
            legal_offsets.append(len(legal_indices))

            board.push(mv)

    return {
        "X": np.asarray(xs, dtype=np.float32),
        "y_move": np.asarray(y_move, dtype=np.int32),
        "y_wdl": np.asarray(y_wdl, dtype=np.int32),
        "is_tactical": np.asarray(tactical, dtype=np.uint8),
        "legal_indices": np.asarray(legal_indices, dtype=np.int32),
        "legal_offsets": np.asarray(legal_offsets, dtype=np.int32),
    }


def main() -> None:
    games = extract_games(max_games=1600)
    rng = random.Random(20261225)
    rng.shuffle(games)
    n = len(games)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)
    train_g = games[:n_train]
    val_g = games[n_train:n_train + n_val]
    test_g = games[n_train + n_val:]

    print(f"Total unique games: {n} -> train={len(train_g)}, val={len(val_g)}, test={len(test_g)}")
    tr = build_split(train_g)
    va = build_split(val_g)
    te = build_split(test_g)

    for name, sp in (("train", tr), ("val", va), ("test", te)):
        np.savez_compressed(OUT_DIR / f"{name}.npz", **sp)
        print(f"  {name:5s}: N={len(sp['X']):5d} positions, tactical={int(sp['is_tactical'].sum()):4d} "
              f"({100.0*sp['is_tactical'].mean():.1f}%), avg_legal={len(sp['legal_indices'])/max(len(sp['X']),1):.1f}")

    meta = {
        "total_games": n,
        "train_games": len(train_g),
        "val_games": len(val_g),
        "test_games": len(test_g),
        "train_pos": int(len(tr["X"])),
        "val_pos": int(len(va["X"])),
        "test_pos": int(len(te["X"])),
        "max_plies": MAX_PLIES,
        "feature_dim": 19,
        "policy_dim": 4096,
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved dataset to {OUT_DIR}")


if __name__ == "__main__":
    main()

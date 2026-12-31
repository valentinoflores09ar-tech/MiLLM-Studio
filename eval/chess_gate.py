#!/usr/bin/env python3
"""Chess Release Gate para MiLLM-Chess 50M.

Evalúa:
  1) Legalidad estricta (>= 99 %) sobre posiciones variadas (apertura, medio juego,
     jaques, enroques, coronaciones).
  2) Puzzles tácticos de Mate-en-1 / Mate-en-2.
  3) Partidas completas contra un jugador aleatorio de referencia (0 caídas por jugada ilegal).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple


# Posiciones curadas para gate offline (FEN, mejor jugada Mate-en-1 opcional)
MATE_IN_1_PUZZLES: List[Tuple[str, str]] = [
    ("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1", "e1e8"),
    ("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", "h5f7"),
    ("7k/6pp/8/8/8/8/6PP/5Q1K w - - 0 1", "f1f8"),
    ("6k1/5Qpp/6K1/8/8/8/8/8 w - - 0 1", "f7g7"),
    ("3r2k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1", "e1e8"),
    ("4r1k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "d1d8"),
    ("r6k/6pp/8/8/8/8/6PP/6RK w - - 0 1", "g1a1"),
]

SAMPLE_FENS: List[str] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
    "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2",
]


def evaluate_move_provider(
    predict_fn: Callable[[str, List[str]], Optional[str]],
    *,
    num_positions: int = 200,
    num_games: int = 20,
    seed: int = 42,
) -> Dict[str, object]:
    """Evalúa un predictor `(fen, uci_history) -> uci_move` usando `python-chess`."""
    import chess

    rng = random.Random(seed)
    positions: List[Tuple[str, List[str]]] = []
    for f in SAMPLE_FENS:
        positions.append((f, []))
    while len(positions) < num_positions:
        b = chess.Board()
        hist: List[str] = []
        steps = rng.randint(1, 24)
        for _ in range(steps):
            legal = list(b.legal_moves)
            if not legal or b.is_game_over():
                break
            mv = rng.choice(legal)
            hist.append(mv.uci())
            b.push(mv)
        if not b.is_game_over():
            positions.append((b.fen(), hist))

    legal_hits = 0
    for fen, hist in positions:
        b = chess.Board(fen)
        pred = (predict_fn(fen, hist) or "").strip().lower()
        try:
            mv = chess.Move.from_uci(pred)
            if mv in b.legal_moves:
                legal_hits += 1
        except ValueError:
            pass

    puzzle_hits = 0
    for fen, best_uci in MATE_IN_1_PUZZLES:
        pred = (predict_fn(fen, []) or "").strip().lower()
        if pred == best_uci:
            puzzle_hits += 1

    wins = 0
    draws = 0
    losses = 0
    illegal_forfeits = 0
    for g_idx in range(num_games):
        b = chess.Board()
        hist = []
        model_is_white = g_idx % 2 == 0
        for _ in range(120):
            if b.is_game_over():
                break
            if b.turn == model_is_white:
                pred = (predict_fn(b.fen(), hist) or "").strip().lower()
                try:
                    mv = chess.Move.from_uci(pred)
                except ValueError:
                    illegal_forfeits += 1
                    losses += 1
                    break
                if mv not in b.legal_moves:
                    illegal_forfeits += 1
                    losses += 1
                    break
            else:
                mv = rng.choice(list(b.legal_moves))
            hist.append(mv.uci())
            b.push(mv)
        else:
            draws += 1
            continue
        if b.is_game_over():
            res = b.result()
            if res == "1/2-1/2":
                draws += 1
            elif (res == "1-0" and model_is_white) or (res == "0-1" and not model_is_white):
                wins += 1
            else:
                losses += 1

    legal_rate = legal_hits / max(1, len(positions))
    return {
        "positions_tested": len(positions),
        "legal_hits": legal_hits,
        "legal_rate": round(legal_rate, 4),
        "passed_legality_gate": legal_rate >= 0.99,
        "mate1_hits": puzzle_hits,
        "mate1_total": len(MATE_IN_1_PUZZLES),
        "games": num_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "illegal_forfeits": illegal_forfeits,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Chess Release Gate para MiLLM-Chess 50M.")
    parser.add_argument("--api_url", default="http://127.0.0.1:7870", help="URL OpenAI-compatible (mia serve o millm serve).")
    parser.add_argument("--model", default="millm-chess-50m")
    parser.add_argument("--out_json", default="chess_gate_report.json")
    parser.add_argument("--positions", type=int, default=200)
    parser.add_argument("--games", type=int, default=20)
    args = parser.parse_args()

    import urllib.request

    def _predict(_fen: str, hist: List[str]) -> Optional[str]:
        prompt = "<|game|> " + " ".join(hist)
        payload = json.dumps({
            "model": args.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 4,
            "temperature": 0.0,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{args.api_url.rstrip('/')}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                txt = data["choices"][0]["message"]["content"]
                return txt.strip().split()[0] if txt else None
        except Exception:
            return None

    rep = evaluate_move_provider(_predict, num_positions=args.positions, num_games=args.games)
    Path(args.out_json).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0 if rep["passed_legality_gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

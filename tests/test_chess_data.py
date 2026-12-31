"""Pruebas offline para millm_studio/chess_data.py."""

import json
import tempfile
import unittest
from pathlib import Path

from millm_studio.chess_data import (
    build_uci_vocab,
    encode_games_to_bin,
    validate_and_convert_pgn_game,
    validate_uci_game_fallback,
    write_chess_tokenizer,
)


class ChessDataTests(unittest.TestCase):
    def test_uci_vocab_contains_core_moves_and_promotions(self):
        vocab = build_uci_vocab(2048)
        self.assertEqual(len(vocab), 2048)
        for tok in ("<|game|>", "<|white_win|>", "<|black_win|>", "<|draw|>", "e2e4", "e7e5", "g1f3", "e7e8q", "a7b8n"):
            self.assertIn(tok, vocab)

    def test_rejects_low_elo_and_illegal_uci(self):
        low_elo = '[WhiteElo "1200"]\n[BlackElo "1900"]\n[Result "1-0"]\n\ne2e4 e7e5 g1f3 b8c6'
        self.assertIsNone(validate_and_convert_pgn_game(low_elo, min_elo=1800, min_plies=4))

        # Intento ilegal: mover pieza desde casilla vacía (e4e5 en jugada 1)
        self.assertFalse(validate_uci_game_fallback(["e4e5", "e7e5"]))

        # Secuencia válida de ocupación (apertura simétrica corta)
        self.assertTrue(validate_uci_game_fallback(["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"]))

    def test_tokenizer_and_bin_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp) / "chess_tokenizer.json"
            vocab = write_chess_tokenizer(tp, 2048)
            data = json.loads(tp.read_text(encoding="utf-8"))
            self.assertEqual(data["model"]["type"], "WordLevel")
            bp = Path(tmp) / "games.bin"
            games = [("<|white_win|>", ["e2e4", "e7e5", "g1f3", "b8c6"])]
            gc, tc = encode_games_to_bin(games, vocab, bp)
            self.assertEqual(gc, 1)
            self.assertEqual(tc, 7)  # <|game|>, res, 4 moves, <|end|>
            self.assertEqual(bp.stat().st_size, 14)


if __name__ == "__main__":
    unittest.main()

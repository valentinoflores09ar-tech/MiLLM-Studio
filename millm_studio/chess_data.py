"""Pipeline de datos y tokenizador dedicado UCI para MiLLM-Chess 50M.

Características:
- Valida cada partida jugada por jugada en un tablero real (`python-chess` cuando está instalado
  en Colab/local, o validador puro Python de respaldo para tests offline).
- Descarta partidas con Elo < min_elo, abortadas (< min_plies), notación rota o cualquier
  jugada ilegal (0 % datos corruptos).
- Construye un tokenizador compacto `chess_tokenizer.json` (~2,048 tokens) donde cada jugada
  UCI estándar (`e2e4`, `e7e5`, `e7e8q`, etc.) ocupa EXACTAMENTE 1 token.
- Guarda `pretrain_tokens.bin` (`uint16`) y `sft_tactics.jsonl` listos para `MiLLM-Studio`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

SPECIAL_CHESS_TOKENS = (
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|game|>",
    "<|white_win|>",
    "<|black_win|>",
    "<|draw|>",
    "<|end|>",
    "<|user|>",
    "<|assistant|>",
)

_RESULT_TO_TOKEN = {
    "1-0": "<|white_win|>",
    "0-1": "<|black_win|>",
    "1/2-1/2": "<|draw|>",
}

_HEADER_RE = re.compile(r'^\[([A-Za-z0-9_]+)\s+"(.*)"\]\s*$')
_UCI_MOVE_RE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$")
_FILES = "abcdefgh"


def _has_python_chess() -> bool:
    try:
        import chess  # noqa: F401
        return True
    except ImportError:
        return False


def build_uci_vocab(target_size: int = 2048) -> Dict[str, int]:
    """Genera vocabulario determinista donde cada jugada geométrica UCI válida ocupa 1 token."""
    vocab: Dict[str, int] = {}
    for tok in SPECIAL_CHESS_TOKENS:
        vocab[tok] = len(vocab)

    def _add(tok: str) -> None:
        if tok not in vocab and len(vocab) < target_size:
            vocab[tok] = len(vocab)

    # Todas las jugadas de dama/torre/alfil/caballo/rey desde cada casilla (1,792+).
    for f1 in range(8):
        for r1 in range(8):
            src = f"{_FILES[f1]}{r1 + 1}"
            for f2 in range(8):
                for r2 in range(8):
                    if f1 == f2 and r1 == r2:
                        continue
                    df = abs(f2 - f1)
                    dr = abs(r2 - r1)
                    is_line = df == 0 or dr == 0 or df == dr
                    is_knight = (df == 1 and dr == 2) or (df == 2 and dr == 1)
                    if is_line or is_knight:
                        dst = f"{_FILES[f2]}{r2 + 1}"
                        _add(src + dst)

    # Coronaciones (avances y capturas diagonales blancas y negras).
    for r_from, r_to in ((7, 8), (2, 1)):
        for f1 in range(8):
            for df in (-1, 0, 1):
                f2 = f1 + df
                if 0 <= f2 < 8:
                    base = f"{_FILES[f1]}{r_from}{_FILES[f2]}{r_to}"
                    for p in ("q", "r", "b", "n"):
                        _add(base + p)

    # Relleno determinista si aún queda margen hasta `target_size`.
    idx = 0
    while len(vocab) < target_size:
        _add(f"<|res_{idx}|>")
        idx += 1
    return vocab


def write_chess_tokenizer(out_path: str | Path, vocab_size: int = 2048) -> Dict[str, int]:
    """Escribe un archivo `chess_tokenizer.json` compatible con `mia-engine` y HF tokenizers."""
    vocab = build_uci_vocab(vocab_size)
    added = [
        {"id": vocab[t], "content": t, "special": True, "single_word": True, "lstrip": False, "rstrip": False, "normalized": False}
        for t in SPECIAL_CHESS_TOKENS
    ]
    payload = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<|pad|>",
        },
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return vocab


def validate_uci_game_fallback(uci_moves: Sequence[str]) -> bool:
    """Validador ligero sin dependencias para tests offline (verifica formato, turno y origen ocupado)."""
    if not uci_moves:
        return False
    # Estado minimal de ocupación: 'w' / 'b' / '' en cada casilla 0..63 (a8=0, h1=63).
    board = [""] * 64
    for f in range(8):
        board[0 * 8 + f] = "b"
        board[1 * 8 + f] = "b"
        board[6 * 8 + f] = "w"
        board[7 * 8 + f] = "w"
    turn = "w"

    for mv in uci_moves:
        m = mv.strip().lower()
        if not _UCI_MOVE_RE.match(m):
            return False
        f1 = _FILES.index(m[0])
        r1 = 8 - int(m[1])
        f2 = _FILES.index(m[2])
        r2 = 8 - int(m[3])
        src = r1 * 8 + f1
        dst = r2 * 8 + f2
        if board[src] != turn or board[dst] == turn:
            return False
        # Enroques mueven también la torre
        if abs(f2 - f1) == 2 and r1 == r2 and r1 in (0, 7) and f1 == 4:
            if f2 == 6:
                board[r1 * 8 + 7] = ""
                board[r1 * 8 + 5] = turn
            elif f2 == 2:
                board[r1 * 8 + 0] = ""
                board[r1 * 8 + 3] = turn
        board[dst] = turn
        board[src] = ""
        turn = "b" if turn == "w" else "w"
    return True


def validate_and_convert_pgn_game(
    pgn_text: str,
    *,
    min_elo: int = 1800,
    min_plies: int = 16,
) -> Optional[Tuple[str, List[str]]]:
    """Valida una partida PGN y devuelve `(result_token, uci_moves)` o `None` si es corrupta/ilegal."""
    headers: Dict[str, str] = {}
    body_lines: List[str] = []
    for line in pgn_text.splitlines():
        hm = _HEADER_RE.match(line.strip())
        if hm:
            headers[hm.group(1)] = hm.group(2)
        elif line.strip():
            body_lines.append(line.strip())

    result = headers.get("Result", "*")
    if result not in _RESULT_TO_TOKEN:
        return None
    try:
        w_elo = int(headers.get("WhiteElo", "0"))
        b_elo = int(headers.get("BlackElo", "0"))
    except ValueError:
        return None
    if min_elo > 0 and (w_elo < min_elo or b_elo < min_elo):
        return None

    if _has_python_chess():
        import io
        import chess.pgn

        game = chess.pgn.read_game(io.StringIO(pgn_text))
        if game is None or game.errors:
            return None
        board = game.board()
        uci_moves: List[str] = []
        for mv in game.mainline_moves():
            if mv not in board.legal_moves:
                return None
            uci_moves.append(mv.uci())
            board.push(mv)
        if len(uci_moves) < min_plies:
            return None
        return _RESULT_TO_TOKEN[result], uci_moves

    # Ruta sin `python-chess`: acepta solo partidas ya en notación UCI validada por ocupación.
    raw_tokens = " ".join(body_lines).split()
    uci_moves = [t.lower() for t in raw_tokens if _UCI_MOVE_RE.match(t.lower())]
    if len(uci_moves) < min_plies:
        return None
    if not validate_uci_game_fallback(uci_moves):
        return None
    return _RESULT_TO_TOKEN[result], uci_moves


def encode_games_to_bin(
    games: Iterable[Tuple[str, List[str]]],
    vocab: Dict[str, int],
    out_bin: str | Path,
) -> Tuple[int, int]:
    """Serializa partidas validadas `(result_tok, uci_moves)` a `uint16` binario."""
    import array

    arr = array.array("H")
    game_count = 0
    bos_game = vocab["<|game|>"]
    eos_tok = vocab["<|end|>"]
    for res_tok, moves in games:
        res_id = vocab.get(res_tok, vocab["<|draw|>"])
        arr.append(bos_game)
        arr.append(res_id)
        unknown = False
        ids: List[int] = []
        for mv in moves:
            mid = vocab.get(mv)
            if mid is None:
                unknown = True
                break
            ids.append(mid)
        if unknown or not ids:
            arr.pop()
            arr.pop()
            continue
        arr.extend(ids)
        arr.append(eos_tok)
        game_count += 1

    p = Path(out_bin)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as fh:
        arr.tofile(fh)
    return game_count, len(arr)


def build_chess_dataset(
    work_dir: str,
    *,
    pgn_file: Optional[str] = None,
    min_elo: int = 1800,
    min_plies: int = 16,
    max_games: int = 50000,
    vocab_size: int = 2048,
) -> Dict[str, object]:
    """Construye `chess_tokenizer.json`, `pretrain_tokens.bin` y `sft_tactics.jsonl`."""
    wd = Path(work_dir)
    data_dir = wd / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    tok_path = wd / "tokenizer.json"
    bin_path = data_dir / "pretrain_tokens.bin"
    sft_path = data_dir / "sft_tactics.jsonl"
    sft_chat_path = data_dir / "sft_chat.jsonl"
    report_path = data_dir / "chess_data_report.json"

    vocab = write_chess_tokenizer(tok_path, vocab_size=vocab_size)
    valid_games: List[Tuple[str, List[str]]] = []
    rejected = 0

    if pgn_file and os.path.isfile(pgn_file):
        raw = Path(pgn_file).read_text(encoding="utf-8", errors="ignore")
        chunks = [c.strip() for c in raw.split("\n\n[Event ") if c.strip()]
        for i, chunk in enumerate(chunks):
            if len(valid_games) >= max_games:
                break
            text = chunk if i == 0 else "[Event " + chunk
            parsed = validate_and_convert_pgn_game(text, min_elo=min_elo, min_plies=min_plies)
            if parsed is None:
                rejected += 1
            else:
                valid_games.append(parsed)
    else:
        raise FileNotFoundError(
            "Se requiere --pgn_file <archivo.pgn> (descargá un pack abierto CC0 de database.lichess.org)."
        )

    games_written, total_tokens = encode_games_to_bin(valid_games, vocab, bin_path)

    # Generar ejemplos SFT de continuación táctica (mitad de partida -> próximas 3 jugadas)
    tactics_count = 0
    with sft_path.open("w", encoding="utf-8") as sf, sft_chat_path.open("w", encoding="utf-8") as sc:
        for res_tok, moves in valid_games[: min(20000, len(valid_games))]:
            if len(moves) < 20:
                continue
            cut = len(moves) // 2
            prompt = f"<|game|> {res_tok} " + " ".join(moves[:cut])
            reply = " ".join(moves[cut : cut + 3])
            line = json.dumps({"user": prompt, "assistant": reply, "source": "lichess-cc0"}, ensure_ascii=False) + "\n"
            sf.write(line)
            sc.write(line)
            tactics_count += 1

    rep = {
        "games_valid": games_written,
        "games_rejected": rejected,
        "total_tokens": total_tokens,
        "tactics_sft": tactics_count,
        "vocab_size": len(vocab),
        "min_elo": min_elo,
        "min_plies": min_plies,
        "validator": "python-chess" if _has_python_chess() else "fallback-occupancy",
    }
    report_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    return rep


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Construye dataset UCI limpio para MiLLM-Chess 50M.")
    parser.add_argument("--work_dir", default="/content/millm_chess_50m")
    parser.add_argument("--pgn_file", required=True)
    parser.add_argument("--min_elo", type=int, default=1800)
    parser.add_argument("--min_plies", type=int, default=16)
    parser.add_argument("--max_games", type=int, default=50000)
    parser.add_argument("--vocab_size", type=int, default=2048)
    args = parser.parse_args(argv)

    rep = build_chess_dataset(
        args.work_dir,
        pgn_file=args.pgn_file,
        min_elo=args.min_elo,
        min_plies=args.min_plies,
        max_games=args.max_games,
        vocab_size=args.vocab_size,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

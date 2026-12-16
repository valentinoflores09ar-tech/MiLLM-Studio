"""Pipeline de datos en streaming: español + código + datos propios -> uint16 memmap + SFT JSONL."""

import argparse
import json
import os
import random
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .tokenizer_train import train_bpe_tokenizer


SUPPORTED_PROFILES = ("v1", "v2")

DEFAULT_HANDCRAFTED_QA: List[Tuple[str, str]] = [
    ("Hola, ¿quién sos?", "¡Hola! Soy MiLLM-ES, un modelo de lenguaje entrenado desde cero en español y programación. Puedo ayudarte a entender código en Python o JavaScript, resolver ejercicios y explicarte conceptos paso a paso."),
    ("¿Qué diferencia hay entre una lista y un diccionario en Python?", "Una lista guarda elementos ordenados por posición (`0, 1, 2...`), mientras que un diccionario guarda pares `clave: valor`.\n\n```python\nlista = [\"manzana\", \"banana\"]\ndiccionario = {\"nombre\": \"Lucas\", \"nota\": 9}\n```"),
    ("Escribí una función en Python llamada es_palindromo(texto) que ignore espacios y mayúsculas.", "```python\ndef es_palindromo(texto):\n    limpio = \"\".join(c.lower() for c in texto if c != \" \")\n    return limpio == limpio[::-1]\n```"),
    ("Hacé una función en Python que sume los números de una lista.", "```python\ndef sumar_lista(numeros):\n    total = 0\n    for n in numeros:\n        total += n\n    return total\n```"),
    ("¿Cómo hago un botón con contador de clics en HTML y JavaScript?", "```html\n<button id=\"btn\">Clics: 0</button>\n<script>\n  let clics = 0;\n  const btn = document.getElementById(\"btn\");\n  btn.addEventListener(\"click\", () => {\n    clics++;\n    btn.textContent = \"Clics: \" + clics;\n  });\n</script>\n```"),
]

DEFAULT_CASUAL_ANCHORS_ES: List[Tuple[str, str]] = [
    ("¡Buenas! ¿Cómo andás?", "¡Hola! Todo muy bien por acá, listo para charlar o darte una mano con lo que necesites. ¿Vos cómo estás?"),
    ("Che, ¿me tirás una idea rápida para merendar algo rico?", "Unas tostadas con queso crema y mermelada o palta, o un licuado de banana con leche y avena son rápidos, ricos y llevan menos de cinco minutos."),
    ("Hoy estoy medio cansado para estudiar, ¿qué me recomendás?", "Hacé un bloque corto de 20 minutos con un tema fácil y después descansá 5 minutos. A veces arrancar sin presión destraba todo."),
    ("¿Qué hacés si te preguntan algo que no sabés?", "Te lo digo con honestidad en lugar de inventar datos. Si falta contexto, te pido los detalles para responder mejor."),
    ("Contame un dato curioso corto sobre la Tierra.", "Aunque no lo sintamos, la Tierra gira sobre su propio eje a unos 1.670 km/h en el ecuador mientras orbita alrededor del Sol."),
    ("¿Me saludás con buena onda para arrancar la mañana?", "¡Buen día! Ojalá tengas una jornada tranquila y productiva. Si necesitás ordenar ideas o resolver código, acá estoy."),
    ("¿Cuál es la diferencia entre mate amargo y dulce?", "El mate amargo se ceba solo con yerba y agua caliente, resaltando el sabor natural; al mate dulce se le agrega azúcar, miel o edulcorante."),
    ("Gracias por la ayuda, nos vemos después.", "¡De nada! Cuando necesites otra mano, volvemos a charlar. ¡Que tengas un excelente día!"),
]


def extract_chat_pairs_from_messages(messages: Sequence[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """Extrae pares (user, assistant) desde listas de mensajes estilo OpenAI o ShareGPT."""
    pairs: List[Tuple[str, str]] = []
    pending_user: Optional[str] = None
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or msg.get("from") or "").strip().lower()
        text = str(msg.get("content") if msg.get("content") is not None else (msg.get("value") or "")).strip()
        if not text:
            continue
        if role in ("user", "human", "prompter"):
            pending_user = text
        elif role in ("assistant", "gpt", "bot"):
            if pending_user:
                pairs.append((pending_user, text))
                pending_user = None
    return pairs


def extract_oasst_es_pairs(
    rows: Iterable[Dict[str, Any]],
    max_pairs: int = 12000,
) -> List[Tuple[str, str]]:
    """Reconstruye pares (prompter, mejor respuesta assistant) filtrados a español en OASST1/2."""
    by_id: Dict[str, Dict[str, Any]] = {}
    assistants_by_parent: Dict[str, List[Tuple[int, str]]] = {}

    for row in rows:
        if not isinstance(row, dict):
            continue
        if str(row.get("lang") or "").strip().lower() != "es":
            continue
        if row.get("deleted"):
            continue
        if row.get("review_result") is False:
            continue
        msg_id = str(row.get("message_id") or "").strip()
        text = str(row.get("text") or "").strip()
        role = str(row.get("role") or "").strip().lower()
        if not msg_id or not text:
            continue
        by_id[msg_id] = {"role": role, "text": text}
        if role == "assistant":
            parent_id = str(row.get("parent_id") or "").strip()
            if parent_id:
                raw_rank = row.get("rank")
                rank = int(raw_rank) if isinstance(raw_rank, int) and not isinstance(raw_rank, bool) else 999
                assistants_by_parent.setdefault(parent_id, []).append((rank, text))

    pairs: List[Tuple[str, str]] = []
    for parent_id, replies in assistants_by_parent.items():
        parent = by_id.get(parent_id)
        if not parent or parent["role"] != "prompter":
            continue
        replies.sort(key=lambda item: item[0])
        pairs.append((parent["text"], replies[0][1]))
        if max_pairs > 0 and len(pairs) >= max_pairs:
            break
    return pairs


def build_datasets(
    work_dir: str = "/content/mi_llm",
    wiki_mb: int = 220,
    vocab_size: int = 16384,
    custom_jsonl: Optional[str] = None,
    profile: str = "v1",
):
    if profile not in SUPPORTED_PROFILES:
        raise ValueError(f"Perfil '{profile}' no soportado. Usa uno de: {SUPPORTED_PROFILES}.")

    import numpy as np
    from datasets import load_dataset

    data_dir = os.path.join(work_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    raw_path = os.path.join(data_dir, "pretrain_raw.txt")
    tok_es_path = os.path.join(data_dir, "tok_es.txt")
    tok_code_path = os.path.join(data_dir, "tok_code.txt")
    sft_path = os.path.join(data_dir, "sft_chat.jsonl")
    tok_path = os.path.join(work_dir, "tokenizer.json")
    bin_path = os.path.join(data_dir, "pretrain_tokens.bin")

    sft_pairs = []
    tok_es_limit = 45 * 1024 * 1024
    tok_code_limit = 45 * 1024 * 1024
    wiki_target = wiki_mb * 1024 * 1024

    with open(raw_path, "w", encoding="utf-8") as f_raw, \
         open(tok_es_path, "w", encoding="utf-8") as f_tok_es, \
         open(tok_code_path, "w", encoding="utf-8") as f_tok_code:

        es_bytes = 0
        code_bytes = 0

        def write_doc(text: str, kind: str) -> int:
            nonlocal es_bytes, code_bytes
            clean = text.strip()
            if not clean:
                return 0
            block = clean + "\n<|eos|>\n"
            f_raw.write(block)
            n = len(block.encode("utf-8"))
            if kind == "es" and es_bytes < tok_es_limit:
                f_tok_es.write(block)
                es_bytes += n
            elif kind == "code" and code_bytes < tok_code_limit:
                f_tok_code.write(block)
                code_bytes += n
            return n

        if profile == "v1":
            print(f">>> [perfil v1] Descargando Wikipedia ES hasta {wiki_mb} MB...", flush=True)
            wiki_ds = load_dataset("wikimedia/wikipedia", "20231101.es", split="train", streaming=True)
            w_bytes = 0
            for row in wiki_ds:
                txt = (row.get("text") or "").strip()
                if len(txt) < 250:
                    continue
                title = (row.get("title") or "").strip()
                w_bytes += write_doc(f"{title}\n{txt}" if title else txt, "es")
                if w_bytes >= wiki_target:
                    break

            for row in load_dataset("FreedomIntelligence/alpaca-gpt4-spanish", split="train", streaming=True):
                convs = row.get("conversations") or []
                if len(convs) >= 2:
                    u = (convs[0].get("value") or "").strip()
                    a = (convs[1].get("value") or "").strip()
                    if u and a:
                        write_doc(f"<|user|>\n{u}\n<|assistant|>\n{a}\n<|end|>", "es")
                        sft_pairs.append({"user": u, "assistant": a, "source": "alpaca-gpt4-es"})
                        if len(sft_pairs) >= 24000:
                            break

            for idx, row in enumerate(load_dataset("bertin-project/alpaca-spanish", split="train", streaming=True)):
                if idx >= 20000:
                    break
                inst = (row.get("instruction") or "").strip()
                inp = (row.get("input") or "").strip()
                out = (row.get("output") or "").strip()
                if inst and out:
                    u = f"{inst}\n\nEntrada:\n{inp}" if inp else inst
                    write_doc(f"<|user|>\n{u}\n<|assistant|>\n{out}\n<|end|>", "es")
                    sft_pairs.append({"user": u, "assistant": out, "source": "bertin-es"})
        else:
            fw_target = int(wiki_target * 0.75)
            wiki_rem_target = max(0, wiki_target - fw_target)
            print(f">>> [perfil v2] Descargando FineWeb-2 (spa_Latn) + Wikipedia ES ({wiki_mb} MB total)...", flush=True)
            fw_bytes = 0
            for row in load_dataset("HuggingFaceFW/fineweb-2", "spa_Latn", split="train", streaming=True):
                txt = (row.get("text") or "").strip()
                if len(txt) < 250:
                    continue
                fw_bytes += write_doc(txt, "es")
                if fw_bytes >= fw_target:
                    break

            w_bytes = 0
            for row in load_dataset("wikimedia/wikipedia", "20231101.es", split="train", streaming=True):
                if w_bytes >= wiki_rem_target:
                    break
                txt = (row.get("text") or "").strip()
                if len(txt) < 250:
                    continue
                title = (row.get("title") or "").strip()
                w_bytes += write_doc(f"{title}\n{txt}" if title else txt, "es")

            uc_count = 0
            for row in load_dataset("latam-gpt/es-ultrachat", split="train", streaming=True):
                for u, a in extract_chat_pairs_from_messages(row.get("messages") or []):
                    write_doc(f"<|user|>\n{u}\n<|assistant|>\n{a}\n<|end|>", "es")
                    sft_pairs.append({"user": u, "assistant": a, "source": "es-ultrachat"})
                    uc_count += 1
                    if uc_count >= 24000:
                        break
                if uc_count >= 24000:
                    break

            sm_count = 0
            for row in load_dataset("latam-gpt/es-smoltalk", split="train", streaming=True):
                for u, a in extract_chat_pairs_from_messages(row.get("messages") or []):
                    write_doc(f"<|user|>\n{u}\n<|assistant|>\n{a}\n<|end|>", "es")
                    sft_pairs.append({"user": u, "assistant": a, "source": "es-smoltalk"})
                    sm_count += 1
                    if sm_count >= 24000:
                        break
                if sm_count >= 24000:
                    break

            for ds_id, src_tag in (
                ("OpenAssistant/oasst1", "oasst1-es"),
                ("OpenAssistant/oasst2", "oasst2-es"),
            ):
                oasst_pairs = extract_oasst_es_pairs(
                    load_dataset(ds_id, split="train", streaming=True),
                    max_pairs=10000,
                )
                for u, a in oasst_pairs:
                    write_doc(f"<|user|>\n{u}\n<|assistant|>\n{a}\n<|end|>", "es")
                    sft_pairs.append({"user": u, "assistant": a, "source": src_tag})

            casual_count = 0
            for row in load_dataset("mariagrandury/SpanishCasualChat", split="train", streaming=True):
                q = (row.get("question") or "").strip()
                a = (row.get("answer") or "").strip()
                if q and a:
                    for _ in range(3):
                        write_doc(f"<|user|>\n{q}\n<|assistant|>\n{a}\n<|end|>", "es")
                        sft_pairs.append({"user": q, "assistant": a, "source": "spanish-casual-chat"})
                    casual_count += 1
                    if casual_count >= 5000:
                        break

        for idx, row in enumerate(load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)):
            inst = (row.get("instruction") or "").strip()
            inp = (row.get("input") or "").strip()
            out = (row.get("output") or "").strip()
            if inst and out:
                u = f"{inst}\n\nInput:\n{inp}" if inp else inst
                a = out if "```" in out else f"```python\n{out}\n```"
                write_doc(f"<|user|>\n{u}\n<|assistant|>\n{a}\n<|end|>", "code")
                if idx < 12000:
                    sft_pairs.append({"user": u, "assistant": a, "source": "python-18k"})

        for idx, row in enumerate(load_dataset("sahil2801/CodeAlpaca-20k", split="train", streaming=True)):
            inst = (row.get("instruction") or "").strip()
            inp = (row.get("input") or "").strip()
            out = (row.get("output") or "").strip()
            if inst and out:
                u = f"{inst}\n\nInput:\n{inp}" if inp else inst
                write_doc(f"<|user|>\n{u}\n<|assistant|>\n{out}\n<|end|>", "code")
                if idx < 8000:
                    sft_pairs.append({"user": u, "assistant": out, "source": "codealpaca-20k"})

        for idx, row in enumerate(load_dataset("TokenBender/code_instructions_122k_alpaca_style", split="train", streaming=True)):
            if idx >= 70000:
                break
            inst = (row.get("instruction") or "").strip()
            inp = (row.get("input") or "").strip()
            out = (row.get("output") or "").strip()
            if inst and out:
                u = f"{inst}\n\nInput:\n{inp}" if inp else inst
                write_doc(f"<|user|>\n{u}\n<|assistant|>\n{out}\n<|end|>", "code")
                if idx < 20000:
                    sft_pairs.append({"user": u, "assistant": out, "source": "tokenbender-code"})

        for idx, row in enumerate(load_dataset("nickrosh/Evol-Instruct-Code-80k-v1", split="train", streaming=True)):
            if idx >= 35000:
                break
            inst = (row.get("instruction") or "").strip()
            out = (row.get("output") or "").strip()
            if inst and out:
                write_doc(f"<|user|>\n{inst}\n<|assistant|>\n{out}\n<|end|>", "code")
                if idx < 12000:
                    sft_pairs.append({"user": inst, "assistant": out, "source": "evol-code"})

        for _ in range(15):
            for u, a in DEFAULT_HANDCRAFTED_QA:
                write_doc(f"<|user|>\n{u}\n<|assistant|>\n{a}\n<|end|>", "es")
                sft_pairs.append({"user": u, "assistant": a, "source": "handcrafted-es"})
            if profile == "v2":
                for u, a in DEFAULT_CASUAL_ANCHORS_ES:
                    write_doc(f"<|user|>\n{u}\n<|assistant|>\n{a}\n<|end|>", "es")
                    sft_pairs.append({"user": u, "assistant": a, "source": "casual-anchors-es"})

        if custom_jsonl and os.path.exists(custom_jsonl):
            with open(custom_jsonl, "r", encoding="utf-8") as cf:
                for line in cf:
                    obj = json.loads(line)
                    u = (obj.get("user") or "").strip()
                    a = (obj.get("assistant") or "").strip()
                    if u and a:
                        for _ in range(10):
                            write_doc(f"<|user|>\n{u}\n<|assistant|>\n{a}\n<|end|>", "es")
                            sft_pairs.append({"user": u, "assistant": a, "source": "custom"})

    random.Random(42).shuffle(sft_pairs)
    with open(sft_path, "w", encoding="utf-8") as sf:
        for row in sft_pairs:
            sf.write(json.dumps(row, ensure_ascii=False) + "\n")

    tok = train_bpe_tokenizer([tok_es_path, tok_code_path], tok_path, vocab_size=vocab_size)
    eos_id = tok.token_to_id("<|eos|>")

    total_tokens = 0
    buf: List[str] = []
    with open(raw_path, "r", encoding="utf-8") as f_in, open(bin_path, "wb") as f_out:
        cur: List[str] = []
        for line in f_in:
            if line == "<|eos|>\n":
                doc = "".join(cur).strip()
                cur = []
                if doc:
                    buf.append(doc)
                if len(buf) >= 2048:
                    ids_flat = []
                    for enc in tok.encode_batch(buf):
                        ids_flat.extend(enc.ids)
                        ids_flat.append(eos_id)
                    np.asarray(ids_flat, dtype=np.uint16).tofile(f_out)
                    total_tokens += len(ids_flat)
                    buf = []
            else:
                cur.append(line)
        if cur:
            doc = "".join(cur).strip()
            if doc:
                buf.append(doc)
        if buf:
            ids_flat = []
            for enc in tok.encode_batch(buf):
                ids_flat.extend(enc.ids)
                ids_flat.append(eos_id)
            np.asarray(ids_flat, dtype=np.uint16).tofile(f_out)
            total_tokens += len(ids_flat)

    for tmp in (raw_path, tok_es_path, tok_code_path):
        if os.path.exists(tmp):
            os.remove(tmp)

    print(f">>> Dataset listo: {total_tokens:,} tokens ({bin_path}) | {len(sft_pairs):,} SFT ({sft_path})", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Construye datasets y tokenizador BPE para MiLLM-Studio.")
    parser.add_argument("--work_dir", default="/content/mi_llm")
    parser.add_argument("--wiki_mb", type=int, default=220)
    parser.add_argument("--vocab_size", type=int, default=16384)
    parser.add_argument("--custom_jsonl", default=None)
    parser.add_argument(
        "--profile",
        choices=list(SUPPORTED_PROFILES),
        default="v1",
        help="Perfil de fuentes (v1 clásico o v2 con FineWeb-2 spa_Latn, UltraChat/SmolTalk ES, OASST1/2 y chat casual).",
    )
    args, _ = parser.parse_known_args(argv)
    build_datasets(args.work_dir, args.wiki_mb, args.vocab_size, args.custom_jsonl, profile=args.profile)


if __name__ == "__main__":
    main()

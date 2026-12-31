"""Pipeline de datos en streaming: español + código + datos propios -> uint16 memmap + SFT JSONL."""

import argparse
import hashlib
import json
import math
import os
import random
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import zlib

from .data_audit import DataAuditTracker, classify_text_issue, filter_jsonl_pairs, oasst_row_passes_labels
from .tokenizer_train import train_bpe_tokenizer


SUPPORTED_PROFILES = ("v1", "v2", "v3")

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
    *,
    strict_labels: bool = False,
    audit: Optional[DataAuditTracker] = None,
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
        if strict_labels:
            ok_lbl, lbl_reason = oasst_row_passes_labels(row)
            if not ok_lbl:
                if audit is not None:
                    audit.record_rejection("oasst-es", lbl_reason or "oasst_label")
                continue
        msg_id = str(row.get("message_id") or "").strip()
        text = str(row.get("text") or "").strip()
        role = str(row.get("role") or "").strip().lower()
        if not msg_id or not text:
            continue
        if audit is not None:
            r_issue = classify_text_issue(text, min_chars=3)
            if r_issue is not None:
                audit.record_rejection("oasst-es", r_issue)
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


def should_route_to_heldout(
    clean_text: str,
    kind: str,
    val_es_bytes: int,
    val_code_bytes: int,
    val_es_limit: int,
    val_code_limit: int,
    modulo: int = 50,
) -> bool:
    """Decide determinísticamente si un documento va al split held-out sin tocar train/SFT."""
    if modulo <= 0 or not clean_text:
        return False
    rem = (val_es_limit - val_es_bytes) if kind == "es" else (val_code_limit - val_code_bytes)
    if rem <= 0:
        return False
    return (zlib.crc32(clean_text.encode("utf-8")) % modulo) == 0


def _encode_eos_file(raw_txt_path: str, tok: Any, out_bin_path: str, eos_id: int) -> Tuple[int, List[int], int]:
    """Tokeniza un archivo delimitado por '<|eos|>\\n' a memmap uint16 y devuelve (total_tokens, sample_ids, docs)."""
    import numpy as np

    total_tokens = 0
    doc_count = 0
    buf: List[str] = []
    all_val_ids: List[int] = []

    def _flush_batch(batch: List[str], fh_out) -> None:
        nonlocal total_tokens
        ids_flat: List[int] = []
        for enc in tok.encode_batch(batch):
            ids_flat.extend(enc.ids)
            ids_flat.append(eos_id)
        if ids_flat:
            np.asarray(ids_flat, dtype=np.uint16).tofile(fh_out)
            total_tokens += len(ids_flat)
            if total_tokens <= 2_000_000:
                all_val_ids.extend(ids_flat)

    with open(raw_txt_path, "r", encoding="utf-8") as f_in, open(out_bin_path, "wb") as f_out:
        cur: List[str] = []
        for line in f_in:
            if line == "<|eos|>\n":
                doc = "".join(cur).strip()
                cur = []
                if doc:
                    buf.append(doc)
                    doc_count += 1
                if len(buf) >= 2048:
                    _flush_batch(buf, f_out)
                    buf = []
            else:
                cur.append(line)
        if cur:
            doc = "".join(cur).strip()
            if doc:
                buf.append(doc)
                doc_count += 1
        if buf:
            _flush_batch(buf, f_out)
    return total_tokens, all_val_ids, doc_count


def tokenize_heldout_file(
    val_raw_path: str,
    tok: Any,
    val_bin_path: str,
    meta_path: str,
    val_es_bytes: int,
    val_code_bytes: int,
    val_docs: int,
    vocab_size: int,
    profile: str,
) -> Dict[str, Any]:
    """Tokeniza val_heldout.txt -> val_tokens.bin y genera val_meta.json con bytes UTF-8 reales."""
    eos_id = tok.token_to_id("<|eos|>")
    total_tokens, val_ids, parsed_docs = _encode_eos_file(val_raw_path, tok, val_bin_path, eos_id)
    decoded_bytes = 0
    if val_ids:
        decoded_bytes = len(tok.decode(val_ids, skip_special_tokens=False).encode("utf-8"))
        if len(val_ids) < total_tokens and val_ids:
            decoded_bytes = int(round(decoded_bytes * (total_tokens / float(len(val_ids)))))
    raw_bytes = int(val_es_bytes + val_code_bytes)
    utf8_bytes = decoded_bytes if decoded_bytes > 0 else max(1, raw_bytes)
    bytes_per_token = float(utf8_bytes) / float(max(1, total_tokens))
    meta = {
        "val_tokens": int(total_tokens),
        "val_utf8_bytes": int(utf8_bytes),
        "val_raw_bytes": raw_bytes,
        "bytes_per_token": round(bytes_per_token, 6),
        "val_es_bytes": int(val_es_bytes),
        "val_code_bytes": int(val_code_bytes),
        "val_docs": int(val_docs or parsed_docs),
        "vocab_size": int(vocab_size),
        "profile": profile,
    }
    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump(meta, mf, ensure_ascii=False, indent=2)
    return meta


def write_shards_from_bin(
    bin_path: str,
    shards_dir: str,
    shard_mb: int = 256,
    *,
    tokens_per_shard: Optional[int] = None,
) -> Dict[str, Any]:
    """Divide `pretrain_tokens.bin` en shards `shard_NNNN.bin` (`uint16`) + `shards_manifest.json`."""
    import numpy as np

    os.makedirs(shards_dir, exist_ok=True)
    mm = np.memmap(bin_path, dtype=np.uint16, mode="r")
    total_tokens = int(len(mm))
    step = int(tokens_per_shard) if tokens_per_shard and tokens_per_shard > 0 else max(1, (int(shard_mb) * 1024 * 1024) // 2)
    shards: List[Dict[str, Any]] = []
    start = 0
    idx = 0
    while start < total_tokens:
        end = min(total_tokens, start + step)
        name = f"shard_{idx:04d}.bin"
        out_p = os.path.join(shards_dir, name)
        np.asarray(mm[start:end], dtype=np.uint16).tofile(out_p)
        shards.append(
            {
                "index": idx,
                "file": name,
                "tokens": int(end - start),
                "bytes": int((end - start) * 2),
            }
        )
        start = end
        idx += 1

    manifest = {
        "schema_version": 1,
        "dtype": "uint16",
        "total_tokens": total_tokens,
        "shard_mb": int(shard_mb),
        "num_shards": len(shards),
        "shards": shards,
    }
    manifest_path = os.path.join(shards_dir, "shards_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, ensure_ascii=False, indent=2)
    if getattr(mm, "_mmap", None) is not None:
        mm._mmap.close()
    return manifest


def build_datasets(
    work_dir: str = "/content/mi_llm",
    wiki_mb: int = 220,
    vocab_size: int = 16384,
    custom_jsonl: Optional[str] = None,
    profile: str = "v1",
    val_mb: float = 2.0,
    dedup: bool = True,
    es_mb: int = 60,
    code_mb: int = 60,
    sft_per_source: int = 30000,
    oasst_max: int = 12000,
    casual_max: int = 6000,
    code_sft_max: int = 60000,
    shard_mb: int = 0,
):
    if profile not in SUPPORTED_PROFILES:
        raise ValueError(f"Perfil '{profile}' no soportado. Usa uno de: {SUPPORTED_PROFILES}.")
    if isinstance(val_mb, bool) or not math.isfinite(float(val_mb)) or float(val_mb) < 0.0:
        raise ValueError(f"val_mb debe ser finito y >= 0 (recibido: {val_mb!r}).")
    if int(es_mb) < 1 or int(code_mb) < 1:
        raise ValueError(f"es_mb y code_mb deben ser >= 1 (recibido: {es_mb!r}, {code_mb!r}).")
    if min(int(sft_per_source), int(oasst_max), int(casual_max), int(code_sft_max)) < 1:
        raise ValueError(
            "sft_per_source, oasst_max, casual_max y code_sft_max deben ser >= 1 "
            f"(recibido: {sft_per_source!r}, {oasst_max!r}, {casual_max!r}, {code_sft_max!r})."
        )

    import numpy as np
    from datasets import load_dataset

    data_dir = os.path.join(work_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    raw_path = os.path.join(data_dir, "pretrain_raw.txt")
    tok_es_path = os.path.join(data_dir, "tok_es.txt")
    tok_code_path = os.path.join(data_dir, "tok_code.txt")
    val_raw_path = os.path.join(data_dir, "val_heldout.txt")
    val_bin_path = os.path.join(data_dir, "val_tokens.bin")
    val_meta_path = os.path.join(data_dir, "val_meta.json")
    sft_path = os.path.join(data_dir, "sft_chat.jsonl")
    tok_path = os.path.join(work_dir, "tokenizer.json")
    bin_path = os.path.join(data_dir, "pretrain_tokens.bin")

    sft_pairs = []
    seen_docs = set()
    seen_sft = set()
    audit = DataAuditTracker() if profile == "v3" else None
    tok_es_limit = int(es_mb) * 1024 * 1024
    tok_code_limit = int(code_mb) * 1024 * 1024
    wiki_target = wiki_mb * 1024 * 1024
    val_target_bytes = int(round(float(val_mb) * 1024 * 1024))
    val_es_limit = val_target_bytes // 2
    val_code_limit = val_target_bytes - val_es_limit
    chat_cap = int(sft_per_source)
    oasst_cap = int(oasst_max)
    casual_cap = int(casual_max)
    code_scale = max(1.0, float(code_sft_max) / 52000.0)
    py_cap = max(1, int(round(12000 * code_scale)))
    codealpaca_cap = max(1, int(round(8000 * code_scale)))
    tokenbender_cap = max(1, int(round(20000 * code_scale)))
    tokenbender_scan = max(tokenbender_cap, int(round(70000 * code_scale)))
    evol_cap = max(1, int(round(12000 * code_scale)))
    evol_scan = max(evol_cap, int(round(35000 * code_scale)))
    bertin_scan = max(1, int(round(20000 * (chat_cap / 24000.0))))

    with open(raw_path, "w", encoding="utf-8") as f_raw, \
         open(tok_es_path, "w", encoding="utf-8") as f_tok_es, \
         open(tok_code_path, "w", encoding="utf-8") as f_tok_code, \
         open(val_raw_path, "w", encoding="utf-8") as f_val:

        es_bytes = 0
        code_bytes = 0
        val_es_bytes = 0
        val_code_bytes = 0
        val_docs = 0

        def write_doc(text: str, kind: str, allow_val: bool = True, dedup_check: bool = False, source: str = "corpus") -> int:
            nonlocal es_bytes, code_bytes, val_es_bytes, val_code_bytes, val_docs
            clean = text.strip()
            if not clean:
                return 0
            if audit is not None and not audit.check_doc(clean, source, is_code=(kind == "code"), min_chars=8):
                return 0
            if dedup and dedup_check:
                dkey = hashlib.sha1(clean.encode("utf-8")).hexdigest()
                if dkey in seen_docs:
                    return 0
                seen_docs.add(dkey)
            block = clean + "\n<|eos|>\n"
            n = len(block.encode("utf-8"))
            if allow_val and val_target_bytes > 0 and should_route_to_heldout(
                clean, kind, val_es_bytes, val_code_bytes, val_es_limit, val_code_limit
            ):
                f_val.write(block)
                val_docs += 1
                if kind == "es":
                    val_es_bytes += n
                else:
                    val_code_bytes += n
                return 0

            f_raw.write(block)
            if kind == "es" and es_bytes < tok_es_limit:
                f_tok_es.write(block)
                es_bytes += n
            elif kind == "code" and code_bytes < tok_code_limit:
                f_tok_code.write(block)
                code_bytes += n
            return n

        def write_sft_doc(
            u: str,
            a: str,
            source: str,
            kind: str,
            allow_val: bool = True,
            dedup_check: bool = False,
        ) -> bool:
            if audit is not None and not audit.check_pair(u, a, source, is_code=(kind == "code"), min_chars=2):
                return False
            if dedup and dedup_check:
                skey = hashlib.sha1(f"{u}\x00{a}".encode("utf-8")).hexdigest()
                if skey in seen_sft:
                    return False
                seen_sft.add(skey)
            doc_str = f"<|user|>\n{u}\n<|assistant|>\n{a}\n<|end|>"
            n_written = write_doc(doc_str, kind, allow_val=allow_val, dedup_check=dedup_check, source=source)
            if n_written == 0:
                return False
            sft_pairs.append({"user": u, "assistant": a, "source": source})
            return True

        if profile == "v1":
            print(f">>> [perfil v1] Descargando Wikipedia ES hasta {wiki_mb} MB...", flush=True)
            wiki_ds = load_dataset("wikimedia/wikipedia", "20231101.es", split="train", streaming=True)
            w_bytes = 0
            for row in wiki_ds:
                txt = (row.get("text") or "").strip()
                if len(txt) < 250:
                    continue
                title = (row.get("title") or "").strip()
                w_bytes += write_doc(f"{title}\n{txt}" if title else txt, "es", dedup_check=True)
                if w_bytes >= wiki_target:
                    break

            alpaca_count = 0
            for row in load_dataset("FreedomIntelligence/alpaca-gpt4-spanish", split="train", streaming=True):
                convs = row.get("conversations") or []
                if len(convs) >= 2:
                    u = (convs[0].get("value") or "").strip()
                    a = (convs[1].get("value") or "").strip()
                    if u and a:
                        if write_sft_doc(u, a, "alpaca-gpt4-es", "es", dedup_check=True):
                            alpaca_count += 1
                        if alpaca_count >= chat_cap:
                            break

            for idx, row in enumerate(load_dataset("bertin-project/alpaca-spanish", split="train", streaming=True)):
                if idx >= bertin_scan:
                    break
                inst = (row.get("instruction") or "").strip()
                inp = (row.get("input") or "").strip()
                out = (row.get("output") or "").strip()
                if inst and out:
                    u = f"{inst}\n\nEntrada:\n{inp}" if inp else inst
                    write_sft_doc(u, out, "bertin-es", "es", dedup_check=True)
        else:
            fw_target = int(wiki_target * 0.75)
            wiki_rem_target = max(0, wiki_target - fw_target)
            print(f">>> [perfil v2] Descargando FineWeb-2 (spa_Latn) + Wikipedia ES ({wiki_mb} MB total)...", flush=True)
            fw_bytes = 0
            for row in load_dataset("HuggingFaceFW/fineweb-2", "spa_Latn", split="train", streaming=True):
                txt = (row.get("text") or "").strip()
                if len(txt) < 250:
                    continue
                fw_bytes += write_doc(txt, "es", dedup_check=True)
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
                w_bytes += write_doc(f"{title}\n{txt}" if title else txt, "es", dedup_check=True)

            uc_count = 0
            for row in load_dataset("latam-gpt/es-ultrachat", split="train", streaming=True):
                for u, a in extract_chat_pairs_from_messages(row.get("messages") or []):
                    if write_sft_doc(u, a, "es-ultrachat", "es", dedup_check=True):
                        uc_count += 1
                    if uc_count >= chat_cap:
                        break
                if uc_count >= chat_cap:
                    break

            sm_count = 0
            for row in load_dataset("latam-gpt/es-smoltalk", split="train", streaming=True):
                for u, a in extract_chat_pairs_from_messages(row.get("messages") or []):
                    if write_sft_doc(u, a, "es-smoltalk", "es", dedup_check=True):
                        sm_count += 1
                    if sm_count >= chat_cap:
                        break
                if sm_count >= chat_cap:
                    break

            for ds_id, src_tag in (
                ("OpenAssistant/oasst1", "oasst1-es"),
                ("OpenAssistant/oasst2", "oasst2-es"),
            ):
                oasst_pairs = extract_oasst_es_pairs(
                    load_dataset(ds_id, split="train", streaming=True),
                    max_pairs=oasst_cap,
                    strict_labels=(profile == "v3"),
                    audit=audit,
                )
                for u, a in oasst_pairs:
                    write_sft_doc(u, a, src_tag, "es", dedup_check=True)

            casual_count = 0
            for row in load_dataset("mariagrandury/SpanishCasualChat", split="train", streaming=True):
                q = (row.get("question") or "").strip()
                a = (row.get("answer") or "").strip()
                if q and a:
                    if not write_sft_doc(
                        q, a, "spanish-casual-chat", "es", allow_val=True, dedup_check=True
                    ):
                        continue
                    # Solo repetir en v2; en v3 eliminamos la repetición ciega 3x que amplificaba ruido.
                    if profile == "v2":
                        for _ in range(2):
                            write_sft_doc(q, a, "spanish-casual-chat", "es", allow_val=False, dedup_check=False)
                    casual_count += 1
                    if casual_count >= casual_cap:
                        break

        py_count = 0
        for idx, row in enumerate(load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)):
            inst = (row.get("instruction") or "").strip()
            inp = (row.get("input") or "").strip()
            out = (row.get("output") or "").strip()
            if inst and out:
                u = f"{inst}\n\nInput:\n{inp}" if inp else inst
                a = out if "```" in out else f"```python\n{out}\n```"
                doc_str = f"<|user|>\n{u}\n<|assistant|>\n{a}\n<|end|>"
                if write_doc(doc_str, "code", allow_val=True, dedup_check=True) > 0 and py_count < py_cap:
                    sft_pairs.append({"user": u, "assistant": a, "source": "python-18k"})
                    py_count += 1
                if py_count >= py_cap:
                    break

        codealpaca_count = 0
        for idx, row in enumerate(load_dataset("sahil2801/CodeAlpaca-20k", split="train", streaming=True)):
            inst = (row.get("instruction") or "").strip()
            inp = (row.get("input") or "").strip()
            out = (row.get("output") or "").strip()
            if inst and out:
                u = f"{inst}\n\nInput:\n{inp}" if inp else inst
                doc_str = f"<|user|>\n{u}\n<|assistant|>\n{out}\n<|end|>"
                if write_doc(doc_str, "code", allow_val=True, dedup_check=True) > 0 and codealpaca_count < codealpaca_cap:
                    sft_pairs.append({"user": u, "assistant": out, "source": "codealpaca-20k"})
                    codealpaca_count += 1
                if codealpaca_count >= codealpaca_cap:
                    break

        tb_count = 0
        for idx, row in enumerate(load_dataset("TokenBender/code_instructions_122k_alpaca_style", split="train", streaming=True)):
            if idx >= tokenbender_scan or tb_count >= tokenbender_cap:
                break
            inst = (row.get("instruction") or "").strip()
            inp = (row.get("input") or "").strip()
            out = (row.get("output") or "").strip()
            if inst and out:
                u = f"{inst}\n\nInput:\n{inp}" if inp else inst
                doc_str = f"<|user|>\n{u}\n<|assistant|>\n{out}\n<|end|>"
                if write_doc(doc_str, "code", allow_val=True, dedup_check=True) > 0:
                    sft_pairs.append({"user": u, "assistant": out, "source": "tokenbender-code"})
                    tb_count += 1

        evol_count = 0
        for idx, row in enumerate(load_dataset("nickrosh/Evol-Instruct-Code-80k-v1", split="train", streaming=True)):
            if idx >= evol_scan or evol_count >= evol_cap:
                break
            inst = (row.get("instruction") or "").strip()
            out = (row.get("output") or "").strip()
            if inst and out:
                doc_str = f"<|user|>\n{inst}\n<|assistant|>\n{out}\n<|end|>"
                if write_doc(doc_str, "code", allow_val=True, dedup_check=True) > 0:
                    sft_pairs.append({"user": inst, "assistant": out, "source": "evol-code"})
                    evol_count += 1

        for _ in range(15):
            for u, a in DEFAULT_HANDCRAFTED_QA:
                write_sft_doc(u, a, "handcrafted-es", "es", allow_val=False)
            if profile in ("v2", "v3"):
                for u, a in DEFAULT_CASUAL_ANCHORS_ES:
                    write_sft_doc(u, a, "casual-anchors-es", "es", allow_val=False)

        if custom_jsonl and os.path.exists(custom_jsonl):
            with open(custom_jsonl, "r", encoding="utf-8") as cf:
                for line in cf:
                    obj = json.loads(line)
                    u = (obj.get("user") or "").strip()
                    a = (obj.get("assistant") or "").strip()
                    if u and a:
                        for _ in range(10):
                            write_sft_doc(u, a, "custom", "es", allow_val=False)

    if audit is not None:
        sft_pairs = filter_jsonl_pairs(sft_pairs, audit)
        audit_report_path = os.path.join(data_dir, "data_audit_report.json")
        rep = audit.write_json(audit_report_path)
        print(
            f">>> Auditoria v3: aceptados={rep['total_accepted']:,} | rechazados={rep['total_rejected']:,} "
            f"| tasa={rep['rejection_rate']:.4f} -> {audit_report_path}",
            flush=True,
        )

    random.Random(42).shuffle(sft_pairs)
    with open(sft_path, "w", encoding="utf-8") as sf:
        for row in sft_pairs:
            sf.write(json.dumps(row, ensure_ascii=False) + "\n")

    tok = train_bpe_tokenizer([tok_es_path, tok_code_path], tok_path, vocab_size=vocab_size)
    eos_id = tok.token_to_id("<|eos|>")

    total_tokens, _, _ = _encode_eos_file(raw_path, tok, bin_path, eos_id)
    shard_summary = ""
    if int(shard_mb) > 0 and os.path.isfile(bin_path):
        shards_dir = os.path.join(data_dir, "shards")
        manifest = write_shards_from_bin(bin_path, shards_dir, shard_mb=int(shard_mb))
        shard_summary = f" | {manifest['num_shards']} shards <= {int(shard_mb)} MB ({shards_dir})"
    val_summary = ""
    if val_docs > 0 and os.path.isfile(val_raw_path):
        meta = tokenize_heldout_file(
            val_raw_path,
            tok,
            val_bin_path,
            val_meta_path,
            val_es_bytes=val_es_bytes,
            val_code_bytes=val_code_bytes,
            val_docs=val_docs,
            vocab_size=vocab_size,
            profile=profile,
        )
        val_summary = f" | held-out {meta['val_tokens']:,} tokens ({meta['val_docs']} docs -> {val_bin_path})"
    elif os.path.exists(val_raw_path):
        os.remove(val_raw_path)

    for tmp in (raw_path, tok_es_path, tok_code_path):
        if os.path.exists(tmp):
            os.remove(tmp)

    print(
        f">>> Dataset listo: {total_tokens:,} tokens ({bin_path}) | {len(sft_pairs):,} SFT ({sft_path}){shard_summary}{val_summary}",
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Construye datasets y tokenizador BPE para MiLLM-Studio.")
    parser.add_argument("--work_dir", default="/content/mi_llm")
    parser.add_argument("--wiki_mb", type=int, default=220)
    parser.add_argument("--vocab_size", type=int, default=16384)
    parser.add_argument("--custom_jsonl", default=None)
    parser.add_argument(
        "--profile",
        choices=list(SUPPORTED_PROFILES),
        default="v1",
        help="Perfil de fuentes (v1 clásico, v2 ampliado o v3 auditado anti-corrupción/anti-toxicidad con data_audit_report.json).",
    )
    parser.add_argument(
        "--shard_mb",
        type=int,
        default=0,
        help="Divide pretrain_tokens.bin en shards uint16 de hasta N MB en data/shards/ (0 = desactivar).",
    )
    parser.add_argument(
        "--val_mb",
        type=float,
        default=2.0,
        help="MB reservados como split held-out (val_tokens.bin + val_heldout.txt; 0 = desactivar).",
    )
    parser.add_argument("--es_mb", type=int, default=60, help="MB máximos de texto español para entrenar el tokenizador BPE (default 60).")
    parser.add_argument("--code_mb", type=int, default=60, help="MB máximos de código para entrenar el tokenizador BPE (default 60).")
    parser.add_argument("--sft_per_source", type=int, default=30000, help="Tope de pares SFT por fuente de chat (UltraChat/SmolTalk; default 30000).")
    parser.add_argument("--oasst_max", type=int, default=12000, help="Tope de pares SFT por OASST1/2 (default 12000).")
    parser.add_argument("--casual_max", type=int, default=6000, help="Tope de pares de SpanishCasualChat (default 6000).")
    parser.add_argument("--code_sft_max", type=int, default=60000, help="Tope total de ejemplos SFT de código, repartido proporcionalmente (default 60000).")
    parser.add_argument(
        "--no_dedup",
        dest="dedup",
        action="store_false",
        help="Desactiva la deduplicación por SHA-1 de documentos externos y pares SFT.",
    )
    parser.set_defaults(dedup=True)
    return parser


def main(argv=None):
    parser = build_parser()
    args, _ = parser.parse_known_args(argv)
    build_datasets(
        args.work_dir,
        args.wiki_mb,
        args.vocab_size,
        args.custom_jsonl,
        profile=args.profile,
        val_mb=args.val_mb,
        dedup=args.dedup,
        es_mb=args.es_mb,
        code_mb=args.code_mb,
        sft_per_source=args.sft_per_source,
        oasst_max=args.oasst_max,
        casual_max=args.casual_max,
        code_sft_max=args.code_sft_max,
        shard_mb=args.shard_mb,
    )


if __name__ == "__main__":
    main()

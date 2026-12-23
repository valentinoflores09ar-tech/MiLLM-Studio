"""Tests Fase 7: cadena real 45 -> 43 -> 44 (fusion SFT, respaldo y --dry_run).

Cubre:
- 45 real sobre exports MiLLM-Web con BOM en `<work>/data`, luego 43 real con
  autodeteccion de exports + salidas de 45, y 44 `--dry_run` sin escribir nada.
- `merge_sft_dataset` de la receta 44: dedup por contenido, respaldo unico
  `data/sft_chat.base.jsonl`, idempotencia sin componer sobre si mismo y dry-run.
- Flags `--extra_sft` y `--no_merge` de 44.
"""

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "training_scripts")
RECIPE_43 = os.path.join(SCRIPTS_DIR, "43_data_factory_es.py")
RECIPE_44 = os.path.join(SCRIPTS_DIR, "44_sft_1epoca_y_dpo_seguimiento.py")
RECIPE_45 = os.path.join(SCRIPTS_DIR, "45_datasets_propios_retroalimentacion.py")

_ARENA_ROWS = [
    {
        "prompt": "¿Cómo se usa una lista en Python?",
        "chosen": "Una lista en Python guarda elementos ordenados y permite agregar valores nuevos con append.",
        "rejected": "No tengo información suficiente para responder esa consulta.",
        "winner_model": "millm-es-53m",
        "loser_model": "base-53m",
        "source": "millm-arena-es",
        "created_at": "2026-12-19T10:00:00.000Z",
    },
    {
        "prompt": "¿Cómo se declara una función en Python?",
        "chosen": "Se declara con def seguido del nombre, paréntesis y dos puntos; el cuerpo va indentado.",
        "rejected": "No tengo información suficiente para responder esa consulta.",
        "winner_model": "millm-es-53m",
        "loser_model": "base-53m",
        "source": "millm-arena-es",
        "created_at": "2026-12-19T10:01:00.000Z",
    },
    {
        "prompt": "¿Qué es un diccionario en Python?",
        "chosen": "Un diccionario guarda pares de clave y valor y permite buscar un valor por su clave.",
        "rejected": "No tengo información suficiente para responder esa consulta.",
        "winner_model": "millm-es-53m",
        "loser_model": "base-53m",
        "source": "millm-arena-es",
        "created_at": "2026-12-19T10:02:00.000Z",
    },
]

_SFT_CURADO_ROWS = [
    {"user": _ARENA_ROWS[0]["prompt"], "assistant": "El export curado repite la pregunta con una respuesta distinta que pierde por prioridad."},
    {
        "user": "¿Cómo se usa un bucle for en Python?",
        "assistant": "Un bucle for recorre cada elemento de una secuencia y ejecuta el cuerpo indentado en cada vuelta.",
    },
    {
        "user": "¿Qué diferencia hay entre una tupla y una lista en Python?",
        "assistant": "Una tupla guarda elementos ordenados que no se modifican después de crearla en memoria.",
    },
    {"user": "   ", "assistant": "texto que debe rechazarse por prompt vacio"},
]


def _write_jsonl(path, rows, bom=False):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    encoding = "utf-8-sig" if bom else "utf-8"
    with open(path, "w", encoding=encoding, newline="\n") as fh:
        for row in rows:
            if isinstance(row, str):
                fh.write(row + "\n")
            else:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path):
    with open(path, "r", encoding="utf-8-sig") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write_text(path, content):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(content)


def _run(script, work_dir, extra_args=None, timeout=90):
    cmd = [sys.executable, "-B", script, "--work_dir", work_dir]
    if extra_args:
        cmd.extend(extra_args)
    return subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=timeout,
    )


def _snapshot(root):
    """Mapa relpath -> (sha256, size, mtime_ns) para detectar cualquier escritura."""
    out = {}
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root).replace("\\", "/")
            st = os.stat(full)
            with open(full, "rb") as fh:
                digest = hashlib.sha256(fh.read()).hexdigest()
            out[rel] = (digest, st.st_size, st.st_mtime_ns)
    return out


_RECIPE_44_MOD = None


def _recipe_44():
    global _RECIPE_44_MOD
    if _RECIPE_44_MOD is None:
        added = False
        if SCRIPTS_DIR not in sys.path:
            sys.path.insert(0, SCRIPTS_DIR)
            added = True
        try:
            spec = importlib.util.spec_from_file_location("phase7_recipe_44", RECIPE_44)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        finally:
            if added and SCRIPTS_DIR in sys.path:
                sys.path.remove(SCRIPTS_DIR)
        _RECIPE_44_MOD = mod
    return _RECIPE_44_MOD


class TestChain45To43To44(unittest.TestCase):
    def test_chain_real_45_43_and_44_dry_run_without_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = os.path.join(tmp, "data")
            arena_path = os.path.join(data_dir, "preferencias_arena_dpo.jsonl")
            sft_path = os.path.join(data_dir, "sft_curado_es.jsonl")
            # BOM en los exports: data-factory tambien debe leerlos sin romper.
            _write_jsonl(arena_path, _ARENA_ROWS, bom=True)
            _write_jsonl(sft_path, _SFT_CURADO_ROWS, bom=True)
            _write_jsonl(
                os.path.join(data_dir, "sft_chat.jsonl"),
                [
                    {
                        "user": _ARENA_ROWS[0]["prompt"],
                        "assistant": _ARENA_ROWS[0]["chosen"],
                        "source": "base",
                    },
                    {
                        "user": "¿Qué es una variable en Python?",
                        "assistant": "Una variable es un nombre que referencia un valor guardado en memoria y se usa en todo el programa.",
                        "source": "base",
                    },
                ],
            )
            _write_text(os.path.join(tmp, "tokenizer.json"), "{}\n")
            os.makedirs(os.path.join(tmp, "out"), exist_ok=True)
            with open(os.path.join(tmp, "out", "millm_pretrain_fp16.pt"), "wb") as fh:
                fh.write(b"placeholder")

            # Paso 1: 45 real -> data/propios.
            proc45 = _run(RECIPE_45, tmp)
            self.assertEqual(proc45.returncode, 0, proc45.stdout + "\n" + proc45.stderr)
            self.assertIn(
                "Fuentes autodetectadas: preferencias_arena_dpo.jsonl, sft_curado_es.jsonl",
                proc45.stdout,
            )
            propios = os.path.join(data_dir, "propios")
            for name in (
                "sft_propio_es.jsonl",
                "dpo_propio_es.jsonl",
                "code_propio_es.jsonl",
                "feedback_report.json",
            ):
                self.assertTrue(os.path.isfile(os.path.join(propios, name)), name)
            with open(os.path.join(propios, "feedback_report.json"), "r", encoding="utf-8") as fh:
                fb_report = json.load(fh)
            self.assertEqual(fb_report["outputs"]["sft"]["rows"], 5)
            self.assertEqual(fb_report["outputs"]["dpo"]["rows"], 3)

            # Paso 2: 43 real -> autodetecta exports MiLLM-Web + salidas de 45.
            proc43 = _run(RECIPE_43, tmp)
            self.assertEqual(proc43.returncode, 0, proc43.stdout + "\n" + proc43.stderr)
            self.assertIn("Entradas autodetectadas: 4", proc43.stdout)
            factory_dir = os.path.join(data_dir, "factory")
            for name in (
                "sft_factory_es.jsonl",
                "sft_factory_multiturn_es.jsonl",
                "factory_report.json",
            ):
                self.assertTrue(os.path.isfile(os.path.join(factory_dir, name)), name)
            with open(os.path.join(factory_dir, "factory_report.json"), "r", encoding="utf-8") as fh:
                fac_report = json.load(fh)
            self.assertEqual(fac_report["version"], 1)
            self.assertEqual(len(fac_report["inputs"]), 4)
            input_names = {os.path.basename(item["path"]) for item in fac_report["inputs"]}
            self.assertEqual(
                input_names,
                {
                    "preferencias_arena_dpo.jsonl",
                    "sft_curado_es.jsonl",
                    "sft_propio_es.jsonl",
                    "dpo_propio_es.jsonl",
                },
            )
            stages = {stage["name"]: stage for stage in fac_report["stages"]}
            for required_stage in ("normalize", "dedup", "naturality", "synthetic", "followups"):
                self.assertIn(required_stage, stages)
            self.assertNotIn("json_invalido", stages["normalize"]["rejected"])
            for item in fac_report["inputs"]:
                self.assertEqual(len(item["sha256"]), 64)
            factory_sft = _read_jsonl(os.path.join(factory_dir, "sft_factory_es.jsonl"))
            factory_multi = _read_jsonl(
                os.path.join(factory_dir, "sft_factory_multiturn_es.jsonl")
            )
            self.assertGreaterEqual(len(factory_sft), 5)
            self.assertGreaterEqual(len(factory_multi), 5)
            for row in factory_sft:
                self.assertEqual(set(row), {"user", "assistant", "source", "id"})
            for row in factory_multi:
                self.assertEqual(set(row), {"messages", "source", "id"})
                self.assertIsInstance(row["messages"], list)

            # Paso 3: 44 --dry_run detecta extras de 43/45, informa la fusion y no escribe.
            before = _snapshot(tmp)
            proc44 = _run(RECIPE_44, tmp, ["--dry_run"])
            self.assertEqual(proc44.returncode, 0, proc44.stdout + "\n" + proc44.stderr)
            out44 = proc44.stdout.replace("\\", "/")
            self.assertIn("Extras SFT autodetectados:", out44)
            self.assertIn("data/factory/sft_factory_es.jsonl", out44)
            self.assertIn("data/factory/sft_factory_multiturn_es.jsonl", out44)
            self.assertIn("data/propios/sft_propio_es.jsonl", out44)
            self.assertIn("[dry-run] fusionaria", out44)
            self.assertIn("--epochs 1", out44)
            self.assertIn("--steps 100", out44)
            self.assertIn("dpo_propio_es.jsonl", out44)
            after = _snapshot(tmp)
            self.assertEqual(after, before)
            self.assertFalse(os.path.exists(os.path.join(data_dir, "sft_chat.base.jsonl")))


class TestRecipe44Merge(unittest.TestCase):
    def test_merge_sft_dataset_dedup_backup_idempotent_and_dry_run(self):
        mod = _recipe_44()
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = os.path.join(tmp, "data")
            os.makedirs(data_dir)
            base_path = os.path.join(data_dir, "sft_chat.jsonl")
            backup_path = os.path.join(data_dir, "sft_chat.base.jsonl")
            p_dup = "¿Qué es una lista en Python?"
            a_dup = "Una lista en Python guarda elementos ordenados y permite acceder por posición."
            p_base = "¿Qué es una variable en Python?"
            a_base = "Una variable es un nombre que referencia un valor guardado en memoria."
            base_rows = [
                {"user": p_dup, "assistant": a_dup, "source": "base"},
                {"user": p_base, "assistant": a_base, "source": "base"},
            ]
            _write_jsonl(base_path, base_rows + ["{malformada"])
            with open(base_path, "rb") as fh:
                original_base = fh.read()

            extra1 = os.path.join(tmp, "extra1.jsonl")
            extra2 = os.path.join(tmp, "extra2.jsonl")
            extra3 = os.path.join(tmp, "extra3.jsonl")
            p_new1 = "¿Cómo se usa un bucle for en Python?"
            a_new1 = "Un bucle for recorre cada elemento de una secuencia y ejecuta el cuerpo indentado."
            messages_row = {
                "messages": [
                    {"role": "user", "content": "¿Cómo se declara una función en Python?"},
                    {
                        "role": "assistant",
                        "content": "Se declara con def, paréntesis y dos puntos, y el cuerpo va indentado.",
                    },
                ],
                "source": "factory_followup",
            }
            _write_jsonl(
                extra1,
                [
                    {"user": "  " + p_dup.upper() + "  ", "assistant": a_dup},
                    {"user": p_new1, "assistant": a_new1},
                    messages_row,
                    {"user": "¿Pregunta invalida?", "assistant": "   "},
                ],
            )
            p_new2 = "¿Qué hace la función len en Python?"
            a_new2 = "La función len devuelve la cantidad de elementos que contiene una secuencia o colección."
            _write_jsonl(
                extra2,
                [
                    {"user": p_new2, "assistant": a_new2},
                    {"user": p_base, "assistant": a_base},
                ],
            )

            # Dry-run: informa pero no toca nada.
            before = _snapshot(tmp)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                dry = mod.merge_sft_dataset(tmp, [extra1, extra2], dry_run=True)
            self.assertIn("[dry-run] fusionaria 2 filas base + 3 de extras", buf.getvalue())
            self.assertIsNotNone(dry)
            self.assertEqual(dry["base"], 2)
            self.assertEqual(dry["extras_total"], 5)
            self.assertEqual(dry["extras_added"], 3)
            self.assertEqual(dry["duplicates"], 2)
            self.assertEqual(dry["skipped_malformed"], 2)
            self.assertEqual(dry["final"], 5)
            self.assertEqual([added for _path, added in dry["per_file"]], [2, 1])
            self.assertEqual(_snapshot(tmp), before)
            self.assertFalse(os.path.exists(backup_path))

            # Fusion real: respaldo unico y salida deduplicada.
            summary = mod.merge_sft_dataset(tmp, [extra1, extra2])
            self.assertEqual(summary, dry)
            self.assertTrue(os.path.isfile(backup_path))
            with open(backup_path, "rb") as fh:
                self.assertEqual(fh.read(), original_base)
            merged = _read_jsonl(base_path)
            self.assertEqual(len(merged), 5)
            self.assertEqual(merged[0], base_rows[0])
            self.assertEqual(merged[1], base_rows[1])
            self.assertEqual(merged[2], {"user": p_new1, "assistant": a_new1})
            self.assertEqual(merged[3], messages_row)
            self.assertEqual(merged[4], {"user": p_new2, "assistant": a_new2})

            # Volver a fusionar no compone sobre la fusion anterior: parte del respaldo.
            p_new3 = "¿Cómo se compara texto en Python?"
            a_new3 = "Los textos se comparan con igualdad y se pueden ordenar alfabéticamente sin modificar el original."
            _write_jsonl(extra3, [{"user": p_new3, "assistant": a_new3}])
            again = mod.merge_sft_dataset(tmp, [extra1, extra2, extra3])
            self.assertEqual(again["base"], 2)
            self.assertEqual(again["extras_total"], 6)
            self.assertEqual(again["extras_added"], 4)
            self.assertEqual(again["final"], 6)
            with open(backup_path, "rb") as fh:
                self.assertEqual(fh.read(), original_base)
            merged2 = _read_jsonl(base_path)
            self.assertEqual(len(merged2), 6)
            self.assertEqual(
                sum(1 for row in merged2 if row.get("user") == p_dup),
                1,
            )
            self.assertIn({"user": p_new3, "assistant": a_new3}, merged2)

            # Sin extras no hace nada.
            snap = _snapshot(tmp)
            self.assertIsNone(mod.merge_sft_dataset(tmp, []))
            self.assertEqual(_snapshot(tmp), snap)

    def _prepare_work_dir(self, tmp):
        data_dir = os.path.join(tmp, "data")
        _write_jsonl(
            os.path.join(data_dir, "sft_chat.jsonl"),
            [
                {
                    "user": "¿Qué es una lista en Python?",
                    "assistant": "Una lista en Python guarda elementos ordenados y permite acceder por posición.",
                    "source": "base",
                }
            ],
        )
        _write_jsonl(
            os.path.join(data_dir, "factory", "sft_factory_es.jsonl"),
            [
                {
                    "user": "¿Qué es un diccionario en Python?",
                    "assistant": "Un diccionario guarda pares de clave y valor y permite buscar un valor por su clave.",
                }
            ],
        )
        _write_jsonl(
            os.path.join(data_dir, "propios", "dpo_propio_es.jsonl"),
            [
                {
                    "prompt": "¿Qué es una lista en Python?",
                    "chosen": "Una lista en Python guarda elementos ordenados y permite acceder por posición.",
                    "rejected": "No tengo información suficiente para responder esa consulta.",
                }
            ],
        )
        custom = os.path.join(tmp, "custom_extra.jsonl")
        _write_jsonl(
            custom,
            [
                {
                    "user": "¿Cómo se usa un bucle for en Python?",
                    "assistant": "Un bucle for recorre cada elemento de una secuencia y ejecuta el cuerpo indentado.",
                }
            ],
        )
        _write_text(os.path.join(tmp, "tokenizer.json"), "{}\n")
        os.makedirs(os.path.join(tmp, "out"), exist_ok=True)
        with open(os.path.join(tmp, "out", "millm_pretrain_fp16.pt"), "wb") as fh:
            fh.write(b"placeholder")
        return custom

    def test_extra_sft_explicit_no_merge_and_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            custom = self._prepare_work_dir(tmp)
            before = _snapshot(tmp)

            proc = _run(RECIPE_44, tmp, ["--dry_run", "--extra_sft", custom])
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            out = proc.stdout.replace("\\", "/")
            self.assertIn("Extras SFT explicitos:", out)
            self.assertIn("custom_extra.jsonl", out)
            self.assertIn("[dry-run] fusionaria", out)
            self.assertNotIn("Extras SFT autodetectados", out)
            self.assertIn("--epochs 1", out)
            self.assertIn("--steps 100", out)
            self.assertEqual(_snapshot(tmp), before)

            proc_no = _run(RECIPE_44, tmp, ["--dry_run", "--no_merge"])
            self.assertEqual(proc_no.returncode, 0, proc_no.stdout + "\n" + proc_no.stderr)
            self.assertNotIn("fusionaria", proc_no.stdout)
            self.assertNotIn("Extras SFT", proc_no.stdout)
            self.assertIn("--epochs 1", proc_no.stdout)
            self.assertEqual(_snapshot(tmp), before)

            proc_conflict = _run(
                RECIPE_44, tmp, ["--dry_run", "--no_merge", "--extra_sft", custom]
            )
            self.assertNotEqual(proc_conflict.returncode, 0)
            self.assertIn(
                "--no_merge no se puede combinar con --extra_sft",
                proc_conflict.stdout + proc_conflict.stderr,
            )
            self.assertEqual(_snapshot(tmp), before)


if __name__ == "__main__":
    unittest.main()

"""Tests Fase 6b: datasets propios curados (ingesta, prioridad, dedup, codigo, CLI)."""

import ast
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

from millm_studio import data_factory as factory
from millm_studio import feedback_datasets as fb

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECIPE_45 = os.path.join(REPO_ROOT, "training_scripts", "45_datasets_propios_retroalimentacion.py")

PROMPT_LISTA = "¿Cómo se usa una lista en Python?"
ARENA_CHOSEN = "La opcion elegida por la arena explica que el bucle recorre cada elemento y aplica la operacion indicada."
ARENA_REJECTED = "No tengo informacion suficiente para responder esa consulta."
HUMAN_ANSWER = "La correccion humana indica que se debe validar la entrada antes de calcular el resultado esperado."
SFT_ANSWER = "El export curado dice que un diccionario guarda pares de clave y valor para buscar rapido."
MSG_ANSWER = "Los mensajes exportados explican que una funcion agrupa instrucciones y puede devolver un valor."
VALID_CODE = "```python\ndef doble(valor):\n    return valor * 2\n```"


def _write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            if isinstance(row, str):
                fh.write(row + "\n")
            else:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path):
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _read_bytes(path):
    with open(path, "rb") as fh:
        return fh.read()


class TestPriorityAndDedup(unittest.TestCase):
    def test_priority_correction_over_arena_over_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            arena = os.path.join(tmp, "arena.jsonl")
            sft = os.path.join(tmp, "sft.jsonl")
            messages = os.path.join(tmp, "messages.jsonl")
            corrections = os.path.join(tmp, "correcciones.jsonl")
            _write_jsonl(
                arena,
                [
                    {
                        "prompt": PROMPT_LISTA,
                        "chosen": ARENA_CHOSEN,
                        "rejected": ARENA_REJECTED,
                        "winner_model": "modelo_ganador",
                        "loser_model": "modelo_perdedor",
                        "source": "arena_voto",
                        "created_at": "2026-01-01T00:00:00Z",
                    }
                ],
            )
            _write_jsonl(
                sft,
                [
                    {
                        "user": "  " + PROMPT_LISTA.upper() + "  ",
                        "assistant": SFT_ANSWER,
                        "source": "sft_export",
                    }
                ],
            )
            _write_jsonl(
                messages,
                [
                    {
                        "user": "  " + PROMPT_LISTA.upper() + "  ",
                        "assistant": MSG_ANSWER,
                    }
                ],
            )
            _write_jsonl(
                corrections,
                [{"prompt": "  " + PROMPT_LISTA.lower() + "  ", "corrected": HUMAN_ANSWER}],
            )

            sft_rows, dpo_rows, code_rows, report = fb.build_feedback_datasets(
                arena=arena,
                sft=sft,
                messages=messages,
                corrections=corrections,
                seed=42,
            )

            self.assertEqual(code_rows, [])
            self.assertEqual(len(sft_rows), 1)
            self.assertEqual(len(dpo_rows), 1)
            row = sft_rows[0]
            self.assertEqual(set(row), {"user", "assistant", "source", "id"})
            self.assertEqual(row["user"], PROMPT_LISTA.lower())
            self.assertEqual(row["assistant"], HUMAN_ANSWER)
            self.assertEqual(row["source"], "correccion_humana")
            self.assertEqual(
                row["id"],
                factory.stable_id(
                    "feedback_sft",
                    "correccion_humana",
                    PROMPT_LISTA.lower(),
                    HUMAN_ANSWER,
                ),
            )

            dpo = dpo_rows[0]
            self.assertEqual(
                set(dpo),
                {"prompt", "chosen", "rejected", "source", "winner_model", "loser_model", "id"},
            )
            self.assertEqual(dpo["prompt"], PROMPT_LISTA)
            self.assertEqual(dpo["chosen"], ARENA_CHOSEN)
            self.assertEqual(dpo["rejected"], ARENA_REJECTED)
            self.assertEqual(dpo["source"], "arena_voto")
            self.assertEqual(dpo["winner_model"], "modelo_ganador")
            self.assertEqual(dpo["loser_model"], "modelo_perdedor")
            self.assertEqual(
                dpo["id"],
                factory.stable_id(
                    "feedback_dpo",
                    "arena_voto",
                    PROMPT_LISTA,
                    ARENA_CHOSEN,
                    ARENA_REJECTED,
                ),
            )

            self.assertEqual(
                report["sources"],
                {
                    "arena_dpo": {
                        "rows_in": 1,
                        "ok": 1,
                        "dpo_ok": 1,
                        "sft_ok": 0,
                        "rejected": {"duplicado_perdedor": 1},
                    },
                    "sft_curado": {
                        "rows_in": 1,
                        "ok": 0,
                        "dpo_ok": 0,
                        "sft_ok": 0,
                        "rejected": {"duplicado_perdedor": 1},
                    },
                    "messages": {
                        "rows_in": 1,
                        "ok": 0,
                        "dpo_ok": 0,
                        "sft_ok": 0,
                        "rejected": {"duplicado_perdedor": 1},
                    },
                    "correcciones": {
                        "rows_in": 1,
                        "ok": 1,
                        "dpo_ok": 0,
                        "sft_ok": 1,
                        "rejected": {},
                    },
                },
            )
            self.assertEqual(report["dedup"], {"clusters": 1, "dropped": 3})
            self.assertEqual(
                report["outputs"],
                {
                    "sft": {"path": fb.OUTPUT_SFT, "rows": 1},
                    "dpo": {"path": fb.OUTPUT_DPO, "rows": 1},
                    "code": {"path": fb.OUTPUT_CODE, "rows": 0},
                },
            )
            report_text = json.dumps(report, ensure_ascii=False)
            for forbidden in (
                PROMPT_LISTA,
                ARENA_CHOSEN,
                ARENA_REJECTED,
                HUMAN_ANSWER,
                SFT_ANSWER,
                MSG_ANSWER,
                tmp,
                "arena_voto",
                "sft_export",
            ):
                self.assertNotIn(forbidden, report_text)

    def test_arena_schema_validation_and_malformed_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            arena = os.path.join(tmp, "arena.jsonl")
            rows = [
                {
                    "prompt": "¿Que hace un bucle for en Python?",
                    "chosen": ARENA_CHOSEN,
                    "rejected": ARENA_REJECTED,
                    "winner_model": "modelo_ganador",
                    "loser_model": "modelo_perdedor",
                    "source": "arena_export",
                    "created_at": "2026-01-02T10:00:00Z",
                },
                {
                    "prompt": "¿Que es una tupla?",
                    "chosen": "Una tupla es una secuencia inmutable de elementos ordenados en Python.",
                    "rejected": "  una TUPLA es una secuencia inmutable de elementos ordenados en python.  ",
                },
                {
                    "prompt": "¿Que es una lista?",
                    "chosen": "Una lista es una coleccion ordenada que permite agregar y quitar elementos.",
                    "rejected": "",
                },
                {
                    "prompt": "¿Que es un diccionario?",
                    "chosen": "Un diccionario guarda pares de clave y valor y permite buscarlos por clave.",
                    "rejected": 123,
                },
                {
                    "prompt": "¿Que es una funcion?",
                    "chosen": "Una funcion agrupa varias instrucciones bajo un nombre para reutilizarlas.",
                },
                {
                    "prompt": 7,
                    "chosen": "Este texto no se usa porque el prompt tiene un tipo invalido.",
                    "rejected": "Esta respuesta tampoco se usa porque la fila se rechaza antes.",
                },
                "{roto",
                "[]",
                "",
            ]
            _write_jsonl(arena, rows)
            sft_rows, dpo_rows, code_rows, report = fb.build_feedback_datasets(arena=arena, seed=42)

            self.assertEqual(len(sft_rows), 1)
            self.assertEqual(len(dpo_rows), 1)
            self.assertEqual(code_rows, [])
            self.assertEqual(sft_rows[0]["assistant"], ARENA_CHOSEN)
            self.assertEqual(sft_rows[0]["source"], "arena_export")
            self.assertEqual(dpo_rows[0]["winner_model"], "modelo_ganador")
            self.assertEqual(dpo_rows[0]["loser_model"], "modelo_perdedor")
            self.assertEqual(
                report["sources"]["arena_dpo"],
                {
                    "rows_in": 8,
                    "ok": 1,
                    "dpo_ok": 1,
                    "sft_ok": 1,
                    "rejected": {
                        "formato_invalido": 4,
                        "json_invalido": 1,
                        "preferencia_invalida": 1,
                        "vacio": 1,
                    },
                },
            )

    def test_dpo_recipe_33_keeps_same_prompt_distinct_pairs_and_exact_dedup(self):
        c1 = "La capital de Francia es Paris, una ciudad ubicada al norte del pais europeo."
        c2 = "Francia tiene como capital a Paris, que se encuentra en el centro norte de Europa."
        r1 = "No tengo informacion suficiente para responder esa consulta."
        r2 = "La capital de Francia depende del mes del ano en que viajes."
        p1 = "¿Cual es la capital de Francia?"
        with tempfile.TemporaryDirectory() as tmp:
            dpo = os.path.join(tmp, "dpo.jsonl")
            _write_jsonl(
                dpo,
                [
                    {"prompt": p1, "chosen": c1, "rejected": r1, "source": "dpo_export"},
                    {"prompt": p1, "chosen": c2, "rejected": r2, "source": "dpo_export"},
                    {
                        "prompt": "  " + p1.upper() + "  ",
                        "chosen": "  " + c1.upper() + "  ",
                        "rejected": "  " + r1.upper() + "  ",
                        "source": "dpo_export",
                    },
                    {
                        "prompt": "¿Que es un bucle?",
                        "chosen": "Un bucle repite instrucciones varias veces.",
                        "rejected": "Un bucle repite instrucciones varias veces.",
                    },
                    {
                        "prompt": "¿Que es una variable?",
                        "chosen": "",
                        "rejected": "Una variable guarda un valor en memoria.",
                    },
                ],
            )
            sft_rows, dpo_rows, code_rows, report = fb.build_feedback_datasets(dpo=dpo, seed=42)

            self.assertEqual(code_rows, [])
            self.assertEqual(len(sft_rows), 1)
            self.assertEqual(len(dpo_rows), 2)
            self.assertEqual([row["chosen"] for row in dpo_rows], [c1, c2])
            self.assertTrue(all(row["prompt"] == p1 for row in dpo_rows))
            self.assertTrue(all(row["source"] == "dpo_export" for row in dpo_rows))
            self.assertEqual(
                report["sources"]["dpo"],
                {
                    "rows_in": 5,
                    "ok": 2,
                    "dpo_ok": 2,
                    "sft_ok": 1,
                    "rejected": {
                        # r2 pierde su SFT (mismo prompt), r3 pierde SFT y DPO duplicados.
                        "duplicado_perdedor": 3,
                        "preferencia_invalida": 1,
                        "vacio": 1,
                    },
                },
            )
            self.assertEqual(report["dedup"], {"clusters": 2, "dropped": 3})
            self.assertEqual(report["outputs"]["dpo"]["rows"], 2)
            self.assertEqual(report["outputs"]["sft"]["rows"], 1)


class TestMessagesCorrectionsAndCode(unittest.TestCase):
    def test_messages_accepts_messages_and_user_assistant(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "messages.jsonl")
            _write_jsonl(
                path,
                [
                    {
                        "source": "mensajes_export",
                        "messages": [
                            {"role": "system", "content": "Sos un asistente util."},
                            {"role": "user", "content": "¿Que guarda una lista en Python?"},
                            {"role": "assistant", "content": MSG_ANSWER},
                            {"role": "user", "content": "¿Y como se recorre esa lista?"},
                            {
                                "role": "assistant",
                                "content": "La lista se recorre con un bucle for que visita cada elemento en orden de posicion.",
                            },
                        ],
                    },
                    {
                        "user": "¿Que hace una funcion en Python?",
                        "assistant": SFT_ANSWER,
                        "source": "mensajes_manual",
                    },
                    {"messages": "no es una lista"},
                    {"messages": [{"role": "user", "content": "solo pregunta sin respuesta"}]},
                    {"messages": []},
                ],
            )
            sft_rows, dpo_rows, code_rows, report = fb.build_feedback_datasets(messages=path, seed=42)

            self.assertEqual(dpo_rows, [])
            self.assertEqual(code_rows, [])
            self.assertEqual(len(sft_rows), 3)
            self.assertEqual([row["user"] for row in sft_rows[:2]], [
                "¿Que guarda una lista en Python?",
                "¿Y como se recorre esa lista?",
            ])
            self.assertEqual(sft_rows[0]["assistant"], MSG_ANSWER)
            self.assertEqual(sft_rows[0]["source"], "mensajes_export")
            self.assertEqual(sft_rows[1]["source"], "mensajes_export")
            self.assertEqual(sft_rows[2]["source"], "mensajes_manual")
            self.assertEqual(len({row["id"] for row in sft_rows}), 3)
            self.assertEqual(
                report["sources"]["messages"],
                {
                    "rows_in": 5,
                    # ok cuenta filas de entrada con al menos un par conservado;
                    # sft_ok cuenta los 3 pares extraidos (la primera fila aporta 2).
                    "ok": 2,
                    "dpo_ok": 0,
                    "sft_ok": 3,
                    "rejected": {"formato_invalido": 1, "vacio": 2},
                },
            )

    def test_corrections_schemas_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "correcciones.jsonl")
            _write_jsonl(
                path,
                [
                    {"prompt": "¿Como valido una entrada?", "corrected": HUMAN_ANSWER},
                    {
                        "user": "¿Que hace un diccionario?",
                        "assistant": SFT_ANSWER,
                        "type": "correccion",
                        "source": "voto_humano",
                    },
                    {
                        "user": "¿Que hace una tupla?",
                        "assistant": "Una tupla guarda elementos ordenados que no se modifican despues de crearla.",
                        "type": "otro",
                    },
                    {
                        "prompt": "¿Que es una lista?",
                        "corrected": "Una lista guarda elementos ordenados y permite recorrerlos en orden.",
                        "type": "otro",
                    },
                    {"foo": "bar"},
                    {
                        "user": "",
                        "assistant": "Texto suficientemente largo para pasar el largo minimo.",
                    },
                    {"prompt": "¿Solo prompt?"},
                ],
            )
            sft_rows, dpo_rows, code_rows, report = fb.build_feedback_datasets(
                corrections=path, seed=42
            )

            self.assertEqual(dpo_rows, [])
            self.assertEqual(code_rows, [])
            self.assertEqual(len(sft_rows), 2)
            self.assertEqual(sft_rows[0]["source"], "correccion_humana")
            self.assertEqual(sft_rows[0]["user"], "¿Como valido una entrada?")
            self.assertEqual(sft_rows[0]["assistant"], HUMAN_ANSWER)
            self.assertEqual(sft_rows[1]["source"], "voto_humano")
            self.assertEqual(sft_rows[1]["user"], "¿Que hace un diccionario?")
            self.assertEqual(
                report["sources"]["correcciones"],
                {
                    "rows_in": 7,
                    "ok": 2,
                    "dpo_ok": 0,
                    "sft_ok": 2,
                    "rejected": {"formato_invalido": 2, "tipo_invalido": 2, "vacio": 1},
                },
            )

    def test_code_dataset_only_includes_parseable_python_blocks(self):
        broken_code = "```python\ndef roto(:\n    pass\n```"
        js_code = "```javascript\nconst total = 2 + 2;\nconsole.log(total);\n```"
        plain = "Una variable guarda un valor en memoria y se puede reutilizar en cualquier parte del programa."
        two_blocks = "```python\nx = 1\n```\n\n```python\ndef roto(:\n    pass\n```"
        user_valid = "Escribi una funcion en Python llamada doble(valor) que devuelva el doble de un numero."
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sft.jsonl")
            _write_jsonl(
                path,
                [
                    {"user": user_valid, "assistant": VALID_CODE, "source": "sft_export"},
                    {
                        "user": "Escribi una funcion en Python llamada roto() que no tenga errores.",
                        "assistant": broken_code,
                        "source": "sft_export",
                    },
                    {
                        "user": "Mostrame un ejemplo breve en JavaScript que sume dos numeros.",
                        "assistant": js_code,
                        "source": "sft_export",
                    },
                    {"user": "¿Que es una variable en programacion?", "assistant": plain, "source": "sft_export"},
                    {
                        "user": "Mostrame dos bloques de Python, uno valido y otro roto.",
                        "assistant": two_blocks,
                        "source": "sft_export",
                    },
                ],
            )
            sft_rows, dpo_rows, code_rows, report = fb.build_feedback_datasets(sft=path, seed=42)

            self.assertEqual(dpo_rows, [])
            self.assertEqual(len(sft_rows), 3)
            self.assertEqual(len(code_rows), 1)
            self.assertEqual([row["assistant"] for row in sft_rows], [VALID_CODE, js_code, plain])
            code = code_rows[0]
            self.assertEqual(set(code), {"user", "assistant", "source", "id"})
            self.assertEqual(code["user"], user_valid)
            self.assertEqual(code["assistant"], VALID_CODE)
            self.assertEqual(code["source"], "sft_export")
            self.assertEqual(
                code["id"],
                factory.stable_id("feedback_code", "sft_export", user_valid, VALID_CODE),
            )
            self.assertNotEqual(code["id"], sft_rows[0]["id"])
            self.assertEqual(
                report["sources"]["sft_curado"],
                {
                    "rows_in": 5,
                    "ok": 3,
                    "dpo_ok": 0,
                    "sft_ok": 3,
                    "rejected": {"python_invalido": 2},
                },
            )
            self.assertEqual(report["outputs"]["code"]["rows"], 1)

    def test_has_valid_python_block_helper(self):
        self.assertTrue(fb.has_valid_python_block("```python\nx = 1\n```"))
        self.assertTrue(fb.has_valid_python_block("```py\nprint(1)\n```"))
        self.assertFalse(fb.has_valid_python_block("```python\ndef f(:\n```"))
        self.assertFalse(fb.has_valid_python_block("texto sin bloque"))
        self.assertFalse(fb.has_valid_python_block("```javascript\nlet x = 1;\n```"))
        self.assertFalse(
            fb.has_valid_python_block("```python\nx = 1\n```\n```python\ndef f(:\n```")
        )
        self.assertTrue(
            fb.has_valid_python_block("```python\nx = 1\n```\n```javascript\nlet y = 2;\n```")
        )
        for block in (VALID_CODE,):
            code = block.split("```python\n", 1)[1].rsplit("```", 1)[0]
            ast.parse(code)


class TestSeedAndCLI(unittest.TestCase):
    def test_seed_without_inputs_nonempty_deterministic_and_no_raw_text(self):
        first = fb.build_feedback_datasets(seed=42)
        second = fb.build_feedback_datasets(seed=42)
        self.assertEqual(first, second)
        sft_rows, dpo_rows, code_rows, report = first
        self.assertEqual((len(sft_rows), len(dpo_rows), len(code_rows)), (6, 3, 3))
        self.assertEqual(report["seed"], 42)
        self.assertEqual(list(report["sources"]), ["seed"])
        self.assertEqual(
            report["sources"]["seed"],
            {"rows_in": 9, "ok": 9, "dpo_ok": 3, "sft_ok": 6, "rejected": {}},
        )
        self.assertEqual(report["dedup"], {"clusters": 0, "dropped": 0})
        self.assertEqual(
            report["outputs"],
            {
                "sft": {"path": fb.OUTPUT_SFT, "rows": 6},
                "dpo": {"path": fb.OUTPUT_DPO, "rows": 3},
                "code": {"path": fb.OUTPUT_CODE, "rows": 3},
            },
        )
        self.assertTrue(all(set(row) == {"user", "assistant", "source", "id"} for row in sft_rows))
        self.assertTrue(all(row["source"] == "feedback_seed" for row in sft_rows))
        self.assertTrue(all(row["source"] == "feedback_seed" for row in dpo_rows))
        self.assertTrue(all(row["chosen"] != row["rejected"] for row in dpo_rows))
        self.assertEqual(len({row["id"] for row in sft_rows}), 6)
        self.assertEqual(len({row["id"] for row in code_rows}), 3)
        for row in code_rows:
            self.assertTrue(fb.has_valid_python_block(row["assistant"]))
            self.assertIn("```python", row["assistant"])
        report_text = json.dumps(report, ensure_ascii=False).lower()
        for forbidden in ("francia", "paris", "variable", "python", "doble", "semana"):
            self.assertNotIn(forbidden, report_text)

    def test_cli_outputs_idempotent_and_default_out_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            arena = os.path.join(tmp, "arena.jsonl")
            corrections = os.path.join(tmp, "correcciones.jsonl")
            _write_jsonl(
                arena,
                [
                    {
                        "prompt": "¿Como se ordena una lista en Python?",
                        "chosen": ARENA_CHOSEN,
                        "rejected": ARENA_REJECTED,
                        "winner_model": "modelo_a",
                        "loser_model": "modelo_b",
                        "source": "arena_cli",
                    }
                ],
            )
            _write_jsonl(
                corrections,
                [
                    {
                        "prompt": "Escribi una funcion en Python llamada triple(valor) que devuelva el triple de un numero.",
                        "corrected": "```python\ndef triple(valor):\n    return valor * 3\n```",
                        "type": "correccion",
                    }
                ],
            )
            out_dir = os.path.join(tmp, "salida")
            cmd = [
                sys.executable,
                "-B",
                "-m",
                "millm_studio",
                "feedback-datasets",
                "--work_dir",
                tmp,
                "--out_dir",
                out_dir,
                "--arena",
                arena,
                "--corrections",
                corrections,
                "--seed",
                "7",
            ]
            proc = subprocess.run(
                cmd,
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            self.assertIn("Datasets propios curados", proc.stdout)
            self.assertIn("SFT=2", proc.stdout)
            self.assertIn("DPO=1", proc.stdout)
            self.assertIn("code=1", proc.stdout)

            names = (fb.OUTPUT_SFT, fb.OUTPUT_DPO, fb.OUTPUT_CODE, fb.OUTPUT_REPORT)
            paths = [os.path.join(out_dir, name) for name in names]
            for path in paths:
                self.assertTrue(os.path.isfile(path), path)
            sft_rows = _read_jsonl(paths[0])
            dpo_rows = _read_jsonl(paths[1])
            code_rows = _read_jsonl(paths[2])
            with open(paths[3], encoding="utf-8") as fh:
                report = json.load(fh)
            self.assertEqual(len(sft_rows), 2)
            self.assertEqual(len(dpo_rows), 1)
            self.assertEqual(len(code_rows), 1)
            self.assertEqual(report["seed"], 7)
            self.assertEqual(report["dedup"], {"clusters": 0, "dropped": 0})
            self.assertEqual({row["source"] for row in sft_rows}, {"arena_cli", "correccion_humana"})
            first_bytes = [_read_bytes(path) for path in paths]

            proc2 = subprocess.run(
                cmd,
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=60,
            )
            self.assertEqual(proc2.returncode, 0, proc2.stdout + "\n" + proc2.stderr)
            self.assertEqual([_read_bytes(path) for path in paths], first_bytes)
            self.assertTrue(all(not path.endswith(".tmp") for path in os.listdir(out_dir)))

            tmp2 = os.path.join(tmp, "default_out")
            os.makedirs(tmp2)
            proc3 = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "millm_studio",
                    "feedback-datasets",
                    "--work_dir",
                    tmp2,
                    "--arena",
                    arena,
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=60,
            )
            self.assertEqual(proc3.returncode, 0, proc3.stdout + "\n" + proc3.stderr)
            default_dir = os.path.join(tmp2, "data", "propios")
            for name in names:
                self.assertTrue(os.path.isfile(os.path.join(default_dir, name)), name)

    def test_missing_input_returns_two_without_creating_out_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "out")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = fb.main(
                    [
                        "--work_dir",
                        tmp,
                        "--out_dir",
                        out_dir,
                        "--arena",
                        os.path.join(tmp, "no_existe.jsonl"),
                    ]
                )
            self.assertEqual(rc, 2)
            self.assertIn("No existe el archivo de entrada", err.getvalue())
            self.assertFalse(os.path.exists(out_dir))
            self.assertEqual(os.listdir(tmp), [])

    def test_recipe_45_dry_run_seed_and_autodetect(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, "-B", RECIPE_45, "--work_dir", tmp, "--dry_run"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            self.assertIn("Sin fuentes locales: se usara el set semilla determinista.", proc.stdout)
            self.assertIn("feedback-datasets", proc.stdout)
            self.assertIn("--seed 42", proc.stdout)
            self.assertIn("[dry-run] comando no ejecutado", proc.stdout)
            self.assertEqual(os.listdir(tmp), [])

            data_dir = os.path.join(tmp, "data")
            os.makedirs(data_dir)
            arena_file = os.path.join(data_dir, "preferencias_arena_dpo.jsonl")
            sft_file = os.path.join(data_dir, "sft_curado_es.jsonl")
            _write_jsonl(arena_file, [{}])
            _write_jsonl(sft_file, [{}])
            before = sorted(os.listdir(tmp)), sorted(os.listdir(data_dir))
            proc2 = subprocess.run(
                [sys.executable, "-B", RECIPE_45, "--work_dir", tmp, "--dry_run"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=60,
            )
            self.assertEqual(proc2.returncode, 0, proc2.stdout + "\n" + proc2.stderr)
            self.assertIn(
                "Fuentes autodetectadas: preferencias_arena_dpo.jsonl, sft_curado_es.jsonl",
                proc2.stdout,
            )
            self.assertIn("--arena", proc2.stdout)
            self.assertIn("--sft", proc2.stdout)
            self.assertEqual((sorted(os.listdir(tmp)), sorted(os.listdir(data_dir))), before)

            explicit = os.path.join(tmp, "mis_correcciones.jsonl")
            _write_jsonl(explicit, [{}])
            proc3 = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    RECIPE_45,
                    "--work_dir",
                    tmp,
                    "--corrections",
                    explicit,
                    "--seed",
                    "9",
                    "--dry_run",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=60,
            )
            self.assertEqual(proc3.returncode, 0, proc3.stdout + "\n" + proc3.stderr)
            self.assertIn("Fuentes explicitas: --corrections", proc3.stdout)
            self.assertIn("--corrections", proc3.stdout)
            self.assertIn("--seed 9", proc3.stdout)
            self.assertNotIn("Fuentes autodetectadas", proc3.stdout)


if __name__ == "__main__":
    unittest.main()

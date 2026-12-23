"""Tests Fase 7: contrato real de exports MiLLM-Web -> feedback-datasets / receta 45.

Cubre:
- Ingesta exacta de `preferencias_arena_dpo.jsonl` y `sft_curado_es.jsonl` con el
  esquema que exporta MiLLM-Web (app.js: serializeDpoRecord y export SFT).
- BOM UTF-8 (export de Windows) en feedback-datasets y en data-factory.
- `--corrections` (autodeteccion y flag explicito) con prioridad humana.
- `--messages` repetible: build en memoria, autodeteccion de receta 45 y CLI.
"""

import contextlib
import hashlib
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

ARENA_ROWS = [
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

SFT_ANSWER_DUP = "El export curado repite la misma pregunta con una respuesta distinta que debe perder por prioridad."
SFT_ANSWER_FOR = "Un bucle for recorre cada elemento de una secuencia y ejecuta el cuerpo indentado en cada vuelta."
SFT_ANSWER_TUPLA = "Una tupla guarda elementos ordenados que no se modifican después de crearla en memoria."


def _sft_rows():
    return [
        {"user": ARENA_ROWS[0]["prompt"], "assistant": SFT_ANSWER_DUP},
        {"user": "¿Cómo se usa un bucle for en Python?", "assistant": SFT_ANSWER_FOR},
        {"user": "¿Qué diferencia hay entre una tupla y una lista en Python?", "assistant": SFT_ANSWER_TUPLA},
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
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _run_45(work_dir, extra_args=None, timeout=90):
    cmd = [sys.executable, "-B", RECIPE_45, "--work_dir", work_dir]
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


class TestMillmWebContract(unittest.TestCase):
    def test_build_in_memory_keeps_contract_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            arena_path = os.path.join(tmp, "preferencias_arena_dpo.jsonl")
            sft_path = os.path.join(tmp, "sft_curado_es.jsonl")
            _write_jsonl(arena_path, ARENA_ROWS)
            _write_jsonl(sft_path, _sft_rows())

            sft_rows, dpo_rows, code_rows, report = fb.build_feedback_datasets(
                arena=arena_path,
                sft=sft_path,
                seed=42,
            )

            self.assertEqual(code_rows, [])
            self.assertEqual(set(report["sources"]), {"arena_dpo", "sft_curado"})
            self.assertEqual(
                report["sources"]["arena_dpo"],
                {"rows_in": 3, "ok": 3, "dpo_ok": 3, "sft_ok": 3, "rejected": {}},
            )
            self.assertEqual(
                report["sources"]["sft_curado"],
                {
                    "rows_in": 4,
                    "ok": 2,
                    "dpo_ok": 0,
                    "sft_ok": 2,
                    "rejected": {"duplicado_perdedor": 1, "vacio": 1},
                },
            )
            self.assertEqual(report["outputs"]["sft"]["rows"], 5)
            self.assertEqual(report["outputs"]["dpo"]["rows"], 3)
            self.assertEqual(report["outputs"]["code"]["rows"], 0)

            # SFT: solo {user, assistant, source, id}; sin created_at ni metadatos DPO.
            self.assertEqual(len(sft_rows), 5)
            for row in sft_rows:
                self.assertEqual(set(row), {"user", "assistant", "source", "id"})
                self.assertNotIn("created_at", row)
                self.assertNotIn("winner_model", row)
                self.assertNotIn("rejected", row)
            by_prompt = {row["user"]: row for row in sft_rows}
            for src in ARENA_ROWS:
                row = by_prompt[src["prompt"]]
                self.assertEqual(row["assistant"], src["chosen"])
                self.assertEqual(row["source"], "millm-arena-es")
            self.assertEqual(by_prompt["¿Cómo se usa un bucle for en Python?"]["source"], "sft_curado")
            self.assertEqual(
                by_prompt["¿Qué diferencia hay entre una tupla y una lista en Python?"]["assistant"],
                SFT_ANSWER_TUPLA,
            )
            # La fila SFT duplicada pierde contra Arena (misma pregunta normalizada).
            self.assertNotIn(SFT_ANSWER_DUP, [row["assistant"] for row in sft_rows])

            # DPO: conserva winner_model/loser_model y source del voto; descarta created_at.
            self.assertEqual(len(dpo_rows), 3)
            for row, src in zip(dpo_rows, ARENA_ROWS):
                self.assertEqual(
                    set(row),
                    {"prompt", "chosen", "rejected", "source", "winner_model", "loser_model", "id"},
                )
                self.assertEqual(row["prompt"], src["prompt"])
                self.assertEqual(row["chosen"], src["chosen"])
                self.assertEqual(row["rejected"], src["rejected"])
                self.assertEqual(row["winner_model"], src["winner_model"])
                self.assertEqual(row["loser_model"], src["loser_model"])
                self.assertEqual(row["source"], "millm-arena-es")

            report_text = json.dumps(report, ensure_ascii=False)
            self.assertNotIn("lista en Python", report_text)
            self.assertNotIn("millm-es-53m", report_text)
            self.assertNotIn(tmp, report_text)

    def test_recipe_45_autodetects_bom_exports_and_explicit_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = os.path.join(tmp, "data")
            arena_path = os.path.join(data_dir, "preferencias_arena_dpo.jsonl")
            sft_path = os.path.join(data_dir, "sft_curado_es.jsonl")
            # BOM UTF-8: como suelen quedar los exports guardados desde Windows.
            _write_jsonl(arena_path, ARENA_ROWS, bom=True)
            _write_jsonl(sft_path, _sft_rows(), bom=True)
            with open(arena_path, "rb") as fh:
                self.assertTrue(fh.read(3) == b"\xef\xbb\xbf")

            proc = _run_45(tmp)
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            self.assertIn(
                "Fuentes autodetectadas: preferencias_arena_dpo.jsonl, sft_curado_es.jsonl",
                proc.stdout,
            )
            out_dir = os.path.join(data_dir, "propios")
            report_path = os.path.join(out_dir, "feedback_report.json")
            self.assertTrue(os.path.isfile(report_path))
            with open(report_path, "r", encoding="utf-8") as fh:
                report = json.load(fh)
            self.assertEqual(set(report["sources"]), {"arena_dpo", "sft_curado"})
            self.assertEqual(report["sources"]["arena_dpo"]["rows_in"], 3)
            self.assertEqual(report["sources"]["arena_dpo"]["ok"], 3)
            self.assertNotIn("json_invalido", report["sources"]["arena_dpo"]["rejected"])
            self.assertEqual(report["sources"]["sft_curado"]["rows_in"], 4)
            self.assertEqual(report["sources"]["sft_curado"]["ok"], 2)
            self.assertNotIn("json_invalido", report["sources"]["sft_curado"]["rejected"])
            self.assertEqual(len(_read_jsonl(os.path.join(out_dir, "sft_propio_es.jsonl"))), 5)
            self.assertEqual(len(_read_jsonl(os.path.join(out_dir, "dpo_propio_es.jsonl"))), 3)
            self.assertEqual(_read_jsonl(os.path.join(out_dir, "code_propio_es.jsonl")), [])

            # Flags explicitos + --out_dir alternativo.
            out2 = os.path.join(tmp, "out_explicit")
            proc2 = _run_45(
                tmp,
                [
                    "--out_dir",
                    out2,
                    "--arena",
                    arena_path,
                    "--sft",
                    sft_path,
                    "--seed",
                    "7",
                ],
            )
            self.assertEqual(proc2.returncode, 0, proc2.stdout + "\n" + proc2.stderr)
            self.assertIn("Fuentes explicitas: --arena, --sft", proc2.stdout)
            with open(os.path.join(out2, "feedback_report.json"), "r", encoding="utf-8") as fh:
                report2 = json.load(fh)
            self.assertEqual(report2["seed"], 7)
            self.assertEqual(report2["outputs"]["sft"]["rows"], 5)
            self.assertEqual(report2["outputs"]["dpo"]["rows"], 3)

    def test_bom_utf8_does_not_break_data_factory_inputs(self):
        rows = [
            {
                "user": "¿Qué hace una función en Python?",
                "assistant": "Una función agrupa instrucciones bajo un nombre y puede recibir parámetros para devolver un resultado.",
            },
            {
                "user": "¿Cómo se declara una variable en Python?",
                "assistant": "Una variable se declara asignando un valor a un nombre mediante el operador de asignación.",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            plain = os.path.join(tmp, "plain.jsonl")
            bom = os.path.join(tmp, "bom.jsonl")
            _write_jsonl(plain, rows, bom=False)
            _write_jsonl(bom, rows, bom=True)
            with open(bom, "rb") as fh:
                self.assertEqual(fh.read(3), b"\xef\xbb\xbf")

            sft_plain, multi_plain, report_plain = factory.generate_factory_dataset(
                [f"sft:{plain}"], seed=42, with_synthetic=False, with_followups=False
            )
            sft_bom, multi_bom, report_bom = factory.generate_factory_dataset(
                [f"sft:{bom}"], seed=42, with_synthetic=False, with_followups=False
            )
            self.assertEqual(len(sft_plain), 2)
            self.assertEqual(sft_bom, sft_plain)
            self.assertEqual(multi_bom, multi_plain)
            stages = {stage["name"]: stage for stage in report_bom["stages"]}
            self.assertEqual(stages["normalize"]["rows_in"], 2)
            self.assertEqual(stages["normalize"]["rows_out"], 2)
            self.assertEqual(stages["normalize"]["rejected"], {})
            with open(bom, "rb") as fh:
                bom_bytes = fh.read()
            self.assertEqual(
                report_bom["inputs"][0]["sha256"],
                hashlib.sha256(bom_bytes).hexdigest(),
            )
            # El reporte de la factory incluye input.path (absoluto) y sha256 por contrato.
            self.assertTrue(os.path.isabs(report_bom["inputs"][0]["path"]))

    def test_corrections_autodetect_and_explicit_flag(self):
        arena = {
            "prompt": "¿Cómo se valida una entrada en Python?",
            "chosen": "Se valida comprobando el tipo y el rango del valor antes de usarlo en el cálculo.",
            "rejected": "No tengo información suficiente para responder esa consulta.",
            "winner_model": "millm-es-53m",
            "loser_model": "base-53m",
            "source": "millm-arena-es",
            "created_at": "2026-12-19T11:00:00.000Z",
        }
        human_1 = "La corrección humana indica que se debe validar la entrada antes de calcular el resultado esperado."
        human_2 = "Una tupla en Python guarda elementos ordenados que no se modifican después de crearla."
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = os.path.join(tmp, "data")
            arena_path = os.path.join(data_dir, "preferencias_arena_dpo.jsonl")
            corr_path = os.path.join(data_dir, "correcciones.jsonl")
            _write_jsonl(arena_path, [arena])
            _write_jsonl(
                corr_path,
                [
                    {"prompt": arena["prompt"], "corrected": human_1},
                    {
                        "user": "¿Qué es una tupla en Python?",
                        "assistant": human_2,
                        "type": "correccion",
                        "source": "voto_humano",
                    },
                    {
                        "user": "¿Qué es un conjunto en Python?",
                        "assistant": "Un conjunto guarda elementos únicos sin un orden determinado.",
                        "type": "otro",
                    },
                ],
            )

            proc = _run_45(tmp)
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            self.assertIn(
                "Fuentes autodetectadas: preferencias_arena_dpo.jsonl, correcciones.jsonl",
                proc.stdout,
            )
            out_dir = os.path.join(data_dir, "propios")
            with open(os.path.join(out_dir, "feedback_report.json"), "r", encoding="utf-8") as fh:
                report = json.load(fh)
            self.assertEqual(set(report["sources"]), {"arena_dpo", "correcciones"})
            corr_stats = report["sources"]["correcciones"]
            self.assertEqual(corr_stats["rows_in"], 3)
            self.assertEqual(corr_stats["ok"], 2)
            self.assertEqual(corr_stats["rejected"], {"tipo_invalido": 1})
            sft_rows = _read_jsonl(os.path.join(out_dir, "sft_propio_es.jsonl"))
            dpo_rows = _read_jsonl(os.path.join(out_dir, "dpo_propio_es.jsonl"))
            self.assertEqual(len(sft_rows), 2)
            self.assertEqual(len(dpo_rows), 1)
            sft_by_source = {row["source"]: row for row in sft_rows}
            self.assertEqual(sft_by_source["correccion_humana"]["user"], arena["prompt"])
            self.assertEqual(sft_by_source["correccion_humana"]["assistant"], human_1)
            self.assertEqual(sft_by_source["voto_humano"]["assistant"], human_2)
            # La correccion humana gano el duplicado SFT, pero el par DPO de Arena sigue.
            self.assertEqual(dpo_rows[0]["prompt"], arena["prompt"])
            self.assertEqual(dpo_rows[0]["source"], "millm-arena-es")

            # Flag explicito --corrections via modulo/CLI feedback-datasets.
            out2 = os.path.join(tmp, "out_explicit")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = fb.main(
                    [
                        "--out_dir",
                        out2,
                        "--arena",
                        arena_path,
                        "--corrections",
                        corr_path,
                        "--seed",
                        "42",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("SFT=2 | DPO=1", buf.getvalue())
            with open(os.path.join(out2, "feedback_report.json"), "r", encoding="utf-8") as fh:
                report2 = json.load(fh)
            self.assertEqual(report2["sources"]["correcciones"]["ok"], 2)

    def test_messages_flag_is_repeatable_in_build_cli_and_recipe_45(self):
        m1 = {
            "messages": [
                {
                    "role": "user",
                    "content": "¿Cómo se recorre una lista en Python?",
                },
                {
                    "role": "assistant",
                    "content": "Se recorre con un bucle for que visita cada elemento y ejecuta el cuerpo indentado.",
                },
                {
                    "role": "user",
                    "content": "¿Se puede recorrer al revés?",
                },
                {
                    "role": "assistant",
                    "content": "Sí, se puede recorrer al revés usando reversed dentro del mismo bucle for.",
                },
            ]
        }
        m2 = {
            "user": "¿Para qué sirve la función len en Python?",
            "assistant": "La función len devuelve la cantidad de elementos que contiene una secuencia o colección.",
        }
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = os.path.join(tmp, "data")
            p1 = os.path.join(data_dir, "sft_razonamiento_es_multiturno.jsonl")
            p2 = os.path.join(data_dir, "curriculum_estrecho_sft.jsonl")
            _write_jsonl(p1, [m1])
            _write_jsonl(p2, [m2])

            sft_rows, dpo_rows, code_rows, report = fb.build_feedback_datasets(
                messages=[p1, p2], seed=42
            )
            self.assertEqual(dpo_rows, [])
            self.assertEqual(code_rows, [])
            self.assertEqual(report["sources"]["messages"]["rows_in"], 2)
            self.assertEqual(len(sft_rows), 3)
            answers = {row["assistant"] for row in sft_rows}
            self.assertIn(m2["assistant"], answers)
            self.assertIn(
                "Se recorre con un bucle for que visita cada elemento y ejecuta el cuerpo indentado.",
                answers,
            )

            proc = _run_45(tmp)
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            self.assertIn(
                "Fuentes autodetectadas: sft_razonamiento_es_multiturno.jsonl, curriculum_estrecho_sft.jsonl",
                proc.stdout,
            )
            with open(
                os.path.join(data_dir, "propios", "feedback_report.json"), "r", encoding="utf-8"
            ) as fh:
                report_cli = json.load(fh)
            self.assertEqual(set(report_cli["sources"]), {"messages"})
            self.assertEqual(report_cli["sources"]["messages"]["rows_in"], 2)
            self.assertEqual(report_cli["outputs"]["sft"]["rows"], 3)
            self.assertEqual(report_cli["outputs"]["dpo"]["rows"], 0)

            proc_dry = _run_45(
                tmp,
                ["--messages", p1, "--messages", p2, "--dry_run"],
            )
            self.assertEqual(proc_dry.returncode, 0, proc_dry.stdout + "\n" + proc_dry.stderr)
            self.assertIn("Fuentes explicitas: --messages, --messages", proc_dry.stdout)
            command_lines = [
                line for line in proc_dry.stdout.splitlines() if "feedback-datasets" in line
            ]
            self.assertEqual(len(command_lines), 1)
            self.assertEqual(command_lines[0].count("--messages"), 2)
            self.assertIn(p1, command_lines[0])
            self.assertIn(p2, command_lines[0])


if __name__ == "__main__":
    unittest.main()

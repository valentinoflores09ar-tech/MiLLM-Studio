"""Tests Fase 7: Data Factory (dedup MinHash/LSH, naturalidad ES, sinteticos y seguimiento)."""

import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from millm_studio import data_factory as df
from millm_studio.train_sft import encode_multiturn_sft

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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


class _FakeIds:
    def __init__(self, ids):
        self.ids = ids


class _FakeTokenizer:
    def encode(self, text):
        return _FakeIds([(ord(ch) % 89) + 1 for ch in text])


class TestDedupMinHash(unittest.TestCase):
    def test_exact_normalized_keeps_higher_priority_and_reports_drops(self):
        rows = [
            {
                "user": "Hola mundo",
                "assistant": "Una respuesta generada bastante larga para el ejemplo.",
                "source": "generado_auto",
            },
            {
                "user": "  hola   MUNDO ",
                "assistant": "Una respuesta humana bien redactada para el ejemplo.",
                "source": "manual_humano",
            },
            {
                "user": "Hola mundo",
                "assistant": "Una respuesta propia distinta para el ejemplo.",
                "source": "sft_propio",
            },
        ]
        self.assertEqual(df.source_priority("correccion_humana"), 0)
        self.assertEqual(df.source_priority("sft_propio"), 1)
        self.assertEqual(df.source_priority("generado_auto"), 2)

        kept, stats = df.deduplicate_records(
            rows,
            exact_key_fn=lambda r: df.normalize_for_dedup(r["user"]),
            near_dup=False,
        )
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["source"], "manual_humano")
        self.assertEqual(stats["rows_in"], 3)
        self.assertEqual(stats["rows_out"], 1)
        self.assertEqual(stats["clusters"], 1)
        self.assertEqual(stats["duplicates"], 2)
        self.assertEqual(stats["rejected"], {"duplicado_exacto": 2, "duplicado_cercano": 0})
        again, stats_again = df.deduplicate_records(
            rows,
            exact_key_fn=lambda r: df.normalize_for_dedup(r["user"]),
            near_dup=False,
        )
        self.assertEqual(again, kept)
        self.assertEqual(stats_again, stats)

    def test_near_dup_minhash_lsh_groups_and_prefers_human(self):
        base_words = [f"palabra{i}" for i in range(80)]
        near_words = list(base_words)
        near_words[40] = "cambiada"
        text_a = " ".join(base_words)
        text_b = " ".join(near_words)
        text_other = " ".join(f"distinto{i}" for i in range(80))

        self.assertGreater(df.jaccard_estimate_for_text(text_a, text_b), 0.7)
        self.assertLess(df.jaccard_estimate_for_text(text_a, text_other), 0.2)
        self.assertEqual(
            df.jaccard_estimate_for_text(text_a, text_b),
            df.jaccard_estimate_for_text(text_a, text_b),
        )

        rows = [
            {"user": text_a, "assistant": text_a, "source": "generado_auto"},
            {"user": text_b, "assistant": text_b, "source": "manual_humano"},
            {"user": text_other, "assistant": text_other, "source": "sft_propio"},
        ]
        kept, stats = df.deduplicate_records(rows)
        self.assertEqual(len(kept), 2)
        self.assertEqual(kept[0]["source"], "manual_humano")
        self.assertEqual(kept[1]["source"], "sft_propio")
        self.assertEqual(stats["rows_in"], 3)
        self.assertEqual(stats["rows_out"], 2)
        self.assertEqual(stats["clusters"], 1)
        self.assertEqual(stats["duplicates"], 1)
        self.assertEqual(stats["rejected"], {"duplicado_exacto": 0, "duplicado_cercano": 1})

        kept2, stats2 = df.deduplicate_records(rows)
        self.assertEqual(kept2, kept)
        self.assertEqual(stats2, stats)


class TestNaturalityES(unittest.TestCase):
    NEUTRAL = "Una lista guarda elementos ordenados y permite recorrerlos con un bucle for."

    def _check(self, prompt, response, **kwargs):
        kwargs.setdefault("anchor_phrases", ())
        return df.check_naturality_es(prompt, response, **kwargs)

    def test_valid_answers_pass(self):
        self.assertIsNone(self._check("¿Qué es una lista?", self.NEUTRAL))
        with_code = "Podés usar esta función:\n\n```python\ndef doble(valor):\n    return valor * 2\n```"
        self.assertIsNone(self._check("¿Cómo duplico un número?", with_code))

    def test_vacio_and_respuesta_corta(self):
        self.assertEqual(self._check("¿Qué es?", ""), "vacio")
        self.assertEqual(self._check("¿Qué es?", "   "), "vacio")
        self.assertEqual(self._check("¿Qué es?", "dos palabras"), "respuesta_corta")

    def test_eco_prompt(self):
        prompt = "¿Cómo funciona una lista en Python?"
        self.assertEqual(
            self._check(prompt, "¿cómo funciona una lista en python?"),
            "eco_prompt",
        )

    def test_placeholder(self):
        self.assertEqual(
            self._check(
                "¿Cómo me registro?",
                "Hola {{nombre}}, completá tus datos para crear la cuenta.",
            ),
            "placeholder",
        )
        self.assertTrue(df._has_placeholder("Hola <TU_NOMBRE>, escribinos."))
        self.assertFalse(df._has_placeholder("<p>Hola mundo</p>"))

    def test_loop_por_4gramas_repetidos(self):
        response = "esto es una prueba repetida " * 3
        self.assertEqual(self._check("¿Qué es una prueba?", response), "loop")

    def test_loop_por_palabra_dominante(self):
        response = "python " * 6 + "lenguaje claro con muchos ejemplos variados para practicar hoy"
        self.assertEqual(self._check("¿Qué lenguaje usás?", response), "loop")

    def test_ancla_repetida_y_frecuencia(self):
        phrase = "muchas gracias por tu ayuda"
        response = "Muchas gracias por tu ayuda, seguimos trabajando juntos en el proyecto."
        self.assertEqual(
            df.check_naturality_es(
                "¿Nos seguimos hablando?",
                response,
                anchor_freq={phrase: 0.5},
                anchor_phrases=(phrase,),
            ),
            "ancla_repetida",
        )
        self.assertIsNone(
            df.check_naturality_es(
                "¿Nos seguimos hablando?",
                response,
                anchor_freq={phrase: 0.0},
                anchor_phrases=(phrase,),
            )
        )
        freqs = df.compute_anchor_frequencies(
            [response, "Una respuesta común sin la frase indicada."],
            anchor_phrases=(phrase,),
        )
        self.assertAlmostEqual(freqs[phrase], 0.5)

    def test_batch_anchor_threshold_configurable(self):
        phrase = "muchas gracias por tu ayuda"
        rows = [
            {"user": "¿Nos ayudás?", "assistant": "Muchas gracias por tu ayuda, resolvimos el problema entre todos."}
            for _ in range(2)
        ] + [
            {
                "user": f"¿Pregunta {idx}?",
                "assistant": f"Respuesta neutral numero {idx} sobre temas generales de programacion y datos.",
            }
            for idx in range(58)
        ]
        kept, rejected = df.filter_naturality_batch(rows, anchor_phrases=(phrase,))
        self.assertEqual(len(kept), 58)
        self.assertEqual(rejected, {"ancla_repetida": 2})

    def test_formato_y_python(self):
        unbalanced = "Acá tenés un ejemplo de código:\n```python\nprint(\"hola\")\n"
        self.assertEqual(self._check("¿Me mostrás código?", unbalanced), "formato_invalido")
        broken = "Mirá esta función con un error de sintaxis:\n\n```python\ndef roto(:\n    pass\n```"
        self.assertEqual(self._check("¿Me mostrás una función?", broken), "python_invalido")


class TestSyntheticFollowupsAndReport(unittest.TestCase):
    def test_synthetic_code_and_text_verification(self):
        valid_text = {
            "user": "¿Cuánto es 2 más 2?",
            "assistant": "La suma de 2 más 2 da como resultado cuatro.",
            "source": "factory_synthetic_text",
            "_keywords": ("cuatro",),
        }
        bad_text = {
            "user": "¿Cuánto es 2 más 2?",
            "assistant": "La suma de 2 más 2 da como resultado cinco.",
            "source": "factory_synthetic_text",
            "_keywords": ("cuatro",),
        }
        valid_code = {
            "user": "Escribi una funcion que devuelva 3.",
            "assistant": "```python\ndef f():\n    return 3\n```",
            "source": "factory_synthetic_code",
            "_tests": ("assert f() == 3",),
        }
        bad_code = {
            "user": "Escribi una funcion que devuelva 4.",
            "assistant": "```python\ndef g():\n    return 5\n```",
            "source": "factory_synthetic_code",
            "_tests": ("assert g() == 4",),
        }
        with mock.patch.object(df, "build_text_synthetics", return_value=[valid_text, bad_text]), \
             mock.patch.object(df, "build_code_synthetics", return_value=[valid_code, bad_code]):
            sft_rows, _multi, report = df.generate_factory_dataset(with_synthetic=True, seed=42)
        stages = {stage["name"]: stage for stage in report["stages"]}
        self.assertEqual(stages["synthetic"]["generated"], 4)
        self.assertEqual(stages["synthetic"]["rows_out"], 2)
        self.assertEqual(stages["synthetic"]["rejected"], {"ast_test": 1, "rubrica": 1})
        sources = [row["source"] for row in sft_rows]
        self.assertIn("factory_synthetic_text", sources)
        self.assertIn("factory_synthetic_code", sources)
        self.assertEqual(len([r for r in sft_rows if r["source"] == "factory_synthetic_text"]), 1)
        self.assertEqual(len([r for r in sft_rows if r["source"] == "factory_synthetic_code"]), 1)
        self.assertTrue(all(set(row) == {"user", "assistant", "source", "id"} for row in sft_rows))

    def test_followups_messages_structure_and_multiturn_mask(self):
        sft_rows, multi_rows, report = df.generate_factory_dataset(with_followups=True, seed=42)
        stages = {stage["name"]: stage for stage in report["stages"]}
        self.assertEqual(len(sft_rows), 6)
        self.assertEqual(len(multi_rows), 6)
        self.assertEqual(stages["followups"]["generated"], 6)
        self.assertEqual(stages["followups"]["rows_out"], 6)
        self.assertEqual(stages["followups"]["rejected"], {})

        tok = _FakeTokenizer()
        for row in multi_rows:
            self.assertEqual(set(row), {"messages", "source", "id"})
            self.assertEqual(row["source"], "factory_followup")
            msgs = row["messages"]
            self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "user", "assistant"])
            self.assertTrue(all(m["content"].strip() for m in msgs))
            encoded = encode_multiturn_sft(tok, msgs, max_len=4096)
            self.assertIsNotNone(encoded)
            full_ids, labels = encoded
            self.assertEqual(len(full_ids), len(labels))
            self.assertIn(-100, labels)
            self.assertTrue(any(label != -100 for label in labels))
            unmasked = [(i, lab) for i, lab in enumerate(labels) if lab != -100]
            self.assertGreater(len(unmasked), 0)
            for pos, lab in unmasked:
                self.assertEqual(lab, full_ids[pos])
            masked_positions = [i for i, lab in enumerate(labels) if lab == -100]
            self.assertTrue(masked_positions)
            self.assertGreater(unmasked[0][0], 0)

    def test_report_counters_close_and_no_raw_text(self):
        prompt = "¿Qué es una variable en Python?"
        answer = "Una variable es un nombre que referencia un valor guardado en memoria y se usa en todo el programa."
        with tempfile.TemporaryDirectory() as tmp:
            inp = os.path.join(tmp, "entrada.jsonl")
            rows = [
                {"user": prompt, "assistant": answer},
                {"user": "  ¿qué es una variable en python?  ", "assistant": answer},
                {"user": "Pregunta corta", "assistant": "Muy corta"},
                "{esto no es json",
                {},
                {"user": "", "assistant": "algo"},
                "",
                {
                    "messages": [
                        {"role": "user", "content": "¿Cómo se declara una lista vacía en Python?"},
                        {
                            "role": "assistant",
                            "content": "Se declara con corchetes vacíos así:\n\n```python\nvacia = []\n```",
                        },
                    ]
                },
            ]
            _write_jsonl(inp, rows)
            sft_rows, multi_rows, report = df.generate_factory_dataset(
                [f"sft:{inp}"], seed=42, with_synthetic=False, with_followups=False
            )
            self.assertEqual(len(sft_rows), 2)
            self.assertEqual(multi_rows, [])
            with open(inp, "rb") as fh:
                sha = hashlib.sha256(fh.read()).hexdigest()
            self.assertEqual(report["inputs"][0]["sha256"], sha)
            self.assertEqual(report["inputs"][0]["rows"], 7)
            stages = {stage["name"]: stage for stage in report["stages"]}

            norm = stages["normalize"]
            self.assertEqual(norm["rows_out"], 4)
            self.assertEqual(norm["rows_in"], norm["rows_out"] + sum(norm["rejected"].values()))
            self.assertEqual(norm["rejected"], {"formato_invalido": 1, "json_invalido": 1, "vacio": 1})

            dedup = stages["dedup"]
            self.assertEqual(dedup["rows_in"], norm["rows_out"])
            self.assertEqual(dedup["rows_out"], 3)
            self.assertEqual(dedup["duplicates"], 1)
            self.assertEqual(dedup["rows_out"] + dedup["duplicates"], dedup["rows_in"])

            nat = stages["naturality"]
            self.assertEqual(nat["rows_in"], dedup["rows_out"])
            self.assertEqual(nat["rows_out"], 2)
            self.assertEqual(nat["rejected"], {"respuesta_corta": 1})
            self.assertEqual(nat["rows_out"] + sum(nat["rejected"].values()), nat["rows_in"])

            synth = stages["synthetic"]
            self.assertEqual(synth["generated"], 0)
            self.assertEqual(synth["rows_out"] + sum(synth["rejected"].values()), synth["generated"])
            foll = stages["followups"]
            self.assertEqual(foll["generated"], 0)
            self.assertEqual(foll["rows_out"] + sum(foll["rejected"].values()), foll["generated"])

            report_text = json.dumps(report, ensure_ascii=False)
            self.assertNotIn(prompt, report_text)
            self.assertNotIn("referencia un valor", report_text)
            self.assertNotIn("corchetes", report_text)
            self.assertEqual(report["outputs"], {"sft": "sft_factory_es.jsonl", "multiturn": "sft_factory_multiturn_es.jsonl"})

            out1 = os.path.join(tmp, "out1")
            out2 = os.path.join(tmp, "out2")
            sft2, multi2, report2 = df.generate_factory_dataset(
                [f"sft:{inp}"], seed=42, with_synthetic=False, with_followups=False
            )
            self.assertEqual(sft_rows, sft2)
            self.assertEqual(multi_rows, multi2)
            self.assertEqual(report, report2)
            df.write_factory_outputs(out1, sft_rows, multi_rows, report)
            df.write_factory_outputs(out2, sft2, multi2, report2)
            for name in (df.OUTPUT_SFT, df.OUTPUT_MULTITURN, df.OUTPUT_REPORT):
                with open(os.path.join(out1, name), "rb") as f1, open(os.path.join(out2, name), "rb") as f2:
                    self.assertEqual(f1.read(), f2.read())
            self.assertEqual({row["source"] for row in sft_rows}, {"sft"})
            self.assertTrue(all(set(row) == {"user", "assistant", "source", "id"} for row in sft_rows))

    def test_cli_data_factory_and_missing_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            inp = os.path.join(tmp, "in.jsonl")
            _write_jsonl(
                inp,
                [
                    {
                        "user": "¿Qué es un diccionario en Python?",
                        "assistant": "Un diccionario guarda pares de clave y valor y permite buscar cada valor por su clave.",
                    }
                ],
            )
            out_dir = os.path.join(tmp, "out")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "millm_studio",
                    "data-factory",
                    "--work_dir",
                    tmp,
                    "--out_dir",
                    out_dir,
                    "--input",
                    f"sft:{inp}",
                    "--seed",
                    "11",
                    "--with_followups",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            self.assertIn("Data Factory lista", proc.stdout)
            for name in (df.OUTPUT_SFT, df.OUTPUT_MULTITURN, df.OUTPUT_REPORT):
                self.assertTrue(os.path.isfile(os.path.join(out_dir, name)), name)
            with open(os.path.join(out_dir, df.OUTPUT_REPORT), encoding="utf-8") as fh:
                report = json.load(fh)
            self.assertEqual(report["version"], 1)
            self.assertEqual(report["seed"], 11)
            self.assertEqual(len(_read_jsonl(os.path.join(out_dir, df.OUTPUT_SFT))), 1)
            self.assertEqual(len(_read_jsonl(os.path.join(out_dir, df.OUTPUT_MULTITURN))), 1)

            missing_out = os.path.join(tmp, "missing_out")
            rc = df.main(["--input", f"sft:{os.path.join(tmp, 'no_existe.jsonl')}", "--out_dir", missing_out])
            self.assertEqual(rc, 2)
            self.assertFalse(os.path.exists(missing_out))


class TestRecipe43And44DryRun(unittest.TestCase):
    def _run(self, script, work_dir):
        return subprocess.run(
            [sys.executable, "-B", script, "--work_dir", work_dir, "--dry_run"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=60,
        )

    def test_recipe_43_dry_run_autodetect_and_explicit(self):
        script = os.path.join(REPO_ROOT, "training_scripts", "43_data_factory_es.py")
        with tempfile.TemporaryDirectory() as tmp:
            proc = self._run(script, tmp)
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            self.assertIn("data-factory", proc.stdout)
            self.assertIn("--with_synthetic", proc.stdout)
            self.assertIn("--with_followups", proc.stdout)
            self.assertEqual(os.listdir(tmp), [])

            data_dir = os.path.join(tmp, "data")
            os.makedirs(data_dir)
            known = os.path.join(data_dir, "sft_razonamiento_es_multiturno.jsonl")
            with open(known, "w", encoding="utf-8") as fh:
                fh.write("{}\n")
            before = sorted(os.listdir(tmp)), sorted(os.listdir(data_dir))
            proc2 = self._run(script, tmp)
            self.assertEqual(proc2.returncode, 0, proc2.stdout + "\n" + proc2.stderr)
            self.assertIn("Entradas autodetectadas: 1", proc2.stdout)
            self.assertIn(f"--input {shlex.quote(f'sft:{known}')}", proc2.stdout)
            self.assertEqual((sorted(os.listdir(tmp)), sorted(os.listdir(data_dir))), before)

            proc3 = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    script,
                    "--work_dir",
                    tmp,
                    "--input",
                    f"sft:{known}",
                    "--no_synthetic",
                    "--no_followups",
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
            self.assertNotIn("--with_synthetic", proc3.stdout)
            self.assertNotIn("--with_followups", proc3.stdout)

    def test_recipe_44_dry_run_sft_one_epoch_and_dpo(self):
        script = os.path.join(REPO_ROOT, "training_scripts", "44_sft_1epoca_y_dpo_seguimiento.py")
        with tempfile.TemporaryDirectory() as tmp:
            proc = self._run(script, tmp)
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            self.assertIn("sft", proc.stdout)
            self.assertIn("--epochs 1", proc.stdout)
            self.assertIn("dpo", proc.stdout)
            self.assertIn("dpo_propio_es.jsonl", proc.stdout)
            self.assertIn("--steps 100", proc.stdout)
            self.assertEqual(os.listdir(tmp), [])


class TestRubricHelper(unittest.TestCase):
    def test_rubric_check_es_ignores_accents_and_requires_all_keywords(self):
        self.assertTrue(df.rubric_check_es("La suma da como resultado CUATRO.", ("cuatro",)))
        self.assertTrue(df.rubric_check_es("Un triangulo tiene tres lados rectos.", ("tres", "lados")))
        self.assertFalse(df.rubric_check_es("Un triangulo tiene tres lados rectos.", ("tres", "vertices")))


if __name__ == "__main__":
    unittest.main()

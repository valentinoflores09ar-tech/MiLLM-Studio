"""Tests Fase 7: validez y ejecucion simulada de la seccion 8 del notebook Colab."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB_PATH = os.path.join(REPO_ROOT, "notebooks", "MiLLM_Studio_Colab.ipynb")
SEC8_MD_ID = "sec8-datos-propios-factory-md"
SEC8_CODE_ID = "sec8-datos-propios-factory-code"


def _load_notebook():
    with open(NB_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _cell_by_id(nb, cell_id):
    for cell in nb["cells"]:
        if cell.get("id") == cell_id:
            return cell
    return None


class TestNotebookPhase7Section(unittest.TestCase):
    def test_notebook_json_structure_and_legacy_contracts(self):
        with open(NB_PATH, "rb") as fh:
            raw_bytes = fh.read()
        self.assertTrue(raw_bytes.endswith(b"\n"))
        nb = json.loads(raw_bytes.decode("utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(nb["metadata"].get("accelerator"), "GPU")
        self.assertGreaterEqual(len(nb["cells"]), 18)

        ids = [cell.get("id") for cell in nb["cells"]]
        self.assertTrue(all(ids))
        self.assertEqual(len(ids), len(set(ids)))
        for cell in nb["cells"]:
            self.assertIn(cell["cell_type"], ("markdown", "code"))
            self.assertIsInstance(cell["source"], list)
            self.assertTrue(all(isinstance(line, str) for line in cell["source"]))
            self.assertIsInstance(cell.get("metadata"), dict)
            if cell["cell_type"] == "code":
                self.assertIsNone(cell.get("execution_count"))
                self.assertIsInstance(cell.get("outputs"), list)
                src = "".join(cell["source"])
                compile(src, cell["id"], "exec")

        raw_text = raw_bytes.decode("utf-8")
        self.assertIn("val_bpb", raw_text)
        self.assertIn("--golden", raw_text)
        self.assertIn("export-gguf", raw_text)
        self.assertNotIn("colab.exe", raw_text)

        intro = "".join(nb["cells"][0]["source"])
        for marker in (
            "1. Diagnóstico",
            "2. Clonado",
            "3. Construcción",
            "4. Ablación",
            "5. Entrenamiento",
            "6. Evaluación",
            "7. Plantilla opcional",
            "8. Datos propios y Data Factory",
        ):
            self.assertIn(marker, intro)

    def test_section_8_cells_content_and_order(self):
        nb = _load_notebook()
        md_cell = _cell_by_id(nb, SEC8_MD_ID)
        code_cell = _cell_by_id(nb, SEC8_CODE_ID)
        self.assertIsNotNone(md_cell)
        self.assertIsNotNone(code_cell)
        self.assertEqual(md_cell["cell_type"], "markdown")
        self.assertEqual(code_cell["cell_type"], "code")

        md = "".join(md_cell["source"])
        for snippet in (
            "## 8. Datos propios y Data Factory",
            "45_datasets_propios_retroalimentacion.py",
            "43_data_factory_es.py",
            "44_sft_1epoca_y_dpo_seguimiento.py",
            "data/sft_chat.base.jsonl",
            "feedback_report.json",
            "factory_report.json",
            "--dry_run",
            "RUN_FASE7 = False",
        ):
            self.assertIn(snippet, md)

        code = "".join(code_cell["source"])
        for snippet in (
            'RUN_FASE7 = False  #@param {type:"boolean"}',
            "FASE7_WORK_DIR = globals().get(\"ACTIVE_WORK_DIR\", \"/content/mi_llm\")",
            "training_scripts/45_datasets_propios_retroalimentacion.py",
            "training_scripts/43_data_factory_es.py",
            "training_scripts/44_sft_1epoca_y_dpo_seguimiento.py",
            'cmd.append("--dry_run")',
            "subprocess.run(cmd, check=True)",
            "feedback_report.json",
            "factory_report.json",
        ):
            self.assertIn(snippet, code)
        self.assertLess(code.index("cmd_45 = ["), code.index("cmd_43 = ["))
        self.assertLess(code.index("cmd_43 = ["), code.index("cmd_44 = ["))
        self.assertIn("(cmd_45, cmd_43, cmd_44)", code)

        # La seccion 8 queda al final del notebook, despues de las secciones 1-7.
        self.assertEqual(nb["cells"][-2]["id"], SEC8_MD_ID)
        self.assertEqual(nb["cells"][-1]["id"], SEC8_CODE_ID)

    def test_section_8_default_dry_run_invokes_45_43_44(self):
        nb = _load_notebook()
        src = "".join(_cell_by_id(nb, SEC8_CODE_ID)["source"])
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append((list(cmd), dict(kwargs)))
            return None

        buf = io.StringIO()
        with mock.patch.object(subprocess, "run", side_effect=fake_run):
            with contextlib.redirect_stdout(buf):
                exec(compile(src, SEC8_CODE_ID, "exec"), {})

        self.assertEqual(len(calls), 3)
        expected_scripts = [
            "45_datasets_propios_retroalimentacion.py",
            "43_data_factory_es.py",
            "44_sft_1epoca_y_dpo_seguimiento.py",
        ]
        for (cmd, kwargs), script_name in zip(calls, expected_scripts):
            self.assertEqual(cmd[0], sys.executable)
            self.assertEqual(os.path.basename(cmd[1]), script_name)
            self.assertEqual(cmd[-1], "--dry_run")
            self.assertIn("--work_dir", cmd)
            self.assertEqual(cmd[cmd.index("--work_dir") + 1], "/content/mi_llm")
            self.assertEqual(kwargs, {"check": True})
        self.assertIn("RUN_FASE7=False", buf.getvalue())

    def test_section_8_real_mode_reads_reports_without_gpu(self):
        nb = _load_notebook()
        src = "".join(_cell_by_id(nb, SEC8_CODE_ID)["source"])
        self.assertEqual(src.count("RUN_FASE7 = False"), 1)
        src_real = src.replace("RUN_FASE7 = False", "RUN_FASE7 = True", 1)
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append((list(cmd), dict(kwargs)))
            return None

        with tempfile.TemporaryDirectory() as tmp:
            propios = os.path.join(tmp, "data", "propios")
            factory_dir = os.path.join(tmp, "data", "factory")
            os.makedirs(propios)
            os.makedirs(factory_dir)
            with open(os.path.join(propios, "feedback_report.json"), "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "outputs": {
                            "sft": {"path": "sft_propio_es.jsonl", "rows": 4},
                            "dpo": {"path": "dpo_propio_es.jsonl", "rows": 3},
                        }
                    },
                    fh,
                )
            with open(os.path.join(factory_dir, "factory_report.json"), "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "stages": [
                            {"name": "normalize", "rows_out": 4},
                            {"name": "dedup", "rows_out": 3},
                        ]
                    },
                    fh,
                )

            buf = io.StringIO()
            with mock.patch.object(subprocess, "run", side_effect=fake_run):
                with contextlib.redirect_stdout(buf):
                    exec(compile(src_real, SEC8_CODE_ID, "exec"), {"ACTIVE_WORK_DIR": tmp})

        self.assertEqual(len(calls), 3)
        for cmd, kwargs in calls:
            self.assertNotIn("--dry_run", cmd)
            self.assertEqual(cmd[cmd.index("--work_dir") + 1], tmp)
            self.assertEqual(kwargs, {"check": True})
        out = buf.getvalue()
        self.assertIn("Datasets propios:", out)
        self.assertIn("sft_propio_es.jsonl", out)
        self.assertIn("dpo_propio_es.jsonl", out)
        self.assertIn("Data Factory:", out)
        self.assertIn('"normalize": 4', out)
        self.assertIn('"dedup": 3', out)

    def test_section_8_real_mode_without_reports_does_not_fail(self):
        nb = _load_notebook()
        src = "".join(_cell_by_id(nb, SEC8_CODE_ID)["source"])
        src_real = src.replace("RUN_FASE7 = False", "RUN_FASE7 = True", 1)
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with mock.patch.object(subprocess, "run", return_value=None):
                with contextlib.redirect_stdout(buf):
                    exec(compile(src_real, SEC8_CODE_ID, "exec"), {"ACTIVE_WORK_DIR": tmp})
        out = buf.getvalue()
        self.assertNotIn("Datasets propios:", out)
        self.assertNotIn("Data Factory:", out)


if __name__ == "__main__":
    unittest.main()

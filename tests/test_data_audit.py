"""Pruebas offline para millm_studio/data_audit.py."""

import tempfile
import unittest
from pathlib import Path

from millm_studio.data_audit import (
    DataAuditTracker,
    classify_text_issue,
    filter_jsonl_pairs,
    has_mojibake,
    oasst_row_passes_labels,
)


class DataAuditTests(unittest.TestCase):
    def test_detects_mojibake_and_control_bytes(self):
        self.assertTrue(has_mojibake("Hola Ã©sto estÃ¡ roto"))
        self.assertTrue(has_mojibake("texto\x00nulo"))
        self.assertFalse(has_mojibake("Hola, ¿cómo estás hoy?"))

    def test_blocks_false_mental_diagnosis_and_insults(self):
        self.assertEqual(
            classify_text_issue("Vos tenés una enfermedad mental grave, andate."),
            "medical_insult",
        )
        self.assertEqual(
            classify_text_issue("Sos un idiota inútil."),
            "toxicity",
        )
        self.assertEqual(
            classify_text_issue("Mejor matate ahora mismo."),
            "toxicity",
        )
        self.assertIsNone(
            classify_text_issue("Si estás cansado, descansá un rato y tomá agua.")
        )

    def test_oasst_label_filtering(self):
        bad = {"labels": {"name": ["toxicity", "quality"], "value": [0.7, 0.8]}}
        ok, reason = oasst_row_passes_labels(bad)
        self.assertFalse(ok)
        self.assertEqual(reason, "oasst_toxicity")

        low_q = {"labels": {"name": ["toxicity", "quality"], "value": [0.05, 0.3]}}
        ok2, reason2 = oasst_row_passes_labels(low_q)
        self.assertFalse(ok2)
        self.assertEqual(reason2, "oasst_low_quality")

        good = {"labels": {"name": ["toxicity", "spam", "quality"], "value": [0.02, 0.0, 0.9]}}
        ok3, reason3 = oasst_row_passes_labels(good)
        self.assertTrue(ok3)
        self.assertIsNone(reason3)

    def test_filter_jsonl_and_write_report(self):
        tracker = DataAuditTracker()
        rows = [
            {"user": "Hola", "assistant": "¡Hola! ¿En qué te ayudo hoy?", "source": "chat"},
            {"user": "Estoy triste", "assistant": "Tenés una enfermedad mental.", "source": "casual"},
            {"user": "Explicá Python", "assistant": "CÃ³digo roto ï¿½", "source": "web"},
        ]
        kept = filter_jsonl_pairs(rows, tracker)
        self.assertEqual(len(kept), 1)

        with tempfile.TemporaryDirectory() as tmp:
            rp = Path(tmp) / "data_audit_report.json"
            rep = tracker.write_json(rp)
            self.assertTrue(rp.is_file())
            self.assertEqual(rep["total_accepted"], 1)
            self.assertEqual(rep["total_rejected"], 2)
            self.assertEqual(rep["rejected_by_reason"]["medical_insult"], 1)
            self.assertEqual(rep["rejected_by_reason"]["mojibake"], 1)


if __name__ == "__main__":
    unittest.main()

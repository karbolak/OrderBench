import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from orderbench.__main__ import DATA, main
from orderbench.enhanced import EnhancedBaseline
from orderbench.evaluate import load_cases, replay


class ChallengeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = EnhancedBaseline(DATA / "catalogue.csv")

    def test_preserves_original_text_and_checks_units(self):
        source = "  Could you send six pcs M8x25?"
        order = self.parser(source + "\nclear tape: 2 rolls").draft
        self.assertEqual(order.status, "ready_for_approval")
        self.assertEqual(order.lines[0].source_text, source)
        self.assertEqual(order.lines[0].item.quantity, 6)
        self.assertEqual(order.lines[1].item.unit, "roll")
        for text in ("M8 bolts: four each", "M8 washers: 2 pieces", "Send zero packs zip ties"):
            self.assertEqual(self.parser(text).draft.status, "needs_review")

    def test_challenge_integrity(self):
        cases = load_cases(DATA / "challenge.json")
        self.assertEqual(len(cases), 100)
        self.assertEqual(len({case.filename for case in cases}), len(cases))
        self.assertEqual(len({case.email.split("\n\n")[1] for case in cases}), len(cases))
        for case in cases:
            for item in case.expected_order or ():
                product = self.parser.products_by_sku[item.sku.lower()]
                self.assertEqual(product.unit, item.unit)
                self.assertGreater(item.quantity, 0)
        report = replay(cases, self.parser)
        self.assertEqual(report["required_reviews_routed_correctly"], 40)
        self.assertEqual(report["incorrect_drafts_marked_ready"], 0)

    @patch.dict("os.environ", GEMINI_API_KEY="test")
    @patch("orderbench.gemini.GeminiModel.__call__")
    def test_independent_repeats_detect_changes_and_resume(self, model):
        model.side_effect = [
            ({"0": {"review_reason": "uncertain"}}, 0),
            ({"0": {"sku": "NUT-M8", "quantity": 3, "unit": "each"}}, 0),
        ]
        with tempfile.TemporaryDirectory() as folder:
            labels = Path(folder) / "one.json"
            labels.write_text(json.dumps([{
                "email": "one", "body": "three pieces M8 nuts",
                "expected_order": [{"sku": "NUT-M8", "quantity": 3, "unit": "each"}],
            }]))
            args = ["orderbench", "experiment", "--labels", str(labels), "--run-dir", folder,
                    "--enhanced", "--interval", "0", "--repeat", "2"]
            with patch("sys.argv", args), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                main()
                main()
            self.assertEqual(model.call_count, 2)
            result = json.loads((Path(folder) / "consistency.json").read_text())["results"]
            self.assertEqual(result["llm"]["changed_emails"], ["one"])
            self.assertEqual(result["llm"]["accuracy_by_run"], [0, 1])
            self.assertEqual(result["hybrid"]["agreement_rate"], 1)

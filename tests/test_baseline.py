import unittest
from pathlib import Path

from orderbench.baseline import Baseline
from orderbench.drafts import MatchedLine, OrderItem, ReviewLine


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        catalogue = Path(__file__).resolve().parents[1] / "data" / "catalogue.csv"
        cls.baseline = Baseline(catalogue)

    def test_ambiguous_request_preserves_matched_lines(self):
        source = "40 M8 bolts like last time"
        draft = self.baseline(f"2 boxes of M8 washers\n{source}").draft

        self.assertEqual(draft.status, "needs_review")
        matched, unresolved = draft.lines
        self.assertEqual(matched, MatchedLine(OrderItem("WSH-M8-100", 2, "box"), "2 boxes of M8 washers"))
        self.assertIsInstance(unresolved, ReviewLine)
        self.assertEqual(unresolved.source_text, source)
        self.assertIn("Several catalogue products", unresolved.reason)
        self.assertEqual(unresolved.candidate_skus, ("BLT-M8-25", "BLT-M8-40"))

    def test_unit_mismatch_goes_to_review(self):
        source = "15 each WSH-M8-100"
        draft = self.baseline(source).draft

        self.assertEqual(draft.status, "needs_review")
        self.assertEqual(draft.lines, (ReviewLine(
            source, "Requested unit 'each' differs from catalogue unit 'box'.", ("WSH-M8-100",)
        ),))

    def test_fractional_quantity_goes_to_review(self):
        draft = self.baseline("1.5 packs black zip ties").draft

        self.assertEqual(draft.status, "needs_review")
        self.assertIn("positive whole number", draft.lines[0].reason)

    def test_exact_sku_and_alias_are_ready(self):
        result = self.baseline("4 rolls TAPE-CLR-48\n  - 2 packs zip ties")

        self.assertEqual(result.draft.status, "ready_for_approval")
        self.assertEqual(result.draft.lines, (
            MatchedLine(OrderItem("TAPE-CLR-48", 4, "roll"), "4 rolls TAPE-CLR-48"),
            MatchedLine(OrderItem("TIE-BLK-200", 2, "pack"), "  - 2 packs zip ties"),
        ))
        self.assertEqual(result.model_calls, 0)
        self.assertEqual(result.estimated_api_spend_usd, 0.0)

    def test_empty_body_goes_to_review(self):
        draft = self.baseline("Subject: Order\n\nThanks").draft

        self.assertEqual(draft.status, "needs_review")
        self.assertIn("No order lines", draft.lines[0].reason)

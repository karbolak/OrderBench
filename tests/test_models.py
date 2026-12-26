import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from orderbench.__main__ import DATA, main
from orderbench.baseline import Baseline
from orderbench.models import ModelDrafter


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.baseline = Baseline(DATA / "catalogue.csv")
        self.model = Mock()
        self.hybrid = ModelDrafter(self.baseline, self.model, hybrid=True)
        self.nuts = {"sku": "NUT-M8", "quantity": 3, "unit": "each"}

    def test_only_eligible_lines_are_sent_together(self):
        self.model.return_value = ({"1": self.nuts, "3": self.nuts}, 0.01)
        email = "1 box M8 washers\nThree each M8 nuts\n40 M8 bolts like last time\nNUT-M8 3 each"
        result = self.hybrid(email)
        self.model.assert_called_once_with({"1": "Three each M8 nuts", "3": "NUT-M8 3 each"})
        self.assertEqual(result.draft.status, "needs_review")
        self.assertEqual(result.draft.lines[0].item.sku, "WSH-M8-100")
        self.assertEqual(result.draft.lines[1].item.quantity, 3)
        self.assertEqual(result.draft.lines[2].candidate_skus, ("BLT-M8-25", "BLT-M8-40"))
        self.assertEqual(result.draft.lines[3].source_text, "NUT-M8 3 each")

    def test_skip_ready_orders_and_known_conflicts(self):
        for email in ("2 each M8 nuts", "3 boxes M8 nuts", "0 each M8 nuts", ""):
            self.assertEqual(self.hybrid(email), self.baseline(email))
        self.model.assert_not_called()

    def test_hybrid_routes_conditional_and_incomplete_requests_to_review(self):
        self.model.return_value = ({"0": self.nuts}, 0.01)
        requests = (
            ("Use whatever cable ties you have, two packs.", "substitution"),
            ("4 packs zip ties or the closest equivalent under $12", "substitution"),
            ("3 packs black zip ties unless white is in stock", "availability"),
            ("5 boxes of washers, SIZE  TO FOLLOW", "specification"),
        )
        for source, reason in requests:
            with self.subTest(source=source):
                result = self.hybrid(source)
                self.assertEqual(result.draft.status, "needs_review")
                self.assertEqual(result.draft.lines[0].source_text, source)
                self.assertIn(reason, result.draft.lines[0].reason.lower())
                self.assertEqual(result.model_calls, 0)
        self.model.assert_not_called()

    def test_hybrid_preserves_other_lines_when_a_condition_requires_review(self):
        source = "If tape is unavailable cancel everything."
        self.model.return_value = ({"2": self.nuts}, 0.01)
        result = self.hybrid(f"2 rolls clear tape\n{source}\nNUT-M8 3 each")
        self.model.assert_called_once_with({"2": "NUT-M8 3 each"})
        self.assertEqual(result.draft.status, "needs_review")
        self.assertEqual(result.draft.lines[0].item.sku, "TAPE-CLR-48")
        self.assertEqual(result.draft.lines[1].source_text, source)
        self.assertEqual(result.draft.lines[2].item.sku, "NUT-M8")

    def test_invalid_responses_require_review_and_count_spend(self):
        llm = ModelDrafter(self.baseline, self.model, hybrid=False)
        for answer in ({}, [], {"1": self.nuts}, {"0": dict(self.nuts, quantity=True)},
                       {"0": dict(self.nuts, sku="unknown")}, {"0": dict(self.nuts, unit="box")}):
            with self.subTest(answer=answer):
                self.model.return_value = (answer, 0.03)
                result = llm("3 each M8 nuts")
                self.assertEqual(result.draft.status, "needs_review")
                self.assertEqual(result.model_calls, 1)
                self.assertEqual(result.estimated_api_spend_usd, 0.03)

    @patch.dict("os.environ", OPENAI_API_KEY="test")
    @patch("orderbench.models.urlopen")
    def test_compare_cli_with_simulated_api(self, urlopen):
        def respond(request, timeout):
            payload = json.loads(request.data)
            lines = json.loads(payload["messages"][1]["content"])
            answers = {key: {"review_reason": "Uncertain product"} for key in lines}
            response = {
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(answers)}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }
            return io.BytesIO(json.dumps(response).encode())

        urlopen.side_effect = respond
        argv = ["orderbench", "compare", "--model", "test", "--input-rate", "1",
                "--output-rate", "5", "--labels", str(DATA / "examples/labels.json")]
        with patch("sys.argv", argv), redirect_stdout(io.StringIO()) as stdout:
            main()
        results = json.loads(stdout.getvalue())["results"]
        self.assertEqual([report["emails"] for report in results.values()], [2, 2, 2])
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(results["hybrid"]["model_calls"], 0)
        self.assertEqual(results["llm"]["estimated_api_spend_usd"], 0.0004)
        self.assertIsNone(results["llm"]["estimated_api_cost_per_correct_draft_usd"])

import unittest

from orderbench.drafts import Draft, DraftResult, MatchedLine, OrderItem, ReviewLine
from orderbench.evaluate import ReplayCase, replay


class ReplayTests(unittest.TestCase):
    def test_scores_orders_and_aggregates_calls_for_any_drafter(self):
        bolts = OrderItem("BLT-M8-25", 4, "each")
        nuts = OrderItem("NUT-M8", 4, "each")
        ready = DraftResult(Draft((MatchedLine(bolts, "bolts"), MatchedLine(nuts, "nuts"))), 1, 0.02)
        needs_review = DraftResult(Draft((MatchedLine(bolts, "bolts"), ReviewLine("nuts", "unknown"))), 1, 0.01)
        results = {"correct": ready, "guessed": ready, "extra": ready, "review": needs_review}

        report = replay([
            ReplayCase("correct", (nuts, bolts)),
            ReplayCase("guessed", None),
            ReplayCase("extra", (bolts,)),
            ReplayCase("review", (bolts, nuts)),
        ], results.__getitem__, details=True)

        self.assertEqual([row["outcome"] for row in report["cases"]],
                         ["correct_draft", "incorrect_ready", "incorrect_ready", "missed_draft"])
        self.assertEqual(report["cases"][3]["draft"]["lines"][1]["review_reason"], "unknown")
        self.assertEqual(report["draftable_emails_sent_to_review"], 1)
        self.assertEqual(report["required_reviews_routed_correctly"], 0)
        self.assertEqual(report["correct_whole_drafts"], 1)
        self.assertEqual(report["whole_order_accuracy"], 0.25)
        self.assertEqual(report["incorrect_drafts_marked_ready"], 2)
        self.assertEqual(report["review_rate"], 0.25)
        self.assertGreaterEqual(report["p95_latency_ms"], 0)
        self.assertEqual(report["model_calls"], 4)
        self.assertAlmostEqual(report["estimated_api_spend_usd"], 0.07)

import json
import math
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter_ns

from .drafts import DraftResult, MatchedLine, OrderItem


@dataclass(frozen=True)
class ReplayCase:
    email: str
    expected_order: tuple[OrderItem, ...] | None
    filename: str = ""


def load_cases(labels_path: Path) -> list[ReplayCase]:
    records = json.loads(labels_path.read_text(encoding="utf-8"))
    cases = []
    for record in records:
        email = record.get("body")
        if email is None:
            email = (labels_path.parent / record["email"]).read_text(encoding="utf-8")
        order = record["expected_order"]
        if order == []:
            raise ValueError(f"{record['email']}: use null when the order requires review")
        expected = None if order is None else tuple(OrderItem(**item) for item in order)
        cases.append(ReplayCase(email, expected, record["email"]))
    return cases


def replay(cases: Iterable[ReplayCase], draft_email: Callable[[str], DraftResult],
           *, details: bool = False) -> dict:
    rows = (score_case(case, draft_email) for case in cases)
    return summarize(rows, details=details)


def score_case(case: ReplayCase, draft_email: Callable[[str], DraftResult]) -> dict:
    start = perf_counter_ns()
    result = draft_email(case.email)
    latency = (perf_counter_ns() - start) / 1_000_000
    expected = case.expected_order
    if result.draft.status == "needs_review":
        outcome = "required_review" if expected is None else "missed_draft"
    else:
        actual = Counter(line.item for line in result.draft.lines if isinstance(line, MatchedLine))
        exact = expected is not None and actual == Counter(expected)
        outcome = "correct_draft" if exact else "incorrect_ready"
    return {
        "email": case.filename,
        "outcome": outcome,
        "expected_order": None if expected is None else [asdict(item) for item in expected],
        "draft": result.draft.as_json(),
        "latency_ms": latency,
        "model_calls": result.model_calls,
        "estimated_api_spend_usd": result.estimated_api_spend_usd,
    }


def summarize(scored: Iterable[dict], *, details: bool = False) -> dict:
    latencies_ms = []
    outcomes = Counter()
    rows = []
    draftable = model_calls = 0
    spend = []
    for row in scored:
        latencies_ms.append(row["latency_ms"])
        outcomes[row["outcome"]] += 1
        draftable += row["expected_order"] is not None
        model_calls += row["model_calls"]
        spend.append(row["estimated_api_spend_usd"])
        if details:
            rows.append(row)

    total = len(latencies_ms)
    if not total:
        raise ValueError("Replay requires at least one labeled email")
    latencies_ms.sort()
    total_spend = math.fsum(spend)
    correct = outcomes["correct_draft"]
    review = outcomes["required_review"] + outcomes["missed_draft"]
    report = {
        "emails": total,
        "draftable_emails": draftable,
        "correct_whole_drafts": correct,
        "whole_order_accuracy": correct / total,
        "incorrect_drafts_marked_ready": outcomes["incorrect_ready"],
        "required_reviews_routed_correctly": outcomes["required_review"],
        "draftable_emails_sent_to_review": outcomes["missed_draft"],
        "reviewed_emails": review,
        "review_rate": review / total,
        "p95_latency_ms": round(latencies_ms[math.ceil(0.95 * total) - 1], 3),
        "model_calls": model_calls,
        "estimated_api_spend_usd": total_spend,
        "estimated_api_cost_per_correct_draft_usd": total_spend / correct if correct else None,
    }
    if details:
        report["cases"] = rows
    return report

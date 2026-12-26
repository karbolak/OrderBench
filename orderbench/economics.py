"""Estimate handling costs from a completed replay without repeating model calls."""

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Assumptions:
    monthly_emails: int
    hourly_usd: float
    manual_minutes: float
    approval_minutes: float
    review_minutes: float
    correction_minutes: float

    def __post_init__(self):
        if self.monthly_emails <= 0:
            raise ValueError("Monthly email volume must be positive.")
        for name, value in asdict(self).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")


def estimate(report: dict, assumptions: Assumptions) -> dict:
    if not isinstance(report, dict) or "planned_model_calls" in report:
        raise ValueError("Use a completed replay or comparison report.")
    reports = report.get("results", {report.get("approach", "replay"): report})
    if not isinstance(reports, dict) or not reports:
        raise ValueError("Expected at least one completed replay.")
    volume = assumptions.monthly_emails
    per_minute = assumptions.hourly_usd / 60
    manual = volume * assumptions.manual_minutes * per_minute
    totals = {}
    costs = {}
    for name, metrics in reports.items():
        emails = metrics["emails"]
        correct = metrics["correct_whole_drafts"]
        reviewed = metrics["reviewed_emails"]
        wrong = metrics["incorrect_drafts_marked_ready"]
        spend = metrics["estimated_api_spend_usd"]
        if any(type(n) is not int or n < 0 for n in (emails, correct, reviewed, wrong)):
            raise ValueError(f"Invalid order counts for {name}.")
        if not emails or correct + reviewed + wrong != emails:
            raise ValueError(f"Outcome counts must sum to the email count for {name}.")
        if not math.isfinite(spend) or spend < 0:
            raise ValueError(f"Invalid API spend for {name}.")

        scale = volume / emails
        minutes = (correct * assumptions.approval_minutes
                   + reviewed * assumptions.review_minutes
                   + wrong * assumptions.correction_minutes)
        labor = minutes * scale * per_minute
        api = spend * scale
        totals[name] = labor + api
        costs[name] = {
            "labor": round(labor, 2),
            "api": round(api, 2),
            "total": round(totals[name], 2),
            "savings_vs_manual": round(manual - totals[name], 2),
        }
    if "baseline" in totals:
        for name, total in totals.items():
            costs[name]["savings_vs_baseline"] = round(totals["baseline"] - total, 2)
    return {
        "assumptions": asdict(assumptions),
        "estimated_monthly_usd": {"manual": round(manual, 2), **costs},
    }

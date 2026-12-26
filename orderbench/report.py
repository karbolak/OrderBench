"""Generate a human-readable comparison from saved results."""

import csv
from dataclasses import replace
from pathlib import Path
from statistics import mean

from .economics import Assumptions, estimate
from .gemini import DEFAULT_MODEL


def handling_times(path: Path, assumptions: Assumptions) -> Assumptions:
    samples = {task: [] for task in ("manual", "approval", "review", "correction")}
    with path.open(encoding="utf-8", newline="") as file:
        for record in csv.DictReader(file):
            seconds = float(record["seconds"])
            if seconds <= 0 or record["task"] not in samples:
                raise ValueError("Provide positive seconds and a known handling task.")
            samples[record["task"]].append(seconds / 60)
    if not all(samples.values()):
        raise ValueError("Provide manual, approval, review and correction timing samples.")
    minutes = {f"{task}_minutes": mean(values) for task, values in samples.items()}
    return replace(assumptions, **minutes)


def render(report: dict, assumptions: Assumptions, sampled: bool) -> str:
    results = report["results"]
    count = results["baseline"]["emails"]
    lines = [
        "# OrderBench comparison", "",
        f"Started {report['started_utc']} · {report['model']} · {count} emails per approach",
        f" · Parser {report.get('parser', 'original')}",
        "", "## Draft quality and usage", "",
        "| Approach | Correct | Accuracy | Incorrect ready | Reviews | Missed drafts | P95 ms | Calls | Input tokens | Output tokens | Estimated API USD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in results.items():
        lines.append(
            f"| {name} | {row['correct_whole_drafts']} | {row['whole_order_accuracy']:.1%} "
            f"| {row['incorrect_drafts_marked_ready']} | {row['review_rate']:.1%} "
            f"| {row['draftable_emails_sent_to_review']} | {row['p95_latency_ms']:.3f} "
            f"| {row['model_calls']} | {row['input_tokens']} | {row['output_tokens']} "
            f"| {row['estimated_api_spend_usd']:.6f} |"
        )
    lines.extend([
        "", "Accuracy uses all emails. Missed drafts are draftable orders sent to review. "
        "P95 excludes quota pacing. Calls count completed requests in the saved replay.",
        "", "## Cases to inspect", "",
    ])
    for name, row in results.items():
        for outcome, label in (("incorrect_ready", "incorrect ready"), ("missed_draft", "missed drafts")):
            files = [case["email"] for case in row["cases"] if case["outcome"] == outcome]
            lines.append(f"- {name} {label} — {', '.join(files) or 'none'}")
    a = assumptions
    source = "CSV sample means" if sampled else "illustrative assumptions"
    lines.extend([
        "", "See comparison.json for source lines, expected items, drafts and review reasons.",
        "", "## Estimated monthly costs and savings", "",
        f"Handling times ({source}) in minutes per email — manual {a.manual_minutes:.2f}, "
        f"approval {a.approval_minutes:.2f}, review {a.review_minutes:.2f}, "
        f"correction {a.correction_minutes:.2f}. Labor costs ${a.hourly_usd:.2f}/hour. "
        "The estimates assume reviewers catch every error and the replay mix repeats.",
        "", f"Configured rates per million tokens are ${report['input_rate']:g} input "
        f"and ${report['output_rate']:g} output. Zero rates assume free quota covers all usage.",
        "", "| Emails | Correction min | Approach | Labor USD | API USD | Total USD | Savings vs manual USD | Savings vs baseline USD |",
        "|---:|---:|---|---:|---:|---:|---:|---:|",
    ])
    scenarios = [a, replace(a, monthly_emails=a.monthly_emails * 2),
                 replace(a, correction_minutes=a.correction_minutes * 2)]
    for scenario in scenarios:
        costs = estimate(report, scenario)["estimated_monthly_usd"]
        for name in results:
            cost = costs[name]
            lines.append(
                f"| {scenario.monthly_emails} | {scenario.correction_minutes:.2f} | {name} "
                f"| {cost['labor']:.2f} | {cost['api']:.2f} | {cost['total']:.2f} "
                f"| {cost['savings_vs_manual']:.2f} | {cost['savings_vs_baseline']:.2f} |"
            )
    if report["model"] == DEFAULT_MODEL:
        lines.extend([
            "", "### Paid-tier sensitivity estimate", "",
            f"At {a.monthly_emails} emails/month, assuming the same token mix and "
            "[standard text prices](https://ai.google.dev/gemini-api/docs/pricing#gemini-3.1-flash-lite) "
            "of $0.25 input and $1.50 output per million tokens, estimated monthly API costs are", "",
        ])
        for name, row in results.items():
            spend = (row["input_tokens"] * 0.25 + row["output_tokens"] * 1.50) / 1e6
            lines.append(f"- {name} — ${spend * a.monthly_emails / count:.4f}")
    return "\n".join(lines) + "\n"

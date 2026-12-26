"""Resumable, paced comparison on a single labeled dataset."""

import hashlib
import json
import math
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

from .baseline import Baseline
from .evaluate import ReplayCase, score_case, summarize
from .enhanced import EnhancedBaseline
from .gemini import GeminiModel
from .models import ModelDrafter, prepare


def save(path: Path, text: str):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        file.write(text)
    Path(file.name).replace(path)


def experiment(directory: Path, cases: list[ReplayCase], baseline: Baseline,
               model: GeminiModel, interval: float) -> dict:
    if not cases or not math.isfinite(interval) or interval < 0:
        raise ValueError("Provide labeled emails and a finite nonnegative request interval.")
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "progress.json"
    inputs = json.dumps([asdict(case) for case in cases], sort_keys=True)
    config = {
        "provider": "gemini",
        "model": model.model,
        "input_rate": model.input_rate,
        "output_rate": model.output_rate,
        "dataset_sha256": hashlib.sha256(inputs.encode()).hexdigest(),
        "prompt_catalogue_sha256": hashlib.sha256(model.instructions.encode()).hexdigest(),
        "workflow_version": 2,
    }
    if isinstance(baseline, EnhancedBaseline):
        config["parser"] = "enhanced-v1"
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if state["config"] != config:
            raise ValueError("Experiment inputs changed. Select a fresh --run-dir.")
    else:
        state = {"config": config, "started_utc": datetime.now(timezone.utc).isoformat(),
                 "rows": {"baseline": [], "llm": [], "hybrid": []}}

    approaches = {
        "baseline": baseline,
        "llm": ModelDrafter(baseline, model, hybrid=False),
        "hybrid": ModelDrafter(baseline, model, hybrid=True),
    }
    model.interval = interval
    results = {}
    for name, drafter in approaches.items():
        rows = state["rows"][name]
        for case in cases[len(rows):]:
            print(f"{name} {len(rows) + 1}/{len(cases)}  {case.filename}", file=sys.stderr)
            # Keep quota pacing outside the drafting timer.
            if isinstance(drafter, ModelDrafter) and prepare(case.email, drafter.baseline)[1]:
                model.authenticate()
                if model.last_request is not None:
                    time.sleep(max(0, model.last_request + interval - time.monotonic()))
            row = score_case(case, drafter)
            row["input_tokens"] = model.input_tokens if row["model_calls"] else 0
            row["output_tokens"] = model.output_tokens if row["model_calls"] else 0
            rows.append(row)
            save(checkpoint, json.dumps(state, indent=2))
        summary = summarize(rows, details=True)
        for field in ("input_tokens", "output_tokens"):
            summary[field] = sum(row[field] for row in rows)
        results[name] = summary
    report = {**config, "started_utc": state["started_utc"], "results": results}
    save(directory / "comparison.json", json.dumps(report, indent=2))
    return report


def consistency(reports: list[dict]) -> dict:
    """Compare approval decisions and complete order contents across replays."""
    results = {}
    for name in reports[0]["results"]:
        runs = [report["results"][name] for report in reports]
        changed = []
        for rows in zip(*(run["cases"] for run in runs), strict=True):
            decisions = set()
            for row in rows:
                draft = row["draft"]
                if draft["status"] == "needs_review":
                    decisions.add(None)
                else:
                    decisions.add(tuple(sorted(
                        (line["sku"], line["quantity"], line["unit"]) for line in draft["lines"]
                    )))
            if len(decisions) > 1:
                changed.append(rows[0]["email"])
        results[name] = {
            "agreement_rate": 1 - len(changed) / runs[0]["emails"],
            "changed_emails": changed,
            "accuracy_by_run": [run["whole_order_accuracy"] for run in runs],
            "incorrect_ready_by_run": [run["incorrect_drafts_marked_ready"] for run in runs],
            "total_model_calls": sum(run["model_calls"] for run in runs),
            "total_estimated_api_spend_usd": sum(run["estimated_api_spend_usd"] for run in runs),
        }
    return {"runs": len(reports), "results": results}

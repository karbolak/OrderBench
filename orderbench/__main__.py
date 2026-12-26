import argparse
import json
from pathlib import Path

from .baseline import Baseline
from .economics import Assumptions, estimate
from .enhanced import EnhancedBaseline
from .evaluate import load_cases, replay
from .experiment import consistency, experiment, save
from .gemini import DEFAULT_MODEL, GeminiModel
from .models import ChatModel, ModelDrafter, prepare
from .report import handling_times, render


DATA = Path(__file__).resolve().parent.parent / "data"


def make_model(args: argparse.Namespace):
    if args.provider == "gemini":
        if (args.input_rate is None) != (args.output_rate is None):
            raise ValueError("Supply both input and output rates together.")
        return GeminiModel(args.catalogue, args.model or DEFAULT_MODEL,
                           args.input_rate or 0, args.output_rate or 0)
    return ChatModel(args.catalogue, args.model, args.input_rate, args.output_rate)


def run(args: argparse.Namespace) -> dict:
    if args.command == "estimate":
        report = json.loads(args.report.read_text(encoding="utf-8"))
        assumptions = Assumptions(args.monthly_emails, args.hourly_usd, args.manual_minutes,
                                  args.approval_minutes, args.review_minutes, args.correction_minutes)
        return estimate(report, assumptions)

    baseline = EnhancedBaseline(args.catalogue) if args.enhanced else Baseline(args.catalogue)
    if args.command == "experiment":
        assumptions = Assumptions(args.monthly_emails, args.hourly_usd, 5, 1, 5, 10)
        if args.timings:
            assumptions = handling_times(args.timings, assumptions)
        if args.repeat < 1:
            raise ValueError("Provide at least one repetition.")
        cases = load_cases(args.labels)
        model = make_model(args)
        reports = []
        for index in range(1, args.repeat + 1):
            folder = args.run_dir if args.repeat == 1 else args.run_dir / f"run-{index:02}"
            report = experiment(folder, cases, baseline, model, args.interval)
            save(folder / "report.md", render(report, assumptions, bool(args.timings)))
            reports.append(report)
        if args.repeat > 1:
            summary = consistency(reports)
            save(args.run_dir / "consistency.json", json.dumps(summary, indent=2))
            return summary
        return {"report": str(args.run_dir / "report.md"),
                "comparison": str(args.run_dir / "comparison.json")}

    if args.command == "compare":
        cases = load_cases(args.labels)
        if args.plan:
            counts = {"baseline": 0, "llm": 0, "hybrid": 0}
            for case in cases:
                for name, parser in (("llm", None), ("hybrid", baseline)):
                    _, pending = prepare(case.email, parser)
                    counts[name] += bool(pending)
            return {"emails": len(cases), "planned_model_calls": counts}

        model = make_model(args)
        if isinstance(model, GeminiModel):
            model.authenticate()
        return {
            "provider": args.provider,
            "model": model.model,
            "input_rate": model.input_rate,
            "output_rate": model.output_rate,
            "results": {
                "baseline": replay(cases, baseline, details=args.details),
                "llm": replay(cases, ModelDrafter(baseline, model, hybrid=False), details=args.details),
                "hybrid": replay(cases, ModelDrafter(baseline, model, hybrid=True), details=args.details),
            },
        }

    drafter = baseline
    if args.approach != "baseline":
        model = make_model(args)
        if isinstance(model, GeminiModel) and args.command == "replay":
            model.authenticate()
        drafter = ModelDrafter(baseline, model, hybrid=args.approach == "hybrid")
    if args.command == "replay":
        report = replay(load_cases(args.labels), drafter, details=args.details)
        return {"approach": args.approach, "parser": type(baseline).__name__, **report}

    result = drafter(args.email.read_text(encoding="utf-8"))
    output = result.draft.as_json()
    if args.approach != "baseline":
        output["model_calls"] = result.model_calls
        output["estimated_api_spend_usd"] = result.estimated_api_spend_usd
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Draft and evaluate distributor orders.")
    parser.add_argument("--catalogue", type=Path, default=DATA / "catalogue.csv")
    commands = parser.add_subparsers(dest="command", required=True)
    draft = commands.add_parser("draft", help="Draft an order from a plain-text email.")
    draft.add_argument("email", type=Path)
    benchmark = commands.add_parser("replay", help="Evaluate one approach on labeled emails.")
    compare = commands.add_parser("compare", help="Replay all approaches on the same emails.")
    trial = commands.add_parser("experiment", help="Run or resume a paced Gemini comparison.")
    trial.add_argument("--run-dir", type=Path, default=Path("runs/gemini"))
    trial.add_argument("--interval", type=float, default=15, help="Seconds between request starts.")
    trial.add_argument("--repeat", type=int, default=1, help="Number of independent comparison runs.")
    trial.add_argument("--monthly-emails", type=int, default=1000)
    trial.add_argument("--hourly-usd", type=float, default=30)
    trial.add_argument("--timings", type=Path, help="CSV with task and seconds columns.")
    trial.set_defaults(provider="gemini")
    preview = compare.add_mutually_exclusive_group()
    preview.add_argument("--plan", action="store_true", help="Count planned requests offline.")
    for options in (benchmark, preview):
        options.add_argument("--details", action="store_true", help="Include each draft and expected order.")
    costs = commands.add_parser("estimate", help="Estimate monthly costs from saved replay or compare JSON.")
    costs.add_argument("report", type=Path)
    costs.add_argument("--monthly-emails", type=int, required=True)
    costs.add_argument("--hourly-usd", type=float, required=True)
    for task in ("manual", "approval", "review", "correction"):
        costs.add_argument(f"--{task}-minutes", type=float, required=True,
                           help=f"Total minutes per email for {task}.")
    for command in (benchmark, compare, trial):
        command.add_argument("--labels", type=Path, default=DATA / "heldout" / "labels.json")
    for command in (draft, benchmark):
        command.add_argument("--approach", choices=["baseline", "llm", "hybrid"], default="baseline")
    for command in (draft, benchmark, compare):
        command.add_argument("--provider", choices=("openai", "gemini"), default="openai")
    for command in (draft, benchmark, compare, trial):
        command.add_argument("--enhanced", action="store_true", help="Enable extended quantity syntax.")
        command.add_argument("--model", help="Model ID supporting JSON mode")
        command.add_argument("--input-rate", type=float, help="USD per million input tokens")
        command.add_argument("--output-rate", type=float, help="USD per million output tokens")
    args = parser.parse_args()

    try:
        output = run(args)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

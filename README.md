# OrderBench

OrderBench benchmarks sales-order drafting from customer emails. It compares a catalogue parser, a language model, and a hybrid. All emails and catalogue entries are synthetic. Drafts require human approval.

Open [the dashboard](index.html) locally to view results, compare saved runs, or record handling times.

## Quick start

Requires Python 3.10 or later. No dependencies or credentials are needed for offline use.

```sh
python3 -m orderbench draft data/examples/mixed.txt
python3 -m orderbench replay
python3 -m orderbench compare --plan
python3 -m unittest discover -s tests -v
```

Use `--enhanced` to parse written numbers, trailing quantities, and common request phrases. Use `--labels data/challenge.json` for the 100-email challenge. Place `--catalogue PATH` before the subcommand to use another catalogue.

## Live runs

Set `GEMINI_API_KEY` in your environment or a local `.env` file. The environment takes precedence.

```sh
python3 -m orderbench experiment
python3 -m orderbench experiment --labels data/challenge.json --enhanced \
  --run-dir runs/challenge-enhanced --repeat 3
```

The experiment defaults to `gemini-3.1-flash-lite` and starts requests at least 15 seconds apart. Rerun the same command to resume. Use a new run directory for an independent run. Each run writes `comparison.json` and `report.md` under `runs/`. Repeated runs also write `consistency.json`.

For unpaced comparisons, run `python3 -m orderbench compare --provider gemini`. OpenAI runs use `OPENAI_API_KEY` and require `--model`, `--input-rate` and `--output-rate`. Rates are in USD per million tokens. See the relevant subcommand's `--help` for options.

## Results

| Approach | Correct drafts in 12-email pilot | Incorrect ready drafts | Model calls |
|---|---:|---:|---:|
| Original parser | 6 | 0 | 0 |
| Gemini | 8 | 0 | 12 |
| Original parser + Gemini | 8 | 0 | 4 |
| Enhanced parser, retrospective | 8 | 0 | 0 |

Eight pilot emails had enough information to draft. On the 100-email challenge, the original and enhanced parsers drafted 14 and 39 of 60 resolvable orders, respectively. Neither marked an incorrect draft ready.

A correct draft matches all expected SKUs, quantities and units, including repeated lines. Whole-order accuracy uses all emails as its denominator. The hybrid sends unresolved lines to the model and routes known conflicts to human review.

## Cost estimates

```sh
python3 -m orderbench replay --details > /tmp/orderbench-replay.json
python3 -m orderbench estimate /tmp/orderbench-replay.json \
  --monthly-emails 1000 --hourly-usd 30 --manual-minutes 5 \
  --approval-minutes 1 --review-minutes 5 --correction-minutes 10
```

Use `--timings PATH` with `experiment` to use measured times. The CSV needs `task,seconds` columns and samples for `manual`, `approval`, `review` and `correction`. Cost estimates assume reviewers catch every incorrect draft.

"""Run three strategies on the same small, public Qwen repair suite."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from cli import PROFILES, add_request_args, positive_int, resolve_api_key
from harness import STRATEGIES

ROOT = Path(__file__).resolve().parent
TASKS = ROOT / "fixtures" / "tasks.jsonl"
REPO = ROOT / "fixtures" / "repair"


def compare(out: Path, attempts: int) -> dict:
    task_ids = [json.loads(line)["id"] for line in TASKS.read_text().splitlines() if line.strip()]
    expected = {(task, n) for task in task_ids for n in range(1, attempts + 1)}
    baseline = None
    report = {}
    for strategy in STRATEGIES:
        folder = out / strategy
        rows = [json.loads(line) for line in (folder / "runs.jsonl").read_text().splitlines()]
        results = {(row["task_id"], row["attempt"]): row["passed"] for row in rows}
        if len(rows) != len(expected) or results.keys() != expected or any("error" in r for r in rows):
            raise ValueError(f"{strategy}: incomplete, duplicate or invalid trials")
        if baseline is None:
            baseline = results
        report[strategy] = {
            "attempts": len(rows),
            "passed": sum(results.values()),
            "solved_every_time": sum(
                all(results[task, n] for n in range(1, attempts + 1)) for task in task_ids
            ),
            "gains_vs_classic": sum(results[k] and not baseline[k] for k in expected),
            "losses_vs_classic": sum(baseline[k] and not results[k] for k in expected),
            **{f"mean_{key}": round(sum(r[key] for r in rows) / len(rows), 3)
               for key in ("model_calls", "tokens_in", "tokens_out", "latency_s")},
            "pre_stop_rejections": sum(r["pre_stop_rejections"] for r in rows),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    add_request_args(parser)
    parser.set_defaults(base_url=PROFILES["qwen-local"]["base_url"])
    parser.add_argument("--attempts", type=positive_int, default=3)
    args = parser.parse_args()
    env = {**os.environ, "HARN355_API_KEY": resolve_api_key(parser, args)}
    for strategy in STRATEGIES:
        command = [
            sys.executable, str(ROOT / "eval.py"), "--profile", "qwen-local",
            "--strategy", strategy, "--base-url", args.base_url,
            "--out", str(args.out / strategy), "--attempts", str(args.attempts),
            "--repo", str(REPO), "--tasks", str(TASKS),
        ]
        for name in ("context_window", "max_tokens", "time_budget", "max_turns"):
            value = getattr(args, name)
            if value is not None:
                command.extend(["--" + name.replace("_", "-"), str(value)])
        run = subprocess.run(command, stdout=sys.stderr, env=env)
        if run.returncode:
            parser.exit(1, f"Comparison paused at {strategy}. See evaluator output above.\n")
    report = compare(args.out, args.attempts)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

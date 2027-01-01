"""Time and turn budgets across the public entry points. No model needed."""

import argparse
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import cli
import compare_local
import eval as evaluator


class TimeBudgetTests(unittest.TestCase):
    def test_limits(self):
        parser = argparse.ArgumentParser()
        cli.add_agent_args(parser)

        def options(*args):
            return cli.agent_options(parser.parse_args(args))

        self.assertEqual(options()["max_turns"], 12)
        self.assertNotIn("time_budget", options())
        self.assertEqual(options("--time-budget", "300")["max_turns"], 48)
        for budget in ("0", "-1", "1.5"):
            with self.subTest(budget=budget), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options("--time-budget", budget)

    def test_cli_limit_exit_codes_and_explicit_turn_limit(self):
        argv = ["cli.py", "--workdir", ".", "--prompt", "inspect", "--time-budget", "300",
                "--max-turns", "12"]
        for limit, code in (("time", 124), ("output", 1)):
            err = io.StringIO()
            result = {f"hit_{limit}_limit": True}
            with self.subTest(limit=limit), patch.object(sys, "argv", argv), redirect_stderr(err), \
                    self.assertRaises(SystemExit) as exit_info, patch.object(cli, "run_agent", return_value=result) as run:
                cli.main()
            self.assertEqual(exit_info.exception.code, code)
            self.assertIn(limit, err.getvalue().lower())
            self.assertEqual(run.call_args.kwargs["max_turns"], 12)
            self.assertEqual(run.call_args.kwargs["time_budget"], 300)

    def test_eval_scores_the_work_and_pins_the_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo, tasks, out = root / "repo", root / "tasks", root / "out"
            repo.mkdir()
            tasks.write_text("".join(json.dumps({"id": str(i), "prompt": "task", "verify_cmd": cmd}) + "\n"
                                     for i, cmd in enumerate(("false", "true", "false"))))
            argv = ["eval.py", "--repo", str(repo), "--tasks", str(tasks), "--out", str(out),
                    "--attempts", "1", "--time-budget", "300"]
            result = dict.fromkeys(evaluator.RUN_COUNTERS, 0)
            result.update(turns=1, post_edit_shell="no_edit", hit_max_turns=False, hit_time_limit=True,
                          tokens_in=12, tokens_out=3, latency_s=300, anti_collapse_hits=0)
            truncated = dict(result, hit_time_limit=False, hit_output_limit=True, truncated_responses=2)
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()), \
                    patch.object(evaluator, "_host_state", return_value={}), \
                    patch.object(evaluator, "run_agent", side_effect=[result, result, truncated]) as run:
                evaluator.main()
                self.assertEqual(run.call_args.kwargs["time_budget"], 300)
                self.assertEqual(run.call_args.kwargs["max_turns"], 48)
                argv[-1] = "299"
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    evaluator.main()
                self.assertEqual(run.call_count, 3)
            rows = [json.loads(line) for line in (out / "runs.jsonl").read_text().splitlines()]
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual([r["passed"] for r in rows], [False, True, False])
            self.assertEqual([r["hit_time_limit"] for r in rows], [True, True, False])
            self.assertTrue(rows[-1]["hit_output_limit"])
            self.assertEqual([r["fail_reason"] for r in rows], ["timeout", None, "output_limit"])
            self.assertEqual(summary["time_budget"], 300)
            self.assertEqual(summary["truncated_responses"], 2)
            for key in ("fail_timeout", "fail_output_limit"):
                self.assertEqual((summary[key], summary[key + "_share"]), (1, 50.0))
            self.assertEqual(summary["fail_max_turns"], 0)

    def test_compare_forwards_both_limits(self):
        argv = ["compare_local.py", "--out", "out", "--time-budget", "300", "--max-turns", "16"]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()), \
                patch.object(compare_local, "compare", return_value={}), \
                patch("subprocess.run") as run:
            run.return_value.returncode = 0
            compare_local.main()
        self.assertEqual(run.call_count, len(compare_local.STRATEGIES))
        for call in run.call_args_list:
            cmd = call.args[0]
            self.assertEqual(cmd[cmd.index("--time-budget") + 1], "300")
            self.assertEqual(cmd[cmd.index("--max-turns") + 1], "16")


if __name__ == "__main__":
    unittest.main()

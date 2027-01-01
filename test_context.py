"""Model limits on the public headless entry point and the agent loop."""

import argparse
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import cli
import harness
from test_local_qwen import tool
from test_strategies import reply


class ContextTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_board_limits_and_cli_precedence(self):
        with patch.dict(os.environ, HLB_CONTEXT_WINDOW="262144", HLB_MAX_OUTPUT_TOKENS="262144"):
            parser = argparse.ArgumentParser()
            cli.add_agent_args(parser)
            options = cli.agent_options(parser.parse_args([]))
            self.assertEqual((options["context_window"], options["max_tokens"]), (262144, 262144))
            args = parser.parse_args(["--context-window", "32768", "--max-tokens", "4096"])
            options = cli.agent_options(args)
            self.assertEqual((options["context_window"], options["max_tokens"]), (32768, 4096))
            for flag in ("--context-window", "--max-tokens"):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    parser.parse_args([flag, "0"])

    def test_headless_equal_limits_for_every_strategy(self):
        for strategy in harness.STRATEGIES:
            with self.subTest(strategy=strategy):
                trace = self.root / strategy
                argv = ["cli.py", "--workdir", str(self.root), "--prompt", "Задача",
                        "--context-window", "8192", "--max-tokens", "8192",
                        "--strategy", strategy, "--trace", str(trace)]
                data = reply()
                with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()), \
                        patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(data).encode())) as send:
                    cli.main()
                payload = json.loads(send.call_args.args[0].data)
                event = json.loads(trace.read_text())
                self.assertNotIn("context_window", payload)
                self.assertEqual(payload["max_tokens"], event["request_max_tokens"])
                self.assertGreater(payload["max_tokens"], 0)
                self.assertGreater(event["estimated_prompt_tokens"], 0)
                self.assertEqual(event["estimated_prompt_tokens"] + payload["max_tokens"], 8192)

    def test_append_only_uses_reported_prefix_and_budgets_new_tool_output(self):
        (self.root / "sample").write_text("漢" * 300)
        first = reply(tool("r", "read", path="sample"))
        first["usage"]["prompt_tokens"] = 2600
        with patch("harness._post_chat", side_effect=[first, reply()]) as post:
            harness.run_agent(self.root, "inspect", max_tokens=1800, context_window=4096, compact=False)
        self.assertEqual(post.call_args_list[0].kwargs["max_tokens"], 1800)
        last = post.call_args.kwargs["max_tokens"]
        self.assertGreater(last, 0)
        self.assertLess(last, 4096 - 2600 - 900)

    def test_context_pressure_keeps_call_ids_and_latest_output(self):
        (self.root / "a").write_text("x" * 2200)
        (self.root / "b").write_text("y" * 1100)

        def sequence():
            reads = [reply(tool(name, "read", path=name)) for name in ("a", "b")]
            for item in reads:
                item.pop("usage")
            return reads + [reply()]

        with patch("harness._post_chat", side_effect=sequence()) as post:
            result = harness.run_agent(self.root, "inspect", context_window=4600)
        self.assertEqual(result["compacted_turns"], 1)
        messages = post.call_args.args[2]
        tools = [m for m in messages if m["role"] == "tool"]
        self.assertEqual([m["tool_call_id"] for m in tools], ["a", "b"])
        self.assertIn("[omitted", tools[0]["content"])
        self.assertIn("y" * 1100, tools[1]["content"])
        self.assertIn("x" * 2200, post.call_args_list[1].args[2][-1]["content"])

        with patch("harness._post_chat", side_effect=sequence()) as post:
            with self.assertRaisesRegex(harness.ModelError, "window exhausted"):
                harness.run_agent(self.root, "inspect", context_window=4600, compact=False)
        self.assertEqual(post.call_count, 2)

    def test_oversize_input_never_dispatched(self):
        with patch("harness._post_chat") as post:
            with self.assertRaisesRegex(harness.ModelError, "Context window exhausted"):
                harness.run_agent(self.root, "🔧" * 1000, context_window=4096)
            post.assert_not_called()

    def test_truncated_text_or_tool_call_is_never_accepted(self):
        for data in (reply(), reply(tool("a", "bash", command="echo partial"))):
            data["choices"][0]["finish_reason"] = "length"
            with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(data).encode())), \
                    patch("harness.dispatch_tool") as dispatch:
                with self.assertRaisesRegex(harness.ModelError, "truncated"):
                    harness.run_agent(self.root, "inspect", context_window=4096)
                dispatch.assert_not_called()


if __name__ == "__main__":
    unittest.main()

"""Regression tests for truncated completions, repeated actions, and time limits."""

import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

import harness
import tools
from test_local_qwen import tool
from test_strategies import change, reply, shell


def truncated(*actions):
    data = reply(*actions)
    data["choices"][0]["finish_reason"] = "length"
    data["choices"][0]["message"]["content"] = "PARTIAL_UNTRUSTED"
    return data


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.item = self.root / "item"
        self.item.write_text("one")
        self.trace = self.root / "trace.jsonl"

    def run_script(self, replies, **kwargs):
        requests = []

        def endpoint(req, **opts):
            requests.append(json.loads(req.data))
            return io.BytesIO(json.dumps(replies[len(requests) - 1]).encode())

        with patch("urllib.request.urlopen", side_effect=endpoint):
            result = harness.run_agent(self.root, "Inspect or fix item", strategy="efficient",
                                       trace_path=self.trace, context_window=32768, **kwargs)
        self.events = [json.loads(row) for row in self.trace.read_text().splitlines()]
        self.requests = requests
        self.assertEqual(result["model_calls"], len(requests))
        for key, count in (("prompt_tokens", 10), ("completion_tokens", 2), ("cached_tokens", 5)):
            self.assertEqual(sum(event[key] for event in self.events), count * len(requests))
        return result

    def test_length_discards_entire_batch_then_recovers(self):
        partial = tool("p", "bash", command="touch forbidden")
        partial["function"]["arguments"] = '{"command":"touch forbidden'
        result = self.run_script([truncated(shell("touch forbidden"), partial),
                                  reply(change(), shell("grep -qx two item")), reply()])
        self.assertFalse((self.root / "forbidden").exists())
        self.assertEqual(self.item.read_text(), "two")
        self.assertEqual(result["truncated_responses"], 1)
        self.assertEqual((result["tool_calls"], result["tokens_out"]), (2, 6))
        self.assertEqual(self.events[0]["finish"], "length")
        self.assertTrue(self.events[0]["retry"])
        self.assertIn("tool", self.requests[1]["messages"][-1]["content"])
        for text in (self.trace.read_text(), json.dumps(self.requests)):
            self.assertNotIn("forbidden", text)
            self.assertNotIn("PARTIAL_UNTRUSTED", text)

    def test_no_infinite_retry_or_extra_turn_at_limit(self):
        for limit, count in ((1, 1), (12, 2)):
            with self.subTest(limit=limit):
                result = self.run_script([truncated(), truncated(), reply()], max_turns=limit)
                self.assertEqual(result["model_calls"], count)
                self.assertTrue(result["hit_output_limit"])
                self.assertFalse(result["hit_max_turns"])
                self.assertFalse(self.events[-1]["retry"])
                self.assertFalse(result["final_text"])

    def test_classic_records_truncated_first_turn_and_still_fails_closed(self):
        with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(truncated()).encode())):
            with self.assertRaisesRegex(harness.ModelError, "truncated"):
                harness.run_agent(self.root, "inspect", trace_path=self.trace)
        self.assertEqual(json.loads(self.trace.read_text())["finish"], "length")

    def test_latest_failure_survives_compaction_and_successful_inspection(self):
        command = "test -e fixed || { echo 'missing dependency'; exit 139; }"
        reads = [reply(tool(str(i), "read", path="item")) for i in range(4)]
        result = self.run_script([reply(shell(command)), *reads, reply(shell("touch fixed")),
                                  reply(shell(command)), reply()])
        self.assertEqual(result["stalled_turns"], 3)
        self.assertTrue(any(e.get("stalled") for e in self.events))
        before = json.dumps(self.requests[-2]["messages"])
        self.assertIn("exit=139", before)
        self.assertIn("missing dependency", before)
        self.assertIn("[stalled]", before)
        self.assertNotIn("exit=139", json.dumps(self.requests[-1]["messages"]))
        self.assertEqual(self.item.read_text(), "one")

    def test_alternating_lookups_and_changed_results(self):
        def read():
            return reply(tool("r", "read", path="item"))

        def search():
            return reply(tool("g", "grep", path="item", pattern="one"))

        result = self.run_script([read(), search(), read(), search(),
                                  reply(shell("printf two > item")), read(), reply()])
        self.assertEqual(result["stalled_turns"], 2)
        self.assertIn("two", self.requests[-1]["messages"][-1]["content"])
        self.assertFalse(self.events[-2].get("stalled"))
        self.assertEqual(result["reused_reads"], 0)

    def test_different_log_names_do_not_hide_repeated_observation(self):
        logs = self.root / "harness_logs"
        logs.mkdir()
        with patch.object(tools, "LOG_DIR", logs):
            result = self.run_script([reply(shell("printf '%05000d' 1")) for _ in range(2)] + [reply()])
        self.assertEqual(result["stalled_turns"], 1)
        self.assertEqual(len(list(logs.iterdir())), 2)
        for log in logs.iterdir():
            self.assertIn(str(log), json.dumps(self.requests[-1]))

    def test_newer_pipe_failure_does_not_hide_the_build_failure(self):
        replies = [reply(shell("exit 139")), reply(shell("exit 141")),
                   reply(tool("r", "read", path="item")), reply(shell("pwd")), reply()]
        self.run_script(replies)
        context = json.dumps(self.requests[-1]["messages"])
        self.assertIn("exit=139", context)
        self.assertIn("exit=141", context)
        self.assertEqual(context.count("[earlier shell failure]"), 2)

    def test_timed_run_can_reach_a_fix_after_twelve_turns(self):
        steps = [reply(shell(f"echo {i}")) for i in range(12)]
        steps += [reply(change()), reply(shell("grep -qx two item")), reply()]
        limited = self.run_script(steps, time_budget=30, max_turns=12)
        self.assertTrue(limited["hit_max_turns"])
        self.assertEqual(self.item.read_text(), "one")
        result = self.run_script(steps, time_budget=30)
        self.assertEqual(self.item.read_text(), "two")
        self.assertEqual(result["model_calls"], 15)
        self.assertEqual(result["post_edit_shell"], "ok")

    def test_timed_out_endpoint_is_counted_separately_from_an_answer(self):
        clock = [0.]

        def endpoint(req, timeout):
            clock[0] += timeout
            raise TimeoutError()

        with patch("harness.time.monotonic", side_effect=lambda: clock[0]), \
                patch("urllib.request.urlopen", side_effect=endpoint) as send:
            result = harness.run_agent(self.root, "fix", time_budget=2, trace_path=self.trace)
        self.assertEqual(send.call_count, 1)
        self.assertEqual((result["model_calls"], result["tokens_out"]), (0, 0))
        self.assertTrue(result["hit_time_limit"])
        self.assertEqual(json.loads(self.trace.read_text())["finish"], "timeout")

    def test_low_time_gives_one_reminder_without_extra_calls(self):
        clock = [0.]
        original = harness.dispatch_tool

        def advance(*args, **kwargs):
            clock[0] = 9
            return original(*args, **kwargs)

        with patch("harness.time.monotonic", side_effect=lambda: clock[0]), \
                patch("harness.dispatch_tool", side_effect=advance):
            result = self.run_script([reply(shell("pwd")), reply(shell("ls")), reply()], time_budget=10)
        self.assertEqual(result["model_calls"], 3)
        self.assertEqual(result["stalled_turns"], 0)
        self.assertEqual(json.dumps(self.requests[-1]["messages"]).count("[budget]"), 1)

    def test_quota_on_recovery_is_still_unscored(self):
        replies = [io.BytesIO(json.dumps(truncated()).encode()),
                   urllib.error.HTTPError("http://localhost", 429, "quota", {}, None)]
        with patch("urllib.request.urlopen", side_effect=replies) as send:
            with self.assertRaisesRegex(harness.ModelError, "HTTP 429"):
                harness.run_agent(self.root, "fix", strategy="efficient", time_budget=10,
                                  trace_path=self.trace)
        self.assertEqual(send.call_count, 2)
        self.assertEqual(json.loads(self.trace.read_text())["finish"], "length")

    def test_batch_with_new_information_is_not_stalled(self):
        result = self.run_script([reply(tool("r", "read", path="item")),
                                  reply(tool("r", "read", path="item"), shell("pwd")), reply()])
        self.assertEqual(result["stalled_turns"], 0)

    def test_repeated_shell_still_executes_and_new_edit_resets_history(self):
        command = "echo a >> count"
        result = self.run_script([reply(shell(command)), reply(shell(command)),
                                  reply(change()), reply(shell(command)), reply()])
        self.assertEqual(result["stalled_turns"], 1)
        self.assertEqual((self.root / "count").read_text().splitlines(), ["a"] * 3)

    def test_deadline_prevents_late_edit_and_accounts_for_usage(self):
        clock = [0.]
        def endpoint(req, timeout):
            self.assertGreater(timeout, 0)
            self.assertLessEqual(timeout, 3)
            clock[0] = 4
            return io.BytesIO(json.dumps(reply(change())).encode())

        with patch("harness.time.monotonic", side_effect=lambda: clock[0]), \
                patch("urllib.request.urlopen", side_effect=endpoint):
            result = harness.run_agent(self.root, "fix", time_budget=3, trace_path=self.trace)
        self.assertEqual(self.item.read_text(), "one")
        self.assertTrue(result["hit_time_limit"])
        self.assertFalse(result["hit_max_turns"])
        self.assertEqual((result["model_calls"], result["tokens_out"]), (1, 2))
        self.assertEqual(json.loads(self.trace.read_text())["finish"], "timeout")

    def test_shell_receives_remaining_budget_and_skips_late_batch_writes(self):
        result = self.run_script([reply(shell("sleep 5"), change())], time_budget=0.2)
        self.assertTrue(result["hit_time_limit"])
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(self.item.read_text(), "one")
        self.assertLess(result["latency_s"], 3)
        self.assertIn("[timeout", self.events[0]["response_preview"])
        self.assertEqual(self.events[-1]["finish"], "timeout")

    def test_time_budget_rejects_invalid_values(self):
        for value in [0, -1, float("inf"), float("nan")]:
            with self.subTest(value=value), patch("harness._post_chat") as post:
                with self.assertRaises(ValueError):
                    harness.run_agent(self.root, "check", time_budget=value)
                post.assert_not_called()


if __name__ == "__main__":
    unittest.main()

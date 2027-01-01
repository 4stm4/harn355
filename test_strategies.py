"""Regression tests for the stop policy and ordered tool batches."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness import ModelError, SYSTEM_PROMPT, run_agent
from test_local_qwen import tool
from tools import dispatch_tool


def change(old="one", new="two"):
    return tool("e", "edit", path="item", old_string=old, new_string=new)


def shell(command):
    return tool("b", "bash", command=command)


def reply(*actions):
    msg = {"role": "assistant", "content": None if actions else "Done"}
    if actions:
        msg["tool_calls"] = list(actions)
    return {"choices": [{"message": msg}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2,
                      "prompt_tokens_details": {"cached_tokens": 5}}}


class StrategyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.item = self.root / "item"
        self.item.write_text("one")
        self.trace = self.root / "trace"

    def simulate(self, *replies, strategy="efficient"):
        with patch("harness._post_chat", side_effect=replies) as post:
            result = run_agent(self.root, "Fix the issue", strategy=strategy,
                               trace_path=self.trace, max_turns=len(replies))
        self.messages = post.call_args.args[2]
        self.events = [json.loads(line) for line in self.trace.read_text().splitlines()]
        self.assertEqual(post.call_count, result["model_calls"])
        self.assertEqual(sum(r["finish"] == "gate" for r in self.events), result["pre_stop_rejections"])
        for name, value in (("prompt_tokens", 10), ("completion_tokens", 2), ("cached_tokens", 5)):
            self.assertEqual(sum(r[name] for r in self.events), value * post.call_count)
        return result

    def test_classic_prompt_and_stop_are_preserved(self):
        result = self.simulate(reply(change()), reply(), strategy="classic")
        self.assertEqual(self.messages[0]["content"], SYSTEM_PROMPT)
        self.assertEqual((result["final_text"], result["pre_stop_rejections"]), ("Done", 0))

    def test_read_only_request_needs_no_change_or_shell(self):
        result = self.simulate(reply(tool("r", "read", path="item")), reply())
        self.assertEqual(result["post_edit_shell"], "no_edit")
        self.assertEqual(result["pre_stop_rejections"], 0)

    def test_rejected_stop_does_not_consume_unbounded_turns(self):
        result = self.simulate(reply(change()), reply(), reply(), strategy="checked")
        self.assertEqual((result["post_edit_shell"], result["pre_stop_rejections"]), ("missing", 1))
        self.assertEqual([e["finish"] for e in self.events], ["tool_calls", "gate", "stop"])
        self.assertIn("focused check", self.messages[-1]["content"])
        self.assertFalse(result["hit_max_turns"])

    def test_rejected_last_turn_cannot_report_success(self):
        result = self.simulate(reply(change()), reply())
        self.assertTrue(result["hit_max_turns"])
        self.assertEqual(result["final_text"], "")
        self.assertEqual(self.events[-1]["finish"], "gate")

    def test_check_must_follow_latest_edit(self):
        result = self.simulate(reply(change(), shell("true")), reply(change("two", "three")),
                               reply(), reply(shell("grep -qx three item")), reply())
        self.assertEqual(self.item.read_text(), "three")
        self.assertEqual((result["post_edit_shell"], result["pre_stop_rejections"]), ("ok", 1))
        self.assertEqual(self.events[3]["post_edit_shell"], "missing")

    def test_successful_non_test_command_is_only_shell_evidence(self):
        result = self.simulate(reply(change(), shell("cat item")), reply())
        self.assertEqual((result["post_edit_shell"], result["pre_stop_rejections"]), ("ok", 0))
        self.assertNotIn("passed", result)

    def test_failed_or_empty_command_overrides_earlier_success(self):
        for command in ("false | tail -1", "  ", "exit 17"):
            with self.subTest(command=command):
                self.item.write_text("one")
                result = self.simulate(reply(change(), shell("true")), reply(shell(command)),
                                       reply(), reply(shell("test -s item")), reply())
                self.assertEqual(self.events[3]["post_edit_shell"], "failed")
                self.assertEqual((result["post_edit_shell"], result["pre_stop_rejections"]), ("ok", 1))

    def test_noop_does_not_arm_reminder(self):
        result = self.simulate(reply(change("one", "one")), reply())
        self.assertEqual(result["post_edit_shell"], "no_edit")
        self.assertEqual(result["pre_stop_rejections"], 0)

    def test_ordered_batch_reuses_only_identical_reads_between_writes(self):
        def read(id_):
            return tool(id_, "read", path="item")
        batch = reply(read("r1"), read("r2"), change(), read("r3"),
                      shell("printf three >item"), read("r4"))
        with patch("harness.dispatch_tool", wraps=dispatch_tool) as dispatch:
            result = self.simulate(batch, reply(read("r1")), reply())
        self.assertEqual((result["tool_calls"], result["batch_turns"], result["reused_reads"]), (7, 1, 1))
        self.assertEqual(dispatch.call_count, 6)
        outputs = [m for m in self.messages if m["role"] == "tool"]
        self.assertEqual(len({m["tool_call_id"] for m in outputs}), 7)
        self.assertEqual(self.events[1]["reused_from"], "r1")
        self.assertIn("one", outputs[0]["content"])
        self.assertIn("two", outputs[3]["content"])
        self.assertIn("three", outputs[5]["content"])
        self.assertIn("three", outputs[6]["content"])

    def test_dedup_skips_failures_and_does_not_run_in_checked(self):
        for strategy, path in (("efficient", "missing"), ("checked", "item")):
            calls = [tool(i, "read", path=path) for i in ("1", "2")]
            with self.subTest(strategy=strategy):
                result = self.simulate(reply(*calls), reply(), strategy=strategy)
                self.assertEqual(result["reused_reads"], 0)

    def test_ambiguous_batch_aborts_before_first_write(self):
        with self.assertRaises(ModelError):
            self.simulate(reply(change(), change("two", "three")))
        self.assertEqual(self.item.read_text(), "one")

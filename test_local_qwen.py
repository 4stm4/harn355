"""Exercise the real eval CLI against a scripted, loopback-only chat server."""

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


MODEL = "qwen3.5:9b-q4_K_M"


def tool(call_id, name, **args):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


class ChatHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, data):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/v1/models":
            return self.send_error(404)
        self.reply(200, {"data": [{"id": "other-model"}, {"id": MODEL}]})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        self.server.posts.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        if not self.server.replies:
            return self.reply(429, {"error": "bonus limit", "limit": 50})
        message = {"role": "assistant", **self.server.replies.pop(0)}
        finish = "tool_calls" if message.get("tool_calls") else "stop"
        self.reply(200, {
            "model": MODEL,
            "choices": [{"message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10,
                      "prompt_tokens_details": {"cached_tokens": 20}},
        })


class LocalQwenTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "repo").mkdir()
        self.source = self.root / "repo" / "answer.py"
        self.source.write_text("answer = 0\n", encoding="utf-8")
        task = {"id": "answer", "prompt": "Set answer to 42.",
                "verify_cmd": "grep -qx 'answer = 42' answer.py"}
        (self.root / "tasks.jsonl").write_text(json.dumps(task) + "\n", encoding="utf-8")
        self.runs = self.root / "out" / "runs.jsonl"

        self.server = HTTPServer(("127.0.0.1", 0), ChatHandler)
        self.addCleanup(self.server.server_close)
        self.server.posts = []
        self.server.replies = []
        thread = threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def evaluate(self, *extra_args, attempts=1):
        return subprocess.run(
            [sys.executable, str(Path(__file__).resolve().with_name("eval.py")),
             "--profile", "qwen-local", "--base-url", f"http://127.0.0.1:{self.server.server_port}/v1",
             "--repo", "repo", "--tasks", "tasks.jsonl", "--out", "out", "--attempts", str(attempts),
             *extra_args],
            cwd=self.root, text=True, capture_output=True, timeout=15,
            env={**os.environ, "no_proxy": "127.0.0.1"},
        )

    def test_multi_tool_edit_verify_and_resume(self):
        read = tool("a", "read")
        # Some local endpoints return the arguments object directly.
        read["function"]["arguments"] = {"path": "answer.py"}
        self.server.replies = [
            {"tool_calls": [read, tool("b", "grep", pattern="answer")]},
            {"tool_calls": [tool("c", "edit", path="answer.py", old_string="= 0", new_string="= 42")]},
            {"tool_calls": [tool("d", "bash", command="grep -qx 'answer = 42' answer.py")]},
            {"content": "Verified."},
        ]
        result = self.evaluate()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.server.posts), 4)
        for payload in self.server.posts:
            self.assertEqual(payload["model"], MODEL)
            self.assertEqual(payload["max_tokens"], 4096)
            self.assertEqual(payload["reasoning_effort"], "none")
            self.assertTrue(payload["tools"])
        replies = [m for m in self.server.posts[-1]["messages"] if m["role"] == "tool"]
        self.assertEqual([m["tool_call_id"] for m in replies], ["a", "b", "c", "d"])
        self.assertIn("answer = 0", replies[0]["content"])
        self.assertIn("[exit=0]", replies[-1]["content"])
        row = json.loads(self.runs.read_text(encoding="utf-8"))
        self.assertTrue(row["passed"])
        summary = json.loads(self.runs.with_name("summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["host_state_start"]["model"], MODEL)
        self.assertEqual(summary["profile"], "qwen-local")
        self.assertEqual((row["turns"], row["tokens_in"], row["tokens_out"], row["cached_tokens"]),
                         (4, 400, 40, 80))
        trace = self.root / "out" / "traces" / "answer_att1.jsonl"
        events = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
        for field, expected in (("prompt_tokens", 400), ("completion_tokens", 40), ("cached_tokens", 80)):
            self.assertEqual(sum(event[field] for event in events), expected)
        self.assertEqual(self.source.read_text(encoding="utf-8"), "answer = 0\n")

        resumed = self.evaluate()
        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        self.assertEqual(len(self.server.posts), 4)
        self.assertEqual(json.loads(self.runs.read_text(encoding="utf-8")), row)

    def test_resume_rejects_changed_model_or_tasks(self):
        self.server.replies = [{"content": "Finished."}]
        result = self.evaluate()
        self.assertEqual(result.returncode, 0, result.stderr)
        original = self.runs.read_bytes()
        self.assertNotEqual(self.evaluate("--model", "qwen3.5:4b-q4_K_M").returncode, 0)

        # Keep the same task ID, change only the task bytes.
        tasks = self.root / "tasks.jsonl"
        tasks.write_bytes(tasks.read_bytes().replace(b"42", b"43"))
        self.assertNotEqual(self.evaluate().returncode, 0)
        self.assertEqual(len(self.server.posts), 1)
        self.assertEqual(self.runs.read_bytes(), original)

    def test_context_limit_is_pinned_on_resume_and_overflow_is_unscored(self):
        self.server.replies = [{"content": "Done"}]
        paused = self.evaluate("--context-window", "64", "--out", "small")
        self.assertNotEqual(paused.returncode, 0)
        self.assertIn("Context window exhausted", paused.stderr)
        self.assertFalse(self.server.posts)
        self.assertEqual((self.root / "small" / "runs.jsonl").read_bytes(), b"")
        self.assertEqual(self.evaluate("--context-window", "8192").returncode, 0)
        summary = json.loads(self.runs.with_name("summary.json").read_text())
        self.assertEqual(summary["context_window"], 8192)
        changed = self.evaluate("--context-window", "16384")
        self.assertIn("configuration changed", changed.stderr)
        self.assertEqual(len(self.server.posts), 1)

    def test_strategy_accounting_and_resume(self):
        fix = tool("fix", "edit", path="answer.py", old_string="= 0", new_string="= 42")
        self.server.replies = [
            {"tool_calls": [fix]}, {"content": "Done."},
            {"tool_calls": [tool("shell", "bash", command="cat answer.py")]},
            {"content": "Read the result."},
        ]
        result = self.evaluate("--strategy", "efficient")
        self.assertEqual(result.returncode, 0, result.stderr)
        row = json.loads(self.runs.read_text())
        summary = json.loads(self.runs.with_name("summary.json").read_text())
        config = json.loads(self.runs.with_name("run_config.json").read_text())
        self.assertEqual(config["strategy"], "efficient")
        self.assertEqual(summary["pre_stop_rejections"], 1)
        self.assertEqual(row["model_calls"], 4)
        self.assertEqual(row["post_edit_shell"], "ok")
        self.assertEqual((row["tool_calls"], summary["avg_model_calls"]), (2, 4))
        self.assertTrue(row["passed"])
        self.assertNotEqual(self.evaluate("--strategy", "classic").returncode, 0)
        self.assertEqual(len(self.server.posts), 4)

    def test_failed_pipeline_and_gate_at_budget(self):
        tasks = self.root / "tasks.jsonl"
        task = json.loads(tasks.read_text())
        task["verify_cmd"] = "false | tail -1"
        tasks.write_text(json.dumps(task))
        self.server.replies = [
            {"tool_calls": [tool("a", "edit", path="answer.py", old_string="0", new_string="42")]},
            {"content": "Done."},
        ]
        result = self.evaluate("--strategy", "efficient", "--max-turns", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        row = json.loads(self.runs.read_text())
        self.assertFalse(row["passed"])
        self.assertTrue(row["hit_max_turns"])
        self.assertEqual(row["fail_reason"], "max_turns")

    def test_reject_unsafe_trace_name_before_any_call(self):
        tasks = self.root / "tasks.jsonl"
        task = json.loads(tasks.read_text())
        task["id"] = "../outside"
        tasks.write_text(json.dumps(task))
        result = self.evaluate()
        self.assertIn("task IDs", result.stderr)
        self.assertFalse(self.server.posts)

    def test_paired_suite_resume_and_negative_control(self):
        from compare_local import REPO, TASKS
        from test_fixtures import CONTROLS

        command = [
            sys.executable, str(Path(__file__).with_name("compare_local.py").resolve()),
            "--out", str(self.root / "matrix"), "--attempts", "1",
            "--base-url", f"http://127.0.0.1:{self.server.server_port}/v1",
        ]

        def compare():
            return subprocess.run(command, cwd=self.root, text=True, capture_output=True,
                                  timeout=30, env={**os.environ, "no_proxy": "127.0.0.1"})

        # A quota response at the first trial must halt the whole comparison.
        self.assertNotEqual(compare().returncode, 0)
        self.assertEqual(len(self.server.posts), 1)
        for strategy in ("classic", "checked", "efficient"):
            for line in TASKS.read_text().splitlines():
                name = json.loads(line)["id"]
                if strategy == "classic" and name == "schedule":
                    self.server.replies.append({"content": "Skipped."})
                    continue
                path = f"{name}.py"
                fix = tool("edit", "edit", path=path, old_string=(REPO / path).read_text(),
                           new_string=CONTROLS[name])
                self.server.replies.extend([
                    {"tool_calls": [fix, tool("check", "bash", command=f"test -s {path}")]},
                    {"content": "Done."},
                ])
        result = compare()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["classic"]["passed"], 2)
        self.assertEqual(report["checked"]["solved_every_time"], 3)
        self.assertEqual(report["efficient"]["gains_vs_classic"], 1)
        self.assertEqual(report["efficient"]["mean_model_calls"], 2)
        self.assertEqual(len(self.server.posts), 18)
        self.assertEqual(compare().stdout, result.stdout)
        self.assertEqual(len(self.server.posts), 18)

    def test_quota_stops_before_retry_or_next_attempt(self):
        result = self.evaluate(attempts=2)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(self.server.posts), 1)
        if self.runs.exists():
            self.assertEqual(self.runs.read_text(encoding="utf-8").strip(), "")

    def test_quota_mid_run_preserves_completed_attempt(self):
        self.server.replies = [{"content": "Finished."}]
        first = self.evaluate(attempts=2)
        self.assertNotEqual(first.returncode, 0)
        self.assertIn("HTTP 429", first.stderr)
        self.assertEqual(len(self.server.posts), 2)
        original = json.loads(self.runs.read_text(encoding="utf-8"))
        self.assertEqual(original["attempt"], 1)

        self.server.replies = [{"content": "Finished."}]
        retry = self.evaluate(attempts=2)
        self.assertEqual(retry.returncode, 0, retry.stderr)
        self.assertEqual(len(self.server.posts), 3)
        rows = [json.loads(line) for line in self.runs.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rows[0], original)
        self.assertEqual([row["attempt"] for row in rows], [1, 2])

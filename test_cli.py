import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import cli
import harness


def completion(**message):
    data = {"choices": [{"message": {"role": "assistant", **message}}]}
    return io.BytesIO(json.dumps(data).encode())


class ProfileTests(unittest.TestCase):
    def test_version_needs_no_task(self):
        output = io.StringIO()
        with patch.object(sys, "argv", ["cli.py", "--version"]), redirect_stdout(output):
            with self.assertRaises(SystemExit) as exit_info:
                cli.main()
        self.assertEqual(exit_info.exception.code, 0)
        self.assertEqual(output.getvalue().strip(), f"harn355 {harness.__version__}")

    def test_v2_omits_reasoning_effort(self):
        with patch("urllib.request.urlopen", return_value=completion(content="OK")) as send:
            harness.run_agent(Path.cwd(), "Hello")
        payload = json.loads(send.call_args.args[0].data)
        self.assertEqual(payload["max_tokens"], 1024)
        self.assertNotIn("reasoning_effort", payload)

    def test_qwen_in_place_with_overrides(self):
        edit = {"id": "edit1", "type": "function", "function": {
            "name": "edit", "arguments": {"path": "x", "old_string": "one", "new_string": "two"},
        }}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x"
            path.write_text("one", encoding="utf-8")
            argv = ["cli.py", "--profile", "qwen-local", "--workdir", tmp, "--prompt", "Edit x",
                    "--max-tokens", "256", "--reasoning-effort", "high", "--model", "test-model"]
            replies = [completion(tool_calls=[edit]), completion(content="Done")]
            output = io.StringIO()
            with patch("urllib.request.urlopen", side_effect=replies) as send, \
                    patch.object(sys, "argv", argv), redirect_stdout(output):
                cli.main()
            self.assertEqual(output.getvalue().strip(), "Done")
            self.assertEqual(path.read_text(encoding="utf-8"), "two")
            self.assertEqual(send.call_count, 2)
            request = send.call_args.args[0]
            self.assertEqual(request.full_url, "http://127.0.0.1:11435/v1/chat/completions")
            payload = json.loads(request.data)
            self.assertEqual(payload["max_tokens"], 256)
            self.assertEqual(payload["reasoning_effort"], "high")
            self.assertEqual(payload["model"], "test-model")
            self.assertEqual(payload["messages"][-1]["tool_call_id"], "edit1")
            args = payload["messages"][-2]["tool_calls"][0]["function"]["arguments"]
            self.assertEqual(json.loads(args), edit["function"]["arguments"])

    def test_invalid_tool_arguments_do_not_run(self):
        for invalid in ("{", "[]", "null"):
            call = {"id": "a", "type": "function", "function": {"name": "bash", "arguments": invalid}}
            replies = [completion(tool_calls=[call]), completion(content="Done")]
            with self.subTest(invalid=invalid), patch("harness.dispatch_tool") as dispatch, \
                    patch("urllib.request.urlopen", side_effect=replies) as send:
                harness.run_agent(Path.cwd(), "Hello")
                dispatch.assert_not_called()
                self.assertIn("[error]", json.loads(send.call_args.args[0].data)["messages"][-1]["content"])

    def test_empty_completion_is_an_endpoint_error(self):
        with patch("urllib.request.urlopen", return_value=completion(content=None)):
            with self.assertRaises(harness.ModelError):
                harness.run_agent(Path.cwd(), "Hello")


if __name__ == "__main__":
    unittest.main()

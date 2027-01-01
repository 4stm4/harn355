"""Loopback checks for authenticated model calls and credential isolation."""

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import HTTPServer
from pathlib import Path

from test_local_qwen import ChatHandler, tool

CHECK_ENV = 'test -z "${HARN355_API_KEY+x}${H355_TEST_AUTH+x}"'


class AuthHandler(ChatHandler):
    def do_GET(self):
        if self.path == "/v1/models" and getattr(self.server, "redirect", False):
            self.send_response(302)
            self.send_header("Location", "/redirected")
            self.end_headers()
            return
        if self.path == "/redirected":
            return self.reply(200, {"data": []})
        return super().do_GET()

    def parse_request(self):
        if not super().parse_request():
            return False
        self.server.auth.append((self.path, self.headers.get("Authorization")))
        return True


class CredentialTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "repo").mkdir()
        self.env = {**os.environ, "no_proxy": "127.0.0.1"}
        for name in ("HARN355_API_KEY", "H355_TEST_AUTH", "OPENAI_API_KEY"):
            self.env.pop(name, None)
        self.server = HTTPServer(("127.0.0.1", 0), AuthHandler)
        self.addCleanup(self.server.server_close)
        self.server.auth, self.server.posts, self.server.replies = [], [], []
        thread = threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def invoke(self, script, *args):
        return subprocess.run(
            [sys.executable, str(Path(__file__).resolve().with_name(script)),
             "--base-url", f"http://127.0.0.1:{self.server.server_port}/v1", *args],
            cwd=self.root, text=True, capture_output=True, timeout=15, env=self.env,
        )

    def assert_private(self, result, *keys):
        artifacts = [path.read_text() for path in self.root.rglob("*") if path.is_file()]
        for key in keys:
            for text in (result.stdout, result.stderr, json.dumps(self.server.posts), *artifacts):
                self.assertNotIn(key, text)

    def test_cli_local_default_environment_and_override(self):
        cases = [
            ([], "local"),
            ([], "dummy-default"),
            (["--api-key", "dummy-override"], "dummy-override"),
            (["--api-key-env", "H355_TEST_AUTH"], "dummy-named"),
        ]
        for args, expected in cases:
            with self.subTest(expected=expected):
                if expected != "local":
                    self.env["HARN355_API_KEY"] = "dummy-default"
                if expected == "dummy-named":
                    self.env["H355_TEST_AUTH"] = "dummy-named"
                self.server.replies = [
                    {"tool_calls": [tool("a", "bash", command=CHECK_ENV)]},
                    {"content": "OK"},
                ]
                result = self.invoke("cli.py", "--workdir", "repo", "--prompt", "Check.", *args)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(self.server.auth[-2:], [("/v1/chat/completions", f"Bearer {expected}")] * 2)
                self.assertIn("[exit=0]", self.server.posts[-1]["messages"][-1]["content"])
                self.assert_private(result, "dummy-default", "dummy-override", "dummy-named")

    def test_missing_or_empty_named_variable_fails_before_network(self):
        self.env["HARN355_API_KEY"] = "dummy-default"
        for value in (None, ""):
            with self.subTest(value=value):
                if value is not None:
                    self.env["H355_TEST_AUTH"] = value
                result = self.invoke("cli.py", "--workdir", "repo", "--prompt", "Check.",
                                     "--api-key-env", "H355_TEST_AUTH")
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(self.server.auth)
                self.assert_private(result, "dummy-default")

    def test_bad_key_or_credential_in_url_is_rejected_without_echo(self):
        for options in (["--api-key", "dummy-test\r\nInjected: text"],
                        ["--base-url", "https://name:dummy-test@localhost/v1"],
                        ["--base-url", "https://localhost/v1?key=dummy-test"],
                        ["--base-url", "https://localhost:99999/v1"]):
            with self.subTest(options=options):
                result = self.invoke("cli.py", "--workdir", "repo", "--prompt", "Check.", *options)
                self.assertEqual(result.returncode, 2)
                self.assertFalse(self.server.auth)
                self.assert_private(result, "dummy-test")

    def test_models_redirect_does_not_receive_authorization(self):
        self.server.redirect = True
        self.env["OPENAI_API_KEY"] = "dummy-redirect"
        task = {"id": "auth", "prompt": "Check.", "verify_cmd": "true"}
        (self.root / "tasks.jsonl").write_text(json.dumps(task))
        self.server.replies = [{"content": "Done."}]
        result = self.invoke("eval.py", "--repo", "repo", "--tasks", "tasks.jsonl", "--out", "out",
                             "--attempts", "1", "--api-key-env", "OPENAI_API_KEY")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.server.auth[:2], [("/v1/models", "Bearer dummy-redirect"),
                                                ("/redirected", None)])
        self.assert_private(result, "dummy-redirect")

    def test_eval_rotates_key_on_resume_without_exposing_it_to_tools_or_verifier(self):
        task = {"id": "env", "prompt": "Check.", "verify_cmd": CHECK_ENV}
        (self.root / "tasks.jsonl").write_text(json.dumps(task))
        args = ("eval.py", "--repo", "repo", "--tasks", "tasks.jsonl", "--out", "out",
                "--attempts", "1", "--api-key-env", "H355_TEST_AUTH")
        self.env.update(HARN355_API_KEY="dummy-default", H355_TEST_AUTH="dummy-first")
        paused = self.invoke(*args)
        self.assertIn("HTTP 429", paused.stderr)
        self.assertEqual(self.server.auth, [("/v1/models", "Bearer dummy-first"),
                                            ("/v1/chat/completions", "Bearer dummy-first")])
        self.assert_private(paused, "dummy-default", "dummy-first")

        self.server.auth.clear()
        self.env["H355_TEST_AUTH"] = "dummy-next"
        self.server.replies = [{"tool_calls": [tool("a", "bash", command=CHECK_ENV)]}, {"content": "OK"}]
        resumed = self.invoke(*args)
        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        paths = ["/v1/models", "/v1/chat/completions", "/v1/chat/completions", "/v1/models"]
        self.assertEqual(self.server.auth, [(path, "Bearer dummy-next") for path in paths])
        self.assertIn("[exit=0]", self.server.posts[-1]["messages"][-1]["content"])
        self.assertTrue(json.loads((self.root / "out" / "runs.jsonl").read_text())["passed"])
        self.assert_private(resumed, "dummy-default", "dummy-first", "dummy-next")

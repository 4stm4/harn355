"""Terminal behavior with real commands, including the shared time budget."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import dispatch_tool, tool_bash


class ShellOutputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_progress_cannot_push_a_diagnostic_out_of_view(self):
        command = r"""
        progress() { for ((i=1;i<=1000;i++)); do printf 'fetch %d/1000\r' "$i"; done; }
        progress
        printf 'phase complete\r\nERROR: missing dependency\n' >&2
        progress
        printf 'build failed\n'
        exit 1
        """
        with patch("tools.LOG_DIR", self.root):
            out = tool_bash(self.root, command)
        self.assertEqual(out, "[exit=1]\nphase complete\nERROR: missing dependency\nbuild failed\n")
        self.assertFalse(list(self.root.glob("*.log")))

    def test_crlf_and_final_unterminated_progress(self):
        out = tool_bash(self.root, r"printf 'a\r\n\r\nb\n1%%\r100%%\r'")
        self.assertEqual(out, "[exit=0]\na\n\nb\n100%")

    def test_preserve_overwritten_diagnostic_and_replace_invalid_utf8(self):
        out = tool_bash(self.root, r"printf 'ValueError: bad\rwait\rdone\n\377'")
        self.assertEqual(out, "[exit=0]\nValueError: bad\ndone\n\ufffd")

    def test_signal_hints_keep_failure_status(self):
        for code, signal in [(139, "SIGSEGV"), (141, "SIGPIPE")]:
            with self.subTest(code=code):
                out = tool_bash(self.root, f"exit {code} | cat", pipefail=True)
                self.assertTrue(out.startswith(f"[exit={code}]\n"))
                self.assertIn(signal, out)

    def test_spent_budget_does_not_start_command(self):
        for remaining in (0, -1):
            with self.subTest(remaining=remaining):
                out = dispatch_tool(self.root, "bash", {"command": "touch ran"}, bash_timeout=remaining)
                self.assertEqual(out, "[timeout after 0s]\n")
                self.assertFalse((self.root / "ran").exists())

    def test_remaining_budget_stops_process_group_and_keeps_output(self):
        command = r"printf 'first\rlast\n'; sleep 5 | cat"
        out = dispatch_tool(self.root, "bash", {"command": command}, bash_timeout=0.2)
        self.assertEqual(out, "[timeout after 0.2s]\nlast\n")

    def test_large_budget_does_not_expand_default_timeout(self):
        with patch("tools.tool_bash") as bash:
            dispatch_tool(self.root, "bash", {"command": "true"}, bash_timeout=999)
        self.assertEqual(bash.call_args.kwargs["timeout"], 120)

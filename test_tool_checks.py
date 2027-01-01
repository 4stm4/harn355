import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import CLIP_BASH, dispatch_tool, tool_bash


class ToolChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_pipefail_exposes_failed_runner_without_changing_legacy_default(self):
        # A local stand-in keeps the exit code deterministic without pytest.
        args = {"command": "pytest() { echo failed; return 7; }; pytest | tail -1"}
        legacy = dispatch_tool(self.root, "bash", args)
        self.assertTrue(legacy.startswith("[exit=0]\nfailed\n"))
        self.assertIn("pipefail is off", legacy)
        checked = dispatch_tool(self.root, "bash", args, pipefail=True)
        self.assertEqual(checked, "[exit=7]\nfailed\n")

    def test_pipefail_preserves_success_and_reports_rightmost_failure(self):
        for cmd, code in [("true | cat", 0), ("false | (exit 4) | cat", 4)]:
            with self.subTest(cmd=cmd):
                result = tool_bash(self.root, cmd, pipefail=True)
                self.assertEqual(result, f"[exit={code}]\n")

    def test_empty_command_is_not_a_success(self):
        result = dispatch_tool(self.root, "bash", {"command": "  "}, pipefail=True)
        self.assertTrue(result.startswith("[error]"))

    def test_clipping_preserves_real_exit_status_and_full_output(self):
        cmd = f"printf '[exit=0]\\n%0{CLIP_BASH * 2}d\\nend' 1; exit 17"
        with patch("tools.LOG_DIR", self.root):
            result = tool_bash(self.root, cmd, pipefail=True)
        self.assertTrue(result.startswith("[exit=17]\n[exit=0]"))
        self.assertIn("[truncated ", result)
        self.assertTrue(result.endswith("end"))
        log, = self.root.glob("bash_*.log")
        self.assertIn(str(log), result)
        self.assertEqual(log.read_text(), "[exit=0]\n" + "1".zfill(CLIP_BASH * 2) + "\nend")

    def test_timeout_has_its_own_status(self):
        result = tool_bash(self.root, "sleep 5 | cat", timeout=0.15, pipefail=True)
        self.assertTrue(result.startswith("[timeout after 0.15s]\n"))

    def test_identical_edit_neither_rewrites_nor_claims_a_change(self):
        target = self.root / "example.txt"
        target.write_bytes(b"untouched\r\n")
        args = {"path": target.name, "old_string": "untouched", "new_string": "untouched"}
        result = dispatch_tool(self.root, "edit", args, pipefail=True)
        self.assertTrue(result.startswith("[error] no change"))
        self.assertEqual(target.read_bytes(), b"untouched\r\n")
        args["new_string"] = "changed"
        self.assertTrue(dispatch_tool(self.root, "edit", args).startswith("[edited example.txt]"))
        self.assertEqual(target.read_text(), "changed\n")

"""Source discovery across languages and worktree boundaries."""

import tempfile
import unittest
from pathlib import Path

from eval import _patch_diff_chars, _snapshot_sources
from tools import dispatch_tool, tool_grep


class GrepTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / ".workspace"
        self.root.mkdir()

    def test_find_source_in_mixed_repository(self):
        src = self.root / "src"
        src.mkdir()
        for suffix in ["go", "py", "pyx", "rs", "ts"]:
            (src / f"api.{suffix}").write_text("first\n  StreamChunk()\n")
        out = tool_grep(self.root, r"Stream\w+")
        self.assertEqual(out.splitlines(), [
            f"src/api.{suffix}:2: StreamChunk()" for suffix in ["go", "py", "pyx", "rs", "ts"]
        ])

    def test_skip_generated_binary_hidden_and_symlinked_sources(self):
        outside = self.root.parent / "elsewhere"
        outside.mkdir()
        secret = outside / "external.go"
        secret.write_text("nope")
        (self.root / "link.go").symlink_to(secret)
        (self.root / "linked").symlink_to(outside, target_is_directory=True)
        (self.root / "binary.go").write_bytes(b"nope\0")
        (self.root / ".secret.py").write_text("nope")
        for dirname in ["node_modules", "__pycache__", ".git", "build", "dist", ".venv", "venv"]:
            folder = self.root / dirname
            folder.mkdir()
            (folder / "a.go").write_text("nope")
        self.assertEqual(tool_grep(self.root, "nope"), "[no matches]")
        for path in ("link.go", "linked"):
            out = dispatch_tool(self.root, "grep", {"path": path, "pattern": "nope"})
            self.assertIn("path escapes workdir", out)

    def test_explicit_file_and_limits(self):
        (self.root / "config.custom").write_text("needle")
        self.assertEqual(tool_grep(self.root, "needle", "config.custom"), "config.custom:1: needle")
        (self.root / "f.py").write_text("needle\n" * 40)
        out = tool_grep(self.root, "needle")
        self.assertIn("[hit limit 20;", out)
        self.assertEqual(out.count("needle"), 20)
        self.assertIn("invalid regex", tool_grep(self.root, "("))

    def test_evaluator_counts_non_python_changes(self):
        for path in ("api.go", "extension.pyx", "answer.txt"):
            with self.subTest(path=path):
                before = _snapshot_sources(self.root)
                (self.root / path).write_text("new\n")
                after = _snapshot_sources(self.root)
                self.assertGreater(_patch_diff_chars(before, after), 0)

    def test_large_generated_sources_require_an_explicit_path(self):
        (self.root / "bundle.js").write_text("needle\n" + "x" * (2 * 1024 * 1024))
        self.assertEqual(tool_grep(self.root, "needle"), "[no matches]")
        self.assertEqual(tool_grep(self.root, "needle", "bundle.js"), "bundle.js:1: needle")

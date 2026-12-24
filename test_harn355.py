import tempfile
import unittest
from pathlib import Path

from harness import (
    _compact_messages,
    _edit_miss_hint,
    _protected_read_ids,
    _traceback_paths,
)
from tools import tool_bash, tool_edit, tool_read


class ReadPrefixTests(unittest.TestCase):
    def test_truncated_read_returns_contiguous_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            path = workdir / "wide.py"
            path.write_text("\n".join(f"line-{i}-" + ("x" * 80) for i in range(1, 201)), encoding="utf-8")
            out = tool_read(workdir, "wide.py", 1, 200)
            self.assertIn("[truncated at line ", out)
            self.assertIn(" of requested 200; call read start_line=", out)
            self.assertNotIn("... [truncated ", out)
            body = out.split("\n", 1)[1]
            shown = [ln for ln in body.splitlines() if ln[:1].isdigit()]
            nums = [int(ln.split(":", 1)[0]) for ln in shown]
            self.assertEqual(nums, list(range(1, nums[-1] + 1)))
            self.assertLess(nums[-1], 200)
            self.assertIn(f"call read start_line={nums[-1] + 1}", out)


class BashPipeWarningTests(unittest.TestCase):
    def test_pytest_tail_warns_without_pipefail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            out = tool_bash(workdir, "python3 -m pytest -q missing_test.py 2>&1 | tail -5")
            self.assertIn("[warn] pytest/unittest is piped to head/tail", out)
            self.assertIn("pipefail is off", out)
            self.assertTrue(out.startswith("[exit=0]"))

    def test_plain_pytest_has_no_pipe_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            out = tool_bash(workdir, "python3 -c 'print(1)'")
            self.assertNotIn("[warn] pytest/unittest is piped", out)


class EditHintTests(unittest.TestCase):
    def test_miss_hint_returns_nearby_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            target = workdir / "engine.py"
            lines = [f"line {i}" for i in range(1, 80)]
            lines[40] = '            result = {"value": result}'
            target.write_text("\n".join(lines) + "\n", encoding="utf-8")
            miss = tool_edit(
                workdir,
                "engine.py",
                'stored_result: Any = {"value": result}',
                'stored_result: Any = {"data": result}',
            )
            self.assertIn("old_string not found", miss)
            hint = _edit_miss_hint(workdir, "engine.py", 'stored_result: Any = {"value": result}')
            self.assertIn('result = {"value": result}', hint)
            self.assertIn("[edit-hint]", hint)


class CompactionProtectTests(unittest.TestCase):
    def test_latest_read_of_edited_or_traceback_file_is_kept(self) -> None:
        messages = [
            {"role": "tool", "tool_call_id": "r1", "content": "OLD ENGINE READ"},
            {"role": "tool", "tool_call_id": "r2", "content": "OLD BATCH READ"},
            {"role": "tool", "tool_call_id": "g1", "content": "OLD GREP"},
            {"role": "tool", "tool_call_id": "r3", "content": "RECENT OTHER READ"},
        ]
        tool_meta = {
            "r1": {"turn": 1, "tool": "read", "raw_len": 14, "path": "pyjobkit/engine.py"},
            "r2": {"turn": 1, "tool": "read", "raw_len": 13, "path": "pyjobkit/batch.py"},
            "g1": {"turn": 1, "tool": "grep", "raw_len": 8, "path": "pyjobkit/engine.py"},
            "r3": {"turn": 3, "tool": "read", "raw_len": 16, "path": "tests/test_batch.py"},
        }
        protected = _protected_read_ids(
            tool_meta,
            edited_files={"pyjobkit/batch.py"},
            traceback_files=_traceback_paths('File "pyjobkit/engine.py", line 481'),
        )
        compacted, _, _ = _compact_messages(messages, current_turn=5, tool_meta=tool_meta, protected_read_ids=protected)
        by_id = {msg["tool_call_id"]: msg["content"] for msg in compacted}
        self.assertEqual(by_id["r1"], "OLD ENGINE READ")
        self.assertEqual(by_id["r2"], "OLD BATCH READ")
        self.assertIn("[omitted earlier grep output", by_id["g1"])
        self.assertEqual(by_id["r3"], "RECENT OTHER READ")


if __name__ == "__main__":
    unittest.main()

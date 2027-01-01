"""Script the model only. Real tools change files and a separate process scores each patch."""

import io
import json
import shlex
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import eval as evaluation


# Ignore PYTHONOPTIMIZE and avoid stale bytecode after an in-place edit.
PYTHON = [sys.executable, "-E", "-B", "-c"]


def completion(*calls):
    message = {"role": "assistant", "content": None if calls else "The example passed."}
    if calls:
        message["tool_calls"] = [
            {"id": call_id, "type": "function",
             "function": {"name": name, "arguments": json.dumps(args)}}
            for call_id, name, args in calls
        ]
    return {"choices": [{"message": message,
                         "finish_reason": "tool_calls" if calls else "stop"}]}


class IndependentTaskTests(unittest.TestCase):
    def exercise(self, *, prompt, filename, source, old, new, example, verifier, expected_failure=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            (repo / filename).write_text(source, encoding="utf-8")
            # Keep the scoring cases outside the workspace copied for the agent.
            baseline = subprocess.run([*PYTHON, verifier], cwd=repo,
                                      capture_output=True, text=True, timeout=10)
            self.assertEqual(baseline.returncode, 1, baseline.stderr)
            self.assertIn("AssertionError", baseline.stderr)
            tasks = root / "tasks.jsonl"
            task = {"id": "repair", "prompt": prompt, "verify_cmd": shlex.join([*PYTHON, verifier])}
            tasks.write_text(json.dumps(task) + "\n", encoding="utf-8")
            out = root / "out"
            argv = ["eval.py", "--strategy", "efficient", "--attempts", "1",
                    "--repo", str(repo), "--tasks", str(tasks), "--out", str(out)]
            check = {"command": shlex.join([*PYTHON, example])}
            replies = [
                completion(("read", "read", {"path": filename}), ("repro", "bash", check)),
                completion(("fix", "edit", {"path": filename, "old_string": old, "new_string": new})),
                completion(("check", "bash", check)),
                completion(),
            ]
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()), \
                    patch.object(evaluation, "_host_state", return_value={}), \
                    patch("harness._post_chat", side_effect=replies) as chat:
                evaluation.main()

            self.assertEqual(chat.call_count, 4)
            row = json.loads((out / "runs.jsonl").read_text(encoding="utf-8"))
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["strategy"], "efficient")
            for record in (row, summary):
                self.assertEqual(record["model_calls"], chat.call_count)
                self.assertEqual(record["batch_turns"], 1)
                self.assertEqual(record["pre_stop_rejections"], 0)
            self.assertEqual(row["post_edit_shell"], "ok")
            self.assertEqual(row["fail_reason"], expected_failure)
            self.assertEqual(row["passed"], expected_failure is None)
            trace = (out / "traces" / "repair_att1.jsonl").read_text(encoding="utf-8")
            events = [json.loads(line) for line in trace.splitlines()]
            statuses = [e["response_preview"].splitlines()[0] for e in events if e["tool"] == "bash"]
            self.assertEqual(statuses, ["[exit=1]", "[exit=0]"])
            self.assertEqual((repo / filename).read_text(encoding="utf-8"), source)

    def csv_task(self, replacement, expected_failure=None):
        self.exercise(
            prompt="Parse one CSV record, preserving escaped quotes, embedded commas and empty fields.",
            filename="records.py",
            source="def parse(row):\n    return row.split(',')\n",
            old="return row.split(',')", new=replacement,
            example="""from records import parse
assert parse('"red",blue') == ['red', 'blue']
""",
            verifier="""from records import parse
assert parse('1,"Doe, Ann","a""b",') == ['1', 'Doe, Ann', 'a"b', '']
assert parse(', ,x') == ['', ' ', 'x']
""",
            expected_failure=expected_failure,
        )

    def test_csv_quoting(self):
        self.csv_task("import csv\n    return next(csv.reader([row]))")

    def test_csv_partial_fix_passes_example_but_fails_external_verifier(self):
        self.csv_task("""return [cell.strip('"') for cell in row.split(',')]""", "wrong_patch")

    def test_sql_nullable_exclusion(self):
        setup = """import sqlite3
from pathlib import Path
db = sqlite3.connect(':memory:')
db.executescript('CREATE TABLE jobs(id INTEGER PRIMARY KEY); CREATE TABLE done(job_id INTEGER);')
db.execute('INSERT INTO jobs VALUES (3), (2), (1)')
query = Path('pending.sql').read_text()
"""
        self.exercise(
            prompt="List unfinished job IDs in ascending order. Ignore NULLs and duplicate receipts.",
            filename="pending.sql",
            source="SELECT id FROM jobs WHERE id NOT IN (SELECT job_id FROM done) ORDER BY id\n",
            old="SELECT job_id FROM done", new="SELECT job_id FROM done WHERE job_id IS NOT NULL",
            example=setup + """db.execute('INSERT INTO done VALUES (NULL)')
assert db.execute(query).fetchall() == [(1,), (2,), (3,)]
""",
            verifier=setup + """db.execute('INSERT INTO done VALUES (2), (NULL), (2)')
assert db.execute(query).fetchall() == [(1,), (3,)]
db.execute('INSERT INTO done VALUES (1), (3)')
assert db.execute(query).fetchall() == []
""",
        )

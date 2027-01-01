"""Verify that each public repair exercise rejects its baseline and accepts a control."""

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


FIXTURES = Path(__file__).resolve().with_name("fixtures")

# Controls stay outside fixtures/repair, the only directory copied to the agent.
CONTROLS = {
    "subscriptions": '''def active_plans(db):
    return db.execute("""
        SELECT account, plan FROM events AS e
        WHERE state = 'active' AND seq = (
            SELECT seq FROM events
            WHERE account = e.account AND stamp IS NOT NULL
            ORDER BY stamp DESC, seq DESC LIMIT 1
        )
        ORDER BY account
    """).fetchall()
''',
    "inbox": '''import csv
import io

def messages(text):
    items = {}
    for row in csv.DictReader(io.StringIO(text, newline="")):
        if row["code"]:
            items.setdefault(row["code"], row["body"])
    return list(items.items())
''',
    "schedule": '''def merge(windows):
    merged = []
    for start, stop in sorted(windows):
        if start > stop:
            raise ValueError("reversed")
        if start == stop:
            continue
        if merged and start < merged[-1][1]:
            left, right = merged[-1]
            merged[-1] = (left, max(right, stop))
        else:
            merged.append((start, stop))
    return merged
''',
}


class FixtureTests(unittest.TestCase):
    def test_external_verifiers(self):
        raw = (FIXTURES / "tasks.jsonl").read_text(encoding="utf-8")
        tasks = [json.loads(line) for line in raw.splitlines()]
        self.assertCountEqual([task["id"] for task in tasks], CONTROLS)
        for task in tasks:
            name = task["id"]
            command = ["bash", "-o", "pipefail", "-c", task["verify_cmd"]]
            with self.subTest(task=name), tempfile.TemporaryDirectory() as tmp:
                work = shutil.copytree(FIXTURES / "repair", Path(tmp) / "repo")
                before = subprocess.run(command, cwd=work, capture_output=True, text=True, timeout=10)
                self.assertEqual(before.returncode, 1, before.stderr)
                self.assertIn("AssertionError", before.stderr)
                (work / f"{name}.py").write_text(CONTROLS[name], encoding="utf-8")
                after = subprocess.run(command, cwd=work, capture_output=True, text=True, timeout=10)
                self.assertEqual(after.returncode, 0, after.stderr)

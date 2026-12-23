#!/usr/bin/env python3
"""Convert SWE-bench Lite JSONL rows into harn355 tasks.jsonl records.

Stdlib only. The output keeps id/prompt/verify_cmd so eval.py can read it,
and adds repo/base_commit for a later checkout step.
"""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path


def _as_list(value) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text[0] in "[{":
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(item) for item in parsed]
        return [text]
    return [str(value)]


def _verify_cmd(row: dict) -> str:
    tests = _as_list(row.get("FAIL_TO_PASS"))
    if not tests:
        return "python -m pytest -q"
    quoted = " ".join(shlex.quote(test) for test in tests)
    return f"python -m pytest -q {quoted}"


def _prompt(row: dict) -> str:
    repo = row.get("repo") or ""
    commit = row.get("base_commit") or ""
    statement = (row.get("problem_statement") or row.get("prompt") or "").strip()
    header = (
        f"Fix the issue in {repo} at base commit {commit}. "
        "Make a minimal change, run the relevant tests, and stop once they pass."
    )
    if statement:
        return f"{header}\n\n{statement}"
    return header


def convert_row(row: dict) -> dict:
    instance_id = row.get("instance_id") or row.get("id")
    if not instance_id:
        raise ValueError("row is missing instance_id")
    repo = row.get("repo")
    base_commit = row.get("base_commit")
    if not repo or not base_commit:
        raise ValueError(f"{instance_id}: missing repo or base_commit")
    return {
        "id": str(instance_id),
        "repo": str(repo),
        "base_commit": str(base_commit),
        "prompt": _prompt(row),
        "verify_cmd": _verify_cmd(row),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert SWE-bench Lite JSONL to harn355 tasks.jsonl")
    ap.add_argument(
        "--in",
        dest="src",
        default="swebench_lite.jsonl",
        help="Input SWE-bench Lite JSONL (default: swebench_lite.jsonl)",
    )
    ap.add_argument("--out", default="tasks_swebench.jsonl", help="Output tasks JSONL")
    ap.add_argument("--limit", type=int, default=0, help="Convert only the first N rows (0 = all)")
    args = ap.parse_args()

    src = Path(args.src)
    rows = []
    for line_no, line in enumerate(src.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{src}:{line_no}: invalid JSON: {exc}") from exc
        if args.limit and len(rows) >= args.limit:
            break

    out = Path(args.out)
    with out.open("w", encoding="utf-8") as fout:
        for row in rows:
            fout.write(json.dumps(convert_row(row), ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} tasks to {out}")


if __name__ == "__main__":
    main()

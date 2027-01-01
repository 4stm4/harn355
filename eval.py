import argparse
import difflib
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path

from cli import add_agent_args, agent_options, positive_int, resolve_api_key
from harness import ModelError, __version__, model_request, run_agent
from tools import SOURCE_SUFFIXES, source_files, task_environment

COPY_IGNORE = shutil.ignore_patterns(
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    "build",
    "*.egg-info",
    ".claude",
    ".cursor",
)

BASELINE_TOKENS_IN = {"pj_01": 9792, "pj_02": 20248}
RUN_COUNTERS = ("model_calls", "tool_calls", "batch_turns", "reused_reads", "pre_stop_rejections",
                "truncated_responses", "stalled_turns")


def _attach_venv(repo: Path, workdir: Path) -> None:
    src = repo / ".venv"
    if src.is_dir():
        (workdir / ".venv").symlink_to(src.resolve())


def _apply_patches(workdir: Path, patches: list[dict]) -> None:
    for patch in patches:
        path = workdir / patch["path"]
        text = path.read_text(encoding="utf-8")
        old = patch["old"]
        new = patch["new"]
        count = text.count(old)
        if count != 1:
            raise RuntimeError(f"patch {patch['path']!r} matched {count} times")
        path.write_text(text.replace(old, new, 1), encoding="utf-8")


def _snapshot_sources(workdir: Path) -> dict[str, str]:
    snap = {}
    for path in source_files(workdir, suffixes=SOURCE_SUFFIXES | {".txt"}):
        data = path.read_bytes()
        if b"\0" not in data:
            snap[str(path.relative_to(workdir))] = data.decode("utf-8", errors="replace")
    return snap


def _patch_diff_chars(before: dict[str, str], after: dict[str, str]) -> int:
    chunks = []
    for rel in sorted(set(before) | set(after)):
        a = before.get(rel, "").splitlines(keepends=True)
        b = after.get(rel, "").splitlines(keepends=True)
        if a == b:
            continue
        chunks.append(
            "".join(
                difflib.unified_diff(a, b, fromfile=f"a/{rel}", tofile=f"b/{rel}", n=2)
            )
        )
    return sum(len(c) for c in chunks)


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    idx = (len(ordered) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 2)


def _fail_reason(
    passed: bool,
    hit_max_turns: bool,
    *,
    hit_time_limit: bool = False,
    hit_output_limit: bool = False,
    tool_error: bool = False,
    patch_diff_chars: int = 0,
) -> str | None:
    if passed:
        return None
    if hit_time_limit:
        return "timeout"
    if hit_output_limit:
        return "output_limit"
    if hit_max_turns:
        return "max_turns"
    if tool_error and patch_diff_chars == 0:
        return "tool_error"
    return "wrong_patch"


def _trace_tool_error(trace_path: Path) -> bool:
    if not trace_path.is_file():
        return False
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        preview = str(row.get("response_preview") or "")
        if preview.startswith("[error]") or preview.startswith("[timeout"):
            return True
    return False


def _host_state(base_url: str, requested_model: str, api_key: str) -> dict:
    state = {
        "ts": __import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"),
        "loadavg": list(os.getloadavg()),
        "base_url": base_url,
        "server_ok": False,
        "model": None,
    }
    try:
        import urllib.request

        req = model_request(f"{base_url.rstrip('/')}/models", api_key)
        with urllib.request.urlopen(req, timeout=8) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = payload.get("data") or []
        state["server_ok"] = True
        if any(m.get("id") == requested_model for m in models):
            state["model"] = requested_model
    except Exception as exc:
        state["server_error"] = type(exc).__name__
    return state


def main() -> None:
    ap = argparse.ArgumentParser()
    add_agent_args(ap)
    ap.add_argument("--repo", required=True, help="Path to the checkout to copy for each attempt")
    ap.add_argument("--tasks", required=True, help="JSONL file with {id, prompt, verify_cmd}")
    ap.add_argument("--out", default="./eval_out")
    ap.add_argument("--attempts", type=positive_int, default=3)
    args = ap.parse_args()
    api_key = resolve_api_key(ap, args)
    options = agent_options(args)

    repo = Path(args.repo).resolve()
    if not repo.is_dir():
        ap.error("--repo must be an existing directory")
    task_bytes = Path(args.tasks).read_bytes()
    tasks = [json.loads(line) for line in task_bytes.decode("utf-8").splitlines() if line.strip()]
    for task in tasks:
        task_id = task.get("id")
        if (not isinstance(task_id, str) or not task_id or task_id in (".", "..")
                or "/" in task_id or "\\" in task_id or "\x00" in task_id):
            ap.error("task IDs must be nonempty file names without path separators")
    if not tasks:
        ap.error("provide at least one task")
    if len({t["id"] for t in tasks}) != len(tasks):
        ap.error("task IDs must be unique")
    out_dir = Path(args.out)
    traces_dir = out_dir / "traces"
    out_dir.mkdir(parents=True, exist_ok=True)
    if traces_dir.is_symlink():
        ap.error("traces directory must not be a symlink")
    traces_dir.mkdir(parents=True, exist_ok=True)
    runs_path = out_dir / "runs.jsonl"
    config = {
        "version": __version__,
        "profile": args.profile,
        **options,
        "attempts": args.attempts,
        "repo": str(repo),
        "tasks_sha256": hashlib.sha256(task_bytes).hexdigest(),
    }
    config_path = out_dir / "run_config.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            ap.error("run configuration changed, choose a fresh --out directory")
    elif runs_path.exists() and runs_path.stat().st_size:
        ap.error("existing runs have no run_config.json, choose a fresh --out directory")
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    start_path = out_dir / "host_state_start.json"
    host_state_now = _host_state(options["base_url"], options["model"], api_key)
    host_state_resume = None
    if start_path.is_file():
        host_state_start = json.loads(start_path.read_text(encoding="utf-8"))
        host_state_resume = host_state_now
    else:
        host_state_start = host_state_now
        start_path.write_text(json.dumps(host_state_start, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("host_state_start", json.dumps(host_state_start, ensure_ascii=False))
    if host_state_resume is not None:
        print("host_state_resume", json.dumps(host_state_resume, ensure_ascii=False))

    results = []
    done = set()
    if runs_path.is_file():
        for line in runs_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            results.append(row)
            done.add((row["task_id"], int(row["attempt"])))
    mode = "a" if results else "w"
    with runs_path.open(mode, encoding="utf-8") as fout:
        for t in tasks:
            for att in range(1, args.attempts + 1):
                if (t["id"], att) in done:
                    print(f"{t['id']} att={att}: skip (already recorded)")
                    continue
                with tempfile.TemporaryDirectory(prefix="h_eval_") as tmp:
                    wd = (Path(tmp) / "repo").resolve()
                    shutil.copytree(repo, wd, ignore=COPY_IGNORE)
                    _attach_venv(repo, wd)
                    _apply_patches(wd, t.get("patches") or [])
                    before = _snapshot_sources(wd)
                    trace_path = traces_dir / f"{t['id']}_att{att}.jsonl"
                    if trace_path.is_symlink():
                        ap.error("trace path must not be a symlink")
                    try:
                        res = run_agent(wd, t["prompt"], trace_path=trace_path, api_key=api_key, **options)
                        after = _snapshot_sources(wd)
                        chk = subprocess.run(
                            ["bash", "-o", "pipefail", "-c", t["verify_cmd"]],
                            cwd=str(wd),
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True,
                            timeout=120,
                            env=task_environment(wd, api_key),
                        )
                        passed = chk.returncode == 0
                        patch_diff_chars = _patch_diff_chars(before, after)
                        tool_error = _trace_tool_error(trace_path)
                        row = {
                            "task_id": t["id"],
                            "attempt": att,
                            "passed": passed,
                            "turns": res["turns"],
                            **{key: res[key] for key in RUN_COUNTERS},
                            "post_edit_shell": res["post_edit_shell"],
                            "hit_max_turns": res["hit_max_turns"],
                            "hit_time_limit": bool(res.get("hit_time_limit")),
                            "hit_output_limit": bool(res.get("hit_output_limit")),
                            "tokens_in": res["tokens_in"],
                            "tokens_out": res["tokens_out"],
                            "latency_s": res["latency_s"],
                            "anti_collapse_hits": res["anti_collapse_hits"],
                            "patch_diff_chars": patch_diff_chars,
                            "cached_tokens": res.get("cached_tokens", 0),
                            "cached_tokens_present": bool(res.get("cached_tokens_present")),
                            "compacted_turns": res.get("compacted_turns", 0),
                            "tool_error": tool_error,
                            "fail_reason": _fail_reason(
                                passed,
                                bool(res.get("hit_max_turns")),
                                hit_time_limit=bool(res.get("hit_time_limit")),
                                hit_output_limit=bool(res.get("hit_output_limit")),
                                tool_error=tool_error,
                                patch_diff_chars=patch_diff_chars,
                            ),
                        }
                    except (ModelError, subprocess.TimeoutExpired) as exc:
                        # Leave the interrupted attempt unscored so a rerun can resume it.
                        reason = str(exc) if isinstance(exc, ModelError) else "verifier timeout"
                        ap.exit(1, f"{t['id']} att={att}: {reason}. Evaluation paused.\n")
                    except Exception as exc:
                        after = _snapshot_sources(wd)
                        patch_diff_chars = _patch_diff_chars(before, after)
                        row = {
                            "task_id": t["id"],
                            "attempt": att,
                            "passed": False,
                            "turns": 0,
                            **dict.fromkeys(RUN_COUNTERS, 0),
                            "post_edit_shell": None,
                            "hit_max_turns": False,
                            "hit_time_limit": False,
                            "hit_output_limit": False,
                            "tokens_in": 0,
                            "tokens_out": 0,
                            "latency_s": 0.0,
                            "anti_collapse_hits": 0,
                            "patch_diff_chars": patch_diff_chars,
                            "cached_tokens": 0,
                            "cached_tokens_present": False,
                            "compacted_turns": 0,
                            "tool_error": True,
                            "fail_reason": "tool_error",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    results.append(row)
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fout.flush()
                    print(
                        f"{t['id']} att={att}: passed={row['passed']} turns={row['turns']} "
                        f"tok={row['tokens_in']}+{row['tokens_out']} t={row['latency_s']}s "
                        f"cached={row['cached_tokens']} fail={row['fail_reason']}"
                    )

    total = len(results)
    passed_n = sum(1 for r in results if r["passed"])
    latencies = [float(r["latency_s"]) for r in results]
    fails = [r for r in results if not r["passed"]]
    failures = {}
    for reason in ("max_turns", "wrong_patch", "tool_error", "timeout", "output_limit"):
        count = sum(r["fail_reason"] == reason for r in fails)
        failures[f"fail_{reason}"] = count
        failures[f"fail_{reason}_share"] = round(100.0 * count / len(fails), 2) if fails else 0.0

    by_attempt = {}
    for att in range(1, args.attempts + 1):
        subset = [r for r in results if r["attempt"] == att]
        n = len(subset)
        by_attempt[str(att)] = {
            "trials": n,
            "passed": sum(1 for r in subset if r["passed"]),
            "pass_rate": round(100.0 * sum(1 for r in subset if r["passed"]) / n, 2) if n else 0.0,
        }

    by_task = {}
    for t in tasks:
        subset = [r for r in results if r["task_id"] == t["id"]]
        n = len(subset)
        by_task[t["id"]] = {
            "passed": sum(1 for r in subset if r["passed"]),
            "attempts": n,
            "pass_rate": round(100.0 * sum(1 for r in subset if r["passed"]) / n, 2) if n else 0.0,
            "avg_turns": round(sum(r["turns"] for r in subset) / n, 2) if n else 0.0,
            "avg_tokens_in": round(sum(r["tokens_in"] for r in subset) / n, 1) if n else 0.0,
            "avg_tokens_out": round(sum(r["tokens_out"] for r in subset) / n, 1) if n else 0.0,
            "avg_latency_s": round(sum(r["latency_s"] for r in subset) / n, 2) if n else 0.0,
            "avg_cached_tokens": round(sum(r.get("cached_tokens", 0) for r in subset) / n, 1) if n else 0.0,
        }

    after_tokens = {
        tid: by_task[tid]["avg_tokens_in"]
        for tid in ("pj_01", "pj_02")
        if tid in by_task
    }
    summary = {
        **config,
        "total_trials": total,
        **{key: sum(r[key] for r in results) for key in RUN_COUNTERS},
        "avg_model_calls": round(sum(r["model_calls"] for r in results) / total, 2) if total else 0.0,
        "pass_rate": round(100.0 * passed_n / total, 2) if total else 0.0,
        "pass_rate_by_attempt": by_attempt,
        "avg_turns": round(sum(r["turns"] for r in results) / total, 2) if total else 0.0,
        "avg_tokens_in": round(sum(r["tokens_in"] for r in results) / total, 1) if total else 0.0,
        "avg_tokens_out": round(sum(r["tokens_out"] for r in results) / total, 1) if total else 0.0,
        "avg_latency_s": round(sum(r["latency_s"] for r in results) / total, 2) if total else 0.0,
        "p50_latency_s": _percentile(latencies, 0.50),
        "p95_latency_s": _percentile(latencies, 0.95),
        "anti_collapse_hits": sum(int(r["anti_collapse_hits"]) for r in results),
        "avg_cached_tokens": round(sum(int(r.get("cached_tokens", 0)) for r in results) / total, 1) if total else 0.0,
        "cached_tokens_present": any(r.get("cached_tokens_present") for r in results),
        "cached_tokens_gt0_trials": sum(1 for r in results if int(r.get("cached_tokens", 0)) > 0),
        "compacted_turns": sum(int(r.get("compacted_turns", 0)) for r in results),
        **failures,
        "host_state_start": host_state_start,
        "host_state_resume": host_state_resume,
        "host_state_end": _host_state(options["base_url"], options["model"], api_key),
        "tokens_in_before_compress": BASELINE_TOKENS_IN,
        "tokens_in_after_compress": after_tokens,
        "by_task": by_task,
        "latency_stdev_s": round(statistics.pstdev(latencies), 2) if len(latencies) > 1 else 0.0,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("host_state_end", json.dumps(summary["host_state_end"], ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

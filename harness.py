import difflib
import hashlib
import json
import math
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from tools import TOOL_SCHEMAS, dispatch_tool, task_environment

__version__ = "0.4.0.dev0"

SYSTEM_PROMPT = (
    "You are a minimal coding agent. Solve the task with the fewest tool calls. "
    "Use grep/read to locate code, edit to make minimal unique replacements (inspect returned diff), "
    "and bash to run targeted tests. Never guess paths. Stop and summarize once tests pass."
)
STRATEGIES = ("classic", "checked", "efficient")
_CHECK_PROMPT = (
    " After editing, run a targeted check with bash. Report what actually ran and any failures."
)
_BATCH_PROMPT = (
    " Request independent reads and searches together in one reply. "
    "Tools execute in order. Wait for results before choosing dependent edits."
    " Start with a tool call. Use short commands and narrow reads. "
    "Once localized, make a targeted change and check the requested result."
)
_LENGTH_REMINDER = (
    "The previous reply exceeded the output limit. Nothing from that reply was executed. "
    "Return one small, complete tool call now. Split large changes into smaller steps."
)
_CHECK_REMINDER = (
    "No successful shell command followed the latest edit, or the last command failed. "
    "Run a focused check with bash, fix failures if possible, and report any remaining limitations."
)

DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_MODEL = "4stm4/Muse-Glimmer-1.5-27B-Text-EN-RU-MLX-4bit"
DEFAULT_MAX_TOKENS = 1024
COMPACT_KEEP_TURNS = 2
COMPACT_TOOLS = frozenset({"read", "grep", "bash"})
CHAT_TIMEOUT_S = 600
CHAT_RETRIES = 2
EDIT_HINT_RADIUS = 25
_PY_PATH_RE = re.compile(r"([\w./-]+\.py)")
_TRACEBACK_MARKERS = ("Traceback", "FAILURES", "AssertionError", "FAILED")
_LOG_SUFFIX = re.compile(r"(full log: [^\n]*?/harness_logs/\w+_)[0-9a-f]{8}(\.log\] \.\.\.)")


class ModelError(RuntimeError):
    """The model endpoint could not provide a usable response."""


class _DeadlineExpired(Exception):
    """The agent used its time budget while waiting for a model response."""


def _remaining(deadline: float | None) -> float | None:
    return None if deadline is None else max(0.0, deadline - time.monotonic())


@dataclass
class _Progress:
    """Track observed results across turns without caching filesystem operations."""

    recent: dict[bytes, int] = field(default_factory=dict)
    failures: dict[str, str] = field(default_factory=dict)
    stalled_turns: int = 0
    streak: int = 0
    warned_budget: bool = False

    def observe(self, turn: int, name: str, args: dict, output: str) -> bool:
        if output.startswith("[edited "):
            self.recent.clear()
            return False
        # Bash may change the workspace even when it prints the same text.
        # Compare fresh observations. Never replay or suppress a shell command.
        # Only normalize the random filename in our own truncation marker.
        stable = _LOG_SUFFIX.sub(r"\1<id>\2", output)
        key = json.dumps([name, args, stable], sort_keys=True, ensure_ascii=False)
        signature = hashlib.sha256(key.encode("utf-8", errors="replace")).digest()
        previous = self.recent.get(signature)
        self.recent[signature] = turn
        return previous is not None and 0 < turn - previous <= 6

    def remember(self, meta: dict, call_id: str, args: dict, output: str) -> None:
        """Leave navigation cues and at most two unresolved shell failures."""
        entry = meta[call_id]
        if entry["tool"] == "bash":
            command = args.get("command") or args.get("cmd")
            if not isinstance(command, str):
                return
            previous = self.failures.pop(command, None)
            if previous:
                meta[previous].pop("summary", None)
            if not output.startswith("[exit=0]"):
                if len(self.failures) == 2:
                    oldest = self.failures.pop(next(iter(self.failures)))
                    meta[oldest].pop("summary", None)
                self.failures[command] = call_id
                excerpt = output if len(output) <= 480 else output[:200] + "\n...\n" + output[-260:]
                entry["summary"] = "[earlier shell failure]\n" + excerpt
        elif entry["tool"] == "read" and entry["path"] and not output.startswith("[error]"):
            entry["summary"] = "[earlier read] " + output.partition("\n")[0][:140]
        elif entry["tool"] == "grep":
            locations = re.findall(r"^([^:\n]+:\d+):", output, re.MULTILINE)
            if locations:
                entry["summary"] = "[earlier matches] " + ", ".join(locations[:3])[:160]

    def finish_turn(self, turn: int, repeated: bool, turns_left: int) -> str:
        self.recent = {sig: t for sig, t in self.recent.items() if turn - t < 6}
        self.streak = self.streak + 1 if repeated else 0
        if not repeated:
            return ""
        self.stalled_turns += 1
        if self.streak == 1:
            return ("\n[stalled] Same action and result as an earlier turn. Use the evidence above. "
                    "Try a different symbol, inspect a caller or run a focused reproduction.")
        return (f"\n[stalled] {self.streak} repeated turns. {turns_left} turns left. "
                "Change approach now. If the cause is clear, apply a minimal fix and verify it. "
                "Otherwise test a different hypothesis.")

    def warn_budget(self, turns_left: int, seconds_left: float, budget: float) -> str:
        if self.warned_budget or turns_left < 1 or seconds_left <= 0:
            return ""
        if turns_left > 3 and seconds_left > budget * 0.2:
            return ""
        self.warned_budget = True
        return (f"\n[budget] At most {turns_left} turns and {seconds_left:.1f}s left. "
                "Prioritize the requested deliverable and a focused check. Report any gaps.")


@dataclass
class _RunState:
    strategy: str
    tool_env: dict = field(repr=False)
    post_edit_shell: str = "no_edit"
    pre_stop_rejections: int = 0
    tool_calls: int = 0
    batch_turns: int = 0
    reused_reads: int = 0

    @property
    def prompt(self) -> str:
        if self.strategy == "classic":
            return SYSTEM_PROMPT
        return SYSTEM_PROMPT + _CHECK_PROMPT + (_BATCH_PROMPT if self.strategy == "efficient" else "")

    def observe(self, name: str, output: str) -> None:
        # A shell exit status is evidence about the command only. Task scoring
        # belongs to the external verifier, even when the command succeeded.
        self.tool_calls += 1
        if name == "edit" and output.startswith("[edited "):
            self.post_edit_shell = "missing"
        elif name == "bash" and self.post_edit_shell != "no_edit":
            self.post_edit_shell = "ok" if output.startswith("[exit=0]\n") else "failed"

    def request_check(self) -> bool:
        if (
            self.strategy == "classic"
            or self.pre_stop_rejections
            or self.post_edit_shell not in ("missing", "failed")
        ):
            return False
        self.pre_stop_rejections += 1
        return True

    def run_tool(self, workdir: Path, call: dict, lookups: dict,
                 bash_timeout: float | None = None) -> tuple[dict, str, str | None]:
        fn = call["function"]["name"]
        if fn not in ("read", "grep"):
            lookups.clear()
        raw = call["function"].get("arguments", "{}")
        if not isinstance(raw, str):
            raw = json.dumps(raw)
        call["function"]["arguments"] = raw
        try:
            args = json.loads(raw)
        except json.JSONDecodeError:
            args = None
        if not isinstance(args, dict):
            return {}, "[error] tool arguments must be a JSON object", None

        key = None
        if self.strategy == "efficient" and fn in ("read", "grep"):
            key = (fn, json.dumps(args, sort_keys=True))
            if key in lookups:
                self.reused_reads += 1
                first = lookups[key]
                return args, f"[same result as {first} in this batch]", first

        out = dispatch_tool(workdir, fn, args, pipefail=self.strategy != "classic",
                            env=self.tool_env, bash_timeout=bash_timeout)
        if key and not out.startswith("[error]"):
            lookups[key] = call["id"]
        return args, out, None


def _validate_batch(calls: list, prior: dict) -> None:
    """Validate identities before executing any side effects in this reply."""
    if not isinstance(calls, list):
        raise ModelError("Expected an array of tool calls")
    seen = set()
    for call in calls:
        if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
            raise ModelError("Malformed tool call")
        fn = call["function"].get("name")
        if not isinstance(fn, str) or not fn:
            raise ModelError("Missing tool name")
        key = call.get("id")
        if not isinstance(key, str) or not key or key in seen:
            raise ModelError("Missing or duplicate tool call ID in reply")
        seen.add(key)
        # Some local providers restart their ID counter on each turn.
        if key in prior:
            call["id"] = f"call_{len(prior)}_{len(seen)}_{key}"
    ids = {call["id"] for call in calls}
    if len(ids) != len(calls) or not ids.isdisjoint(prior):
        raise ModelError("Ambiguous tool call ID")


def model_request(url: str, api_key: str, payload: dict | None = None) -> urllib.request.Request:
    req = urllib.request.Request(url)
    # urllib copies ordinary headers when following redirects, even across hosts.
    req.add_unredirected_header("Authorization", f"Bearer {api_key}")
    if payload is not None:
        req.data = json.dumps(payload).encode("utf-8")
        req.add_header("Content-Type", "application/json")
    return req


def _post_chat(
    base_url: str, model: str, messages: list, temperature: float, api_key: str,
    *, max_tokens: int = DEFAULT_MAX_TOKENS, reasoning_effort: str | None = None,
    deadline: float | None = None,
) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "tools": TOOL_SCHEMAS,
        "tool_choice": "auto",
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    req = model_request(f"{base_url.rstrip('/')}/chat/completions", api_key, payload)
    for attempt in range(1, CHAT_RETRIES + 1):
        left = _remaining(deadline)
        if left == 0:
            raise _DeadlineExpired
        timeout = CHAT_TIMEOUT_S if left is None else min(CHAT_TIMEOUT_S, left)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read())
            choice = data["choices"][0]
            if choice.get("finish_reason") == "length":
                # Account for usage in the loop, without interpreting partial arguments.
                return data
            message = choice["message"]
            if not isinstance(message, dict) or not (message.get("tool_calls") or message.get("content")):
                raise ModelError("Expected text or tool calls from the model endpoint")
            return data
        except urllib.error.HTTPError as exc:
            # HTTPError is a URLError. Never retry a quota or client error.
            exc.close()
            if exc.code < 500 or attempt >= CHAT_RETRIES:
                raise ModelError(f"Model endpoint returned HTTP {exc.code}") from exc
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ModelError("Invalid chat completion response") from exc
        except OSError as exc:
            if _remaining(deadline) == 0:
                raise _DeadlineExpired from exc
            if attempt >= CHAT_RETRIES:
                raise ModelError(f"Model endpoint unavailable ({type(exc).__name__})") from exc
        left = _remaining(deadline)
        if left is not None and left <= 2:
            # No backoff would fit. Preserve the transport error as unscored.
            raise ModelError("Insufficient time for a model endpoint retry")
        time.sleep(2)


def _cached_tokens(usage: dict) -> int | None:
    details = usage.get("prompt_tokens_details") or {}
    if "cached_tokens" not in details:
        return None
    try:
        return int(details["cached_tokens"])
    except (TypeError, ValueError):
        return None


def _norm_repo_path(path: str) -> str:
    text = str(path or "").replace("\\", "/")
    for marker in ("pyjobkit/", "tests/"):
        idx = text.find(marker)
        if idx >= 0:
            return text[idx:]
    return text.lstrip("./")


def _traceback_paths(text: str) -> set[str]:
    found: set[str] = set()
    for match in _PY_PATH_RE.finditer(text or ""):
        found.add(_norm_repo_path(match.group(1)))
    return found


def _looks_like_traceback(text: str) -> bool:
    return any(marker in (text or "") for marker in _TRACEBACK_MARKERS)


def _edit_miss_hint(workdir: Path, path: str, old_string: str) -> str:
    target = (workdir / path).resolve()
    if workdir.resolve() not in target.parents and target != workdir.resolve():
        return ""
    if not target.is_file():
        return ""
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        return ""
    needles = [ln.strip() for ln in (old_string or "").splitlines() if ln.strip()]
    if not needles:
        needles = [(old_string or "").strip()]
    best_idx = 0
    best_score = -1.0
    for idx, line in enumerate(lines):
        score = max(difflib.SequenceMatcher(None, needle, line.strip()).ratio() for needle in needles)
        if score > best_score:
            best_score = score
            best_idx = idx
    start = max(1, best_idx + 1 - EDIT_HINT_RADIUS)
    end = min(len(lines), best_idx + 1 + EDIT_HINT_RADIUS)
    snippet = "\n".join(f"{i}: {lines[i - 1]}" for i in range(start, end + 1))
    return (
        f"\n[edit-hint] closest match around line {best_idx + 1} "
        f"(score={best_score:.2f}); read {path} lines {start}-{end}:\n"
        f"{snippet}"
    )


def _protected_read_ids(
    tool_meta: dict,
    edited_files: set[str],
    traceback_files: set[str],
) -> set[str]:
    protected_paths = {_norm_repo_path(p) for p in (edited_files | traceback_files) if p}
    latest: dict[str, tuple[int, int, str]] = {}
    for seq, (tool_id, meta) in enumerate(tool_meta.items()):
        if meta.get("tool") != "read":
            continue
        path = _norm_repo_path(meta.get("path") or "")
        if path not in protected_paths:
            continue
        prev = latest.get(path)
        key = (int(meta.get("turn") or 0), seq, tool_id)
        if prev is None or key[:2] >= prev[:2]:
            latest[path] = key
    return {item[2] for item in latest.values()}


def _compact_messages(
    messages: list,
    current_turn: int,
    tool_meta: dict,
    protected_read_ids: set[str] | None = None,
    *,
    keep_turns: int = COMPACT_KEEP_TURNS,
) -> tuple[list, int, int]:
    """Return a copy of messages with old read/grep/bash outputs folded.

    Full tool payloads stay for the last keep_turns completed turns.
    Edit diffs are never compacted. Original messages are left unchanged.
    The latest read of a file that was edited or appeared in the last traceback
    is also kept, even if that read is older than the keep window.
    """
    keep_from = current_turn - keep_turns
    protected_read_ids = protected_read_ids or set()
    compacted = []
    raw_chars = 0
    compact_chars = 0
    for msg in messages:
        raw_chars += len(json.dumps(msg, ensure_ascii=False))
        if msg.get("role") != "tool":
            compacted.append(msg)
            compact_chars += len(json.dumps(msg, ensure_ascii=False))
            continue
        meta = tool_meta.get(msg.get("tool_call_id"))
        content = msg.get("content") or ""
        tool_id = msg.get("tool_call_id")
        keep_protected_read = (
            meta
            and meta.get("tool") == "read"
            and tool_id in protected_read_ids
        )
        if (
            meta
            and meta["tool"] in COMPACT_TOOLS
            and meta["turn"] < keep_from
            and not keep_protected_read
        ):
            folded = {
                "role": "tool",
                "tool_call_id": msg.get("tool_call_id"),
                "content": meta.get("summary") or (
                    f"[omitted earlier {meta['tool']} output "
                    f"({meta['raw_len']} chars); re-run if needed]"
                ),
            }
            compacted.append(folded)
            compact_chars += len(json.dumps(folded, ensure_ascii=False))
        else:
            compacted.append(msg)
            compact_chars += len(json.dumps(msg, ensure_ascii=False))
    return compacted, raw_chars, compact_chars


def _estimate_prompt_tokens(messages: list, previous: list, previous_tokens: int) -> int:
    """Use the server's count for an unchanged prefix, then budget new UTF-8 bytes.

    No tokenizer is assumed. Chat templates vary, so allow extra framing room.
    If compaction rewrote the prefix, include the full prompt and schemas again.
    """
    if previous_tokens > 0 and previous and messages[:len(previous)] == previous:
        added = messages[len(previous):]
        payload = added
        measured = previous_tokens
    else:
        added = messages
        payload = {"messages": messages, "tools": TOOL_SCHEMAS}
        measured = 0
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return measured + len(encoded) + 64 + 8 * len(added)


def _append_trace(trace_path: Path | None, row: dict) -> None:
    if trace_path is None:
        return
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("a", encoding="utf-8") as fout:
        fout.write(json.dumps(row, ensure_ascii=False) + "\n")


def turn_limit(max_turns: int | None, time_budget: float | None) -> int:
    if max_turns is not None:
        if max_turns < 1:
            raise ValueError("max_turns must be positive")
        return max_turns
    return 48 if time_budget is not None else 12


def run_agent(
    workdir: Path,
    task_prompt: str,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    api_key: str = "local",
    max_turns: int | None = None,
    temperature: float = 0.0,
    price_in_per_m: float = 0.0,
    price_out_per_m: float = 0.0,
    trace_path: Path | None = None,
    compact: bool = True,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    context_window: int | None = None,
    reasoning_effort: str | None = None,
    strategy: str = "classic",
    time_budget: float | None = None,
) -> dict:
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy!r}")
    if max_tokens <= 0 or (context_window is not None and context_window <= 0):
        raise ValueError("Model limits must be positive")
    if time_budget is not None and (not math.isfinite(time_budget) or time_budget <= 0):
        raise ValueError("time_budget must be finite and positive")
    max_turns = turn_limit(max_turns, time_budget)
    t0 = time.monotonic()
    deadline = None if time_budget is None else t0 + time_budget
    workdir = Path(workdir).resolve()
    state = _RunState(strategy, task_environment(workdir, api_key))
    progress = _Progress()
    if trace_path is not None:
        trace_path = Path(trace_path)
        if trace_path.exists():
            trace_path.unlink()
    messages = [
        {"role": "system", "content": state.prompt},
        {"role": "user", "content": task_prompt},
    ]
    tokens_in = 0
    tokens_out = 0
    cached_tokens_total = 0
    last_err_sig = None
    repeat_err_count = 0
    turns = 0
    final_text = ""
    anti_collapse_hits = 0
    hit_max_turns = False
    hit_time_limit = False
    # A timeout between tool calls must not charge the same response twice.
    pending_usage = {}
    hit_output_limit = False
    truncated_responses = 0
    model_calls = 0
    tool_meta = {}
    cached_tokens_present = False
    compacted_turns = 0
    edited_files: set[str] = set()
    traceback_files: set[str] = set()
    previous_messages = []
    prompt_tokens = 0

    for turn in range(1, max_turns + 1):
        if _remaining(deadline) == 0:
            hit_time_limit = True
            break
        turns = turn
        turn_t0 = time.monotonic()
        if compact:
            protected = _protected_read_ids(tool_meta, edited_files, traceback_files)
            send_messages, raw_chars, compact_chars = _compact_messages(
                messages, turn, tool_meta, protected
            )
        else:
            # Append-only history: send the original messages so prefix/KV-cache stays valid.
            send_messages = messages
            raw_chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)
            compact_chars = raw_chars
        reply_limit = max_tokens
        budget = {}
        if context_window is not None:
            estimate = _estimate_prompt_tokens(send_messages, previous_messages, prompt_tokens)
            if compact and turn >= 3 and context_window - estimate < min(256, max_tokens):
                # Under pressure keep the latest batch, edit diffs and protected reads.
                smaller, _, chars = _compact_messages(
                    messages, turn, tool_meta, protected, keep_turns=1
                )
                reduced = _estimate_prompt_tokens(smaller, previous_messages, prompt_tokens)
                if reduced < estimate:
                    send_messages, compact_chars, estimate = smaller, chars, reduced
            reply_limit = min(max_tokens, context_window - estimate)
            if reply_limit <= 0:
                raise ModelError(
                    f"Context window exhausted before turn {turn} "
                    f"(estimated input {estimate}, window {context_window})"
                )
            # A shallow copy keeps append-only history from extending the measured prefix.
            previous_messages = list(send_messages)
            budget = {"context_window": context_window, "estimated_prompt_tokens": estimate,
                      "request_max_tokens": reply_limit}
        compacted = compact_chars < raw_chars
        if compacted:
            compacted_turns += 1
        if deadline is not None:
            budget["remaining_s"] = round(_remaining(deadline), 3)
        try:
            resp = _post_chat(
                base_url, model, send_messages, temperature, api_key,
                max_tokens=reply_limit, reasoning_effort=reasoning_effort, deadline=deadline,
            )
        except _DeadlineExpired:
            hit_time_limit = True
            break
        model_calls += 1
        usage = resp.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        cached_tokens = _cached_tokens(usage)
        tokens_in += prompt_tokens
        tokens_out += completion_tokens
        if cached_tokens is not None:
            cached_tokens_present = True
            cached_tokens_total += cached_tokens

        event = {
            "turn": turn, "tool": None, "args_chars": 0, "response_chars": 0,
            "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "cached_tokens": cached_tokens, "cached_tokens_present": cached_tokens is not None,
            "anti_collapse": False, "post_edit_shell": state.post_edit_shell,
            "raw_chars": raw_chars, "compact_chars": compact_chars, "compacted": compacted,
            "latency_s": round(time.monotonic() - turn_t0, 3), **budget,
        }
        choice = resp["choices"][0]
        if _remaining(deadline) == 0:
            # A late reply may contain a write. Account for it, then discard it.
            hit_time_limit = True
            pending_usage = event
            break
        if choice.get("finish_reason") == "length":
            truncated_responses += 1
            retry = strategy == "efficient" and truncated_responses == 1 and turn < max_turns
            _append_trace(trace_path, {**event, "finish": "length", "retry": retry})
            if strategy != "efficient":
                raise ModelError(f"Model response truncated at the reply limit (max_tokens={reply_limit})")
            if not retry:
                hit_output_limit = True
                break
            if messages[-1]["role"] == "user":
                # Some chat templates require alternating roles.
                prompt = messages[-1]["content"] + "\n\n" + _LENGTH_REMINDER
                messages[-1] = {"role": "user", "content": prompt}
            else:
                messages.append({"role": "user", "content": _LENGTH_REMINDER})
            continue

        msg = choice["message"]
        messages.append(msg)
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            answer = msg.get("content") or ""
            gated = state.request_check()
            _append_trace(trace_path, {**event, "response_chars": len(answer),
                                       "finish": "gate" if gated else "stop"})
            if gated:
                messages.append({"role": "user", "content": _CHECK_REMINDER})
                continue
            final_text = answer
            break

        _validate_batch(tool_calls, tool_meta)
        state.batch_turns += int(len(tool_calls) > 1)
        # Only reuse successful lookups within this response, between writes.
        lookups = {}
        repeated = True
        for index, tc in enumerate(tool_calls):
            left = _remaining(deadline)
            if left == 0:
                hit_time_limit = True
                if index == 0:
                    pending_usage = event
                break
            fn = tc["function"]["name"]
            args, out, reused_from = state.run_tool(workdir, tc, lookups, left)
            raw_args = tc["function"]["arguments"]
            state.observe(fn, out)
            path = args.get("path") or args.get("file_path") or ""
            if fn == "edit" and isinstance(path, str) and path:
                if out.startswith("[edited "):
                    edited_files.add(_norm_repo_path(path))
                if "old_string not found" in out:
                    hint = _edit_miss_hint(workdir, path, args.get("old_string", ""))
                    if hint:
                        out += hint
            if fn == "bash":
                if _looks_like_traceback(out):
                    traceback_files = _traceback_paths(out)
                elif out.startswith("[exit=0]"):
                    traceback_files = set()
            tool_meta[tc["id"]] = {"turn": turn, "tool": fn, "raw_len": len(out),
                                   "path": "" if reused_from else path}
            guidance = ""
            stalled = False
            if strategy == "efficient":
                if not reused_from:
                    repeated &= progress.observe(turn, fn, args, out)
                    progress.remember(tool_meta, tc["id"], args, out)
                if index == len(tool_calls) - 1:
                    stalled = repeated
                    guidance = progress.finish_turn(turn, repeated, max_turns - turn)
                    if deadline is not None:
                        guidance += progress.warn_budget(max_turns - turn, _remaining(deadline), time_budget)
            anti_collapse = False

            # Анти-коллапс по повторяющейся ошибке
            if out.startswith(("[error]", "[timeout")) or (
                fn == "bash" and out.startswith("[exit=") and not out.startswith("[exit=0]")
            ):
                sig = hashlib.sha1(out[-400:].encode("utf-8", errors="replace")).hexdigest()[:12]
                if sig == last_err_sig:
                    repeat_err_count += 1
                else:
                    last_err_sig = sig
                    repeat_err_count = 1
                if repeat_err_count >= 2:
                    if not stalled:
                        out += "\n[anti-collapse] Same error again. Test a different hypothesis."
                    anti_collapse = True
                    anti_collapse_hits += 1
            else:
                last_err_sig = None
                repeat_err_count = 0

            out += guidance
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out})
            _append_trace(
                trace_path,
                {
                    **event,
                    "tool": fn,
                    "tool_call_id": tc["id"],
                    "batch_size": len(tool_calls),
                    "reused_from": reused_from,
                    "post_edit_shell": state.post_edit_shell,
                    "args_chars": len(raw_args),
                    "response_chars": len(out),
                    "raw_len": len(out),
                    # The provider reports usage once for the entire batch.
                    "prompt_tokens": prompt_tokens if index == 0 else 0,
                    "completion_tokens": completion_tokens if index == 0 else 0,
                    "cached_tokens": cached_tokens if index == 0 or cached_tokens is None else 0,
                    "anti_collapse": anti_collapse,
                    "stalled": stalled,
                    "latency_s": round(time.monotonic() - turn_t0, 3),
                    "finish": "tool_calls",
                    "args_preview": raw_args[:240],
                    "response_preview": out[:240],
                },
            )
        if hit_time_limit or _remaining(deadline) == 0:
            hit_time_limit = True
            break
    else:
        hit_max_turns = True

    if hit_time_limit:
        _append_trace(trace_path, {
            "turn": turns, "tool": None, "prompt_tokens": 0, "completion_tokens": 0,
            "cached_tokens": 0, "post_edit_shell": state.post_edit_shell,
            **pending_usage, "finish": "timeout", "remaining_s": 0,
            "latency_s": round(time.monotonic() - (turn_t0 if turns else t0), 3),
        })

    cost_usd = (tokens_in / 1e6) * price_in_per_m + (tokens_out / 1e6) * price_out_per_m
    return {
        "turns": turns,
        "strategy": strategy,
        "model_calls": model_calls,
        "truncated_responses": truncated_responses,
        "stalled_turns": progress.stalled_turns,
        "tool_calls": state.tool_calls,
        "batch_turns": state.batch_turns,
        "reused_reads": state.reused_reads,
        "pre_stop_rejections": state.pre_stop_rejections,
        "post_edit_shell": state.post_edit_shell,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cached_tokens": cached_tokens_total,
        "cached_tokens_present": cached_tokens_present,
        "compacted_turns": compacted_turns,
        "compact": compact,
        "cost_usd": round(cost_usd, 6),
        "latency_s": round(time.monotonic() - t0, 2),
        "final_text": final_text,
        "anti_collapse_hits": anti_collapse_hits,
        "hit_time_limit": hit_time_limit,
        "hit_output_limit": hit_output_limit,
        "hit_max_turns": hit_max_turns and not final_text,
    }

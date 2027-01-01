import difflib
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from tools import TOOL_SCHEMAS, dispatch_tool, task_environment

__version__ = "0.3.0"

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


class ModelError(RuntimeError):
    """The model endpoint could not provide a usable response."""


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

    def run_tool(self, workdir: Path, call: dict, lookups: dict) -> tuple[dict, str, str | None]:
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

        out = dispatch_tool(workdir, fn, args, pipefail=self.strategy != "classic", env=self.tool_env)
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
        try:
            with urllib.request.urlopen(req, timeout=CHAT_TIMEOUT_S) as resp:
                data = json.loads(resp.read())
            choice = data["choices"][0]
            if choice.get("finish_reason") == "length":
                raise ModelError(f"Model response truncated at the reply limit (max_tokens={max_tokens})")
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
            if attempt >= CHAT_RETRIES:
                raise ModelError(f"Model endpoint unavailable ({type(exc).__name__})") from exc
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
                "content": (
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


def run_agent(
    workdir: Path,
    task_prompt: str,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    api_key: str = "local",
    max_turns: int = 12,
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
) -> dict:
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy!r}")
    if max_tokens <= 0 or (context_window is not None and context_window <= 0):
        raise ValueError("Model limits must be positive")
    t0 = time.monotonic()
    workdir = Path(workdir).resolve()
    state = _RunState(strategy, task_environment(workdir, api_key))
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
    tool_meta = {}
    cached_tokens_present = False
    compacted_turns = 0
    edited_files: set[str] = set()
    traceback_files: set[str] = set()
    previous_messages = []
    prompt_tokens = 0

    for turn in range(1, max_turns + 1):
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
        resp = _post_chat(
            base_url, model, send_messages, temperature, api_key,
            max_tokens=reply_limit, reasoning_effort=reasoning_effort,
        )
        usage = resp.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        cached_tokens = _cached_tokens(usage)
        tokens_in += prompt_tokens
        tokens_out += completion_tokens
        if cached_tokens is not None:
            cached_tokens_present = True
            cached_tokens_total += cached_tokens

        msg = resp["choices"][0]["message"]
        messages.append(msg)
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            answer = msg.get("content") or ""
            gated = state.request_check()
            _append_trace(
                trace_path,
                {
                    "turn": turn,
                    "tool": None,
                    "args_chars": 0,
                    "response_chars": len(answer),
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "cached_tokens": cached_tokens,
                    "cached_tokens_present": cached_tokens is not None,
                    "anti_collapse": False,
                    "latency_s": round(time.monotonic() - turn_t0, 3),
                    "finish": "gate" if gated else "stop",
                    **budget,
                    "post_edit_shell": state.post_edit_shell,
                    "raw_chars": raw_chars,
                    "compact_chars": compact_chars,
                    "compacted": compacted,
                },
            )
            if gated:
                messages.append({"role": "user", "content": _CHECK_REMINDER})
                continue
            final_text = answer
            break

        _validate_batch(tool_calls, tool_meta)
        state.batch_turns += int(len(tool_calls) > 1)
        # Only reuse successful lookups within this response, between writes.
        lookups = {}
        for index, tc in enumerate(tool_calls):
            fn = tc["function"]["name"]
            args, out, reused_from = state.run_tool(workdir, tc, lookups)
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
                    out += (
                        "\n[anti-collapse] Same error repeated twice. "
                        "Re-read the relevant lines or change strategy instead of repeating."
                    )
                    anti_collapse = True
                    anti_collapse_hits += 1
            else:
                last_err_sig = None
                repeat_err_count = 0

            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out})
            tool_meta[tc["id"]] = {
                "turn": turn,
                "tool": fn,
                "raw_len": len(out),
                "path": "" if reused_from else path,
            }
            _append_trace(
                trace_path,
                {
                    "turn": turn,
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
                    "cached_tokens_present": cached_tokens is not None,
                    "anti_collapse": anti_collapse,
                    "latency_s": round(time.monotonic() - turn_t0, 3),
                    "finish": "tool_calls",
                    **budget,
                    "args_preview": raw_args[:240],
                    "response_preview": out[:240],
                    "raw_chars": raw_chars,
                    "compact_chars": compact_chars,
                    "compacted": compacted,
                },
            )
    else:
        hit_max_turns = True

    cost_usd = (tokens_in / 1e6) * price_in_per_m + (tokens_out / 1e6) * price_out_per_m
    return {
        "turns": turns,
        "strategy": strategy,
        "model_calls": turns,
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
        "hit_max_turns": hit_max_turns and not final_text,
    }

import hashlib
import json
import time
import urllib.request
from pathlib import Path

from tools import TOOL_SCHEMAS, dispatch_tool

SYSTEM_PROMPT = (
    "You are a minimal coding agent. Solve the task with the fewest tool calls. "
    "Use grep/read to locate code, edit to make minimal unique replacements (inspect returned diff), "
    "and bash to run targeted tests. Never guess paths. Stop and summarize once tests pass."
)

DEFAULT_MODEL = "4stm4/Muse-Glimmer-1.5-27B-Text-EN-RU-MLX-4bit"
COMPACT_KEEP_TURNS = 2
COMPACT_TOOLS = frozenset({"read", "grep", "bash"})


def _post_chat(base_url: str, model: str, messages: list, temperature: float, api_key: str) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "tools": TOOL_SCHEMAS,
        "tool_choice": "auto",
        "temperature": temperature,
        "max_tokens": 1024,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _cached_tokens(usage: dict) -> int | None:
    details = usage.get("prompt_tokens_details") or {}
    if "cached_tokens" not in details:
        return None
    try:
        return int(details["cached_tokens"])
    except (TypeError, ValueError):
        return None


def _compact_messages(messages: list, current_turn: int, tool_meta: dict) -> tuple[list, int, int]:
    """Return a copy of messages with old read/grep/bash outputs folded.

    Full tool payloads stay for the last COMPACT_KEEP_TURNS completed turns.
    Edit diffs are never compacted. Original messages are left unchanged.
    """
    keep_from = current_turn - COMPACT_KEEP_TURNS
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
        if (
            meta
            and meta["tool"] in COMPACT_TOOLS
            and meta["turn"] < keep_from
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


def _append_trace(trace_path: Path | None, row: dict) -> None:
    if trace_path is None:
        return
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("a", encoding="utf-8") as fout:
        fout.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_agent(
    workdir: Path,
    task_prompt: str,
    base_url: str = "http://192.168.88.52:8080/v1",
    model: str = DEFAULT_MODEL,
    api_key: str = "local",
    max_turns: int = 12,
    temperature: float = 0.0,
    price_in_per_m: float = 0.0,
    price_out_per_m: float = 0.0,
    trace_path: Path | None = None,
    compact: bool = True,
) -> dict:
    t0 = time.monotonic()
    workdir = Path(workdir).resolve()
    if trace_path is not None:
        trace_path = Path(trace_path)
        if trace_path.exists():
            trace_path.unlink()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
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

    for turn in range(1, max_turns + 1):
        turns = turn
        turn_t0 = time.monotonic()
        if compact:
            send_messages, raw_chars, compact_chars = _compact_messages(messages, turn, tool_meta)
        else:
            # Append-only history: send the original messages so prefix/KV-cache stays valid.
            send_messages = messages
            raw_chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)
            compact_chars = raw_chars
        compacted = compact_chars < raw_chars
        if compacted:
            compacted_turns += 1
        resp = _post_chat(base_url, model, send_messages, temperature, api_key)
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
            final_text = msg.get("content") or ""
            _append_trace(
                trace_path,
                {
                    "turn": turn,
                    "tool": None,
                    "args_chars": 0,
                    "response_chars": len(final_text),
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "cached_tokens": cached_tokens,
                    "cached_tokens_present": cached_tokens is not None,
                    "anti_collapse": False,
                    "latency_s": round(time.monotonic() - turn_t0, 3),
                    "finish": "stop",
                    "raw_chars": raw_chars,
                    "compact_chars": compact_chars,
                    "compacted": compacted,
                },
            )
            break

        for tc in tool_calls:
            fn = tc["function"]["name"]
            raw_args = tc["function"].get("arguments") or "{}"
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {}
            out = dispatch_tool(workdir, fn, args)
            anti_collapse = False

            # Анти-коллапс по повторяющейся ошибке
            if out.startswith("[error]") or "[exit=1]" in out or "[exit=2]" in out:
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
            tool_meta[tc["id"]] = {"turn": turn, "tool": fn, "raw_len": len(out)}
            _append_trace(
                trace_path,
                {
                    "turn": turn,
                    "tool": fn,
                    "args_chars": len(raw_args),
                    "response_chars": len(out),
                    "raw_len": len(out),
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "cached_tokens": cached_tokens,
                    "cached_tokens_present": cached_tokens is not None,
                    "anti_collapse": anti_collapse,
                    "latency_s": round(time.monotonic() - turn_t0, 3),
                    "finish": "tool_calls",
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

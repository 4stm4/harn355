"""Run a coding task in a working directory or share model settings with eval.py."""

import argparse
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

from harness import (
    DEFAULT_BASE_URL, DEFAULT_MAX_TOKENS, DEFAULT_MODEL, STRATEGIES, ModelError, __version__, run_agent,
    turn_limit,
)

PROFILES = {
    "v2": {
        "base_url": DEFAULT_BASE_URL,
        "model": DEFAULT_MODEL,
        "max_tokens": DEFAULT_MAX_TOKENS,
        "reasoning_effort": None,
    },
    "qwen-local": {
        "base_url": "http://127.0.0.1:11435/v1",
        "model": "qwen3.5:9b-q4_K_M",
        "max_tokens": 4096,
        "reasoning_effort": "none",
    },
}


def positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def endpoint_url(value: str) -> str:
    # This value is persisted in the evaluation config. Keep credentials out.
    try:
        url = urlsplit(value)
        # Reading .port also checks for malformed or out-of-range port numbers.
        if (url.scheme in ("http", "https") and url.hostname and url.port != 0
                and url.username is None and "?" not in value and "#" not in value
                and not any(c.isspace() for c in value)):
            return value.rstrip("/")
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("use an HTTP(S) API root without credentials, query or fragment")


def add_request_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--base-url", type=endpoint_url, help="OpenAI-compatible API root including /v1")
    auth = parser.add_mutually_exclusive_group()
    auth.add_argument("--api-key-env", metavar="NAME",
                      help="read a required bearer token from NAME (default HARN355_API_KEY or local)")
    auth.add_argument("--api-key", metavar="TOKEN",
                      help="literal token, visible in process listings. Prefer --api-key-env")
    parser.add_argument("--context-window", type=positive_int, default=os.getenv("HLB_CONTEXT_WINDOW"),
                        help="total input and reply budget in tokens (default HLB_CONTEXT_WINDOW)")
    parser.add_argument("--max-tokens", type=positive_int, default=os.getenv("HLB_MAX_OUTPUT_TOKENS"),
                        help="reply limit per call (default HLB_MAX_OUTPUT_TOKENS or profile)")
    parser.add_argument("--time-budget", type=positive_int, metavar="SECONDS",
                        help="agent time budget per attempt, excluding the external verifier")
    parser.add_argument("--max-turns", type=positive_int,
                        help="hard turn cap (default 12, or 48 with --time-budget)")


def resolve_api_key(parser: argparse.ArgumentParser, args: argparse.Namespace) -> str:
    # Keep credentials separate from agent_options, which is serialized by eval.
    if args.api_key_env is not None:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", args.api_key_env):
            parser.error("--api-key-env requires an environment variable name")
        key = os.getenv(args.api_key_env)
    elif args.api_key is not None:
        key = args.api_key
    else:
        key = os.getenv("HARN355_API_KEY", "local")
    if not key or not re.fullmatch(r"[!-~]+", key):
        parser.error("API key missing or invalid. Supply a nonempty token without whitespace.")
    return key


def add_agent_args(parser: argparse.ArgumentParser) -> None:
    add_request_args(parser)
    parser.add_argument("--version", action="version", version=f"harn355 {__version__}")
    parser.add_argument("--profile", choices=PROFILES, default="v2",
                        help="use v2 (default) or local Qwen on port 11435")
    parser.add_argument("--strategy", choices=STRATEGIES, default="classic",
                        help="classic (default), checked (post-edit reminder), or efficient "
                             "(checked plus batched lookups)")
    parser.add_argument("--model", help="override the profile's model ID")
    parser.add_argument("--reasoning-effort", help="send this reasoning_effort value to the server")
    parser.add_argument("--compact", action=argparse.BooleanOptionalAction, default=True,
                        help="compact older tool outputs (use --no-compact for append-only history)")


def agent_options(args: argparse.Namespace) -> dict:
    options = PROFILES[args.profile].copy()
    for name in options:
        value = getattr(args, name)
        if value is not None:
            options[name] = value
    if args.context_window is not None:
        options["context_window"] = args.context_window
    if args.time_budget is not None:
        options["time_budget"] = args.time_budget
    turns = turn_limit(args.max_turns, args.time_budget)
    return dict(options, max_turns=turns, compact=args.compact, strategy=args.strategy)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run one task in place. The model can edit files and execute shell commands."
    )
    add_agent_args(parser)
    parser.add_argument("--workdir", type=Path, required=True, help="disposable working directory")
    parser.add_argument("--prompt", required=True, help="task to send to the model")
    parser.add_argument("--trace", type=Path, help="write a JSONL trace to a new path")
    args = parser.parse_args()
    api_key = resolve_api_key(parser, args)
    if not args.workdir.is_dir():
        parser.error("--workdir must be an existing directory")
    if args.trace and (args.trace.exists() or args.trace.is_symlink()):
        parser.error("--trace already exists, choose a new path")
    try:
        result = run_agent(args.workdir, args.prompt, trace_path=args.trace,
                           api_key=api_key, **agent_options(args))
    except ModelError as exc:
        parser.exit(1, f"{exc}\n")
    if result.get("hit_time_limit"):
        parser.exit(124, "Agent time budget exhausted.\n")
    if result.get("hit_output_limit"):
        parser.exit(1, "Output limit reached without a complete response.\n")
    if result["hit_max_turns"]:
        parser.exit(1, "Turn limit reached without a final answer.\n")
    if args.strategy != "classic" and result["post_edit_shell"] in ("missing", "failed"):
        print("Warning: no successful final shell check after editing.", file=sys.stderr)
    print(result["final_text"])


if __name__ == "__main__":
    main()

import difflib
import os
import re
import signal
import subprocess
import tempfile
import uuid
from pathlib import Path

LOG_DIR = Path(tempfile.gettempdir()) / "harness_logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Static clip budgets: keep tool traces small without changing prompt/schema text.
CLIP_BASH = 3800
BASH_TIMEOUT = 120
CLIP_READ = 3800
CLIP_GREP = 3800
CLIP_DIFF = 4000
READ_DEFAULT_END = 120
GREP_MAX_HITS = 20
GREP_LINE_CHARS = 120
GREP_SKIP_DIRS = {"__pycache__", "node_modules", "venv", "build", "dist", "target"}
SOURCE_SUFFIXES = frozenset(
    ".py .pyi .pyx .pxd .go .rs .c .cc .cpp .h .hpp .cs .js .jsx .mjs .ts .tsx "
    ".java .kt .rb .php .sh .bash .swift .scala .lua .sql .zig .ex .exs .vue".split()
)


def _clip_output(text: str, max_chars: int = CLIP_BASH, tag: str = "bash", *,
                 original: str | None = None) -> str:
    if len(text) <= max_chars:
        return text
    log_path = LOG_DIR / f"{tag}_{uuid.uuid4().hex[:8]}.log"
    log_path.write_text(original if original is not None else text, encoding="utf-8", errors="replace")
    head = int(max_chars * 0.33)
    tail = max_chars - head
    return (
        f"{text[:head]}\n"
        f"\n... [truncated {len(text) - max_chars} chars; full log: {log_path}] ...\n\n"
        f"{text[-tail:]}"
    )


def _resolve(workdir: Path, rel_path: str) -> Path:
    p = (workdir / rel_path).resolve()
    if workdir.resolve() not in p.parents and p != workdir.resolve():
        raise ValueError(f"path escapes workdir: {rel_path}")
    return p


def task_environment(workdir: Path, api_key: str | None = None) -> dict:
    """Keep model credentials out of both tool and verifier subprocesses."""
    env = {name: value for name, value in os.environ.items()
           if name not in ("HARN355_API_KEY", "OPENAI_API_KEY")
           and (api_key == "local" or value != api_key)}
    venv_bin = workdir / ".venv" / "bin"
    if venv_bin.is_dir():
        env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"
        env["VIRTUAL_ENV"] = str(workdir / ".venv")
    return env


def _pytest_piped_head_tail(command: str) -> bool:
    if not re.search(r"\b(pytest|unittest)\b", command):
        return False
    return bool(re.search(r"\|\s*(head|tail)\b", command))


def _pipe_exit_warning(command: str) -> str:
    if not _pytest_piped_head_tail(command):
        return ""
    return (
        "\n[warn] pytest/unittest is piped to head/tail; "
        "exit code may come from head/tail rather than the test runner "
        "(pipefail is off)"
    )


_DIAGNOSTIC = re.compile(r"\b(?:\w*error|warning|fatal|failed|\w*exception|traceback)\b", re.I)


def _shell_output(data: bytes, tag: str) -> str:
    # Text-mode pipes translate standalone CR to LF, inflating progress bars.
    raw = data.decode("utf-8", errors="replace")
    text = raw.replace("\r\n", "\n")
    if "\r" in text:
        lines = []
        for line in text.split("\n"):
            if "\r" not in line:
                lines.append(line)
                continue
            frames = line.rstrip("\r").split("\r")
            lines.extend(frame for frame in frames[:-1] if _DIAGNOSTIC.search(frame))
            lines.append(frames[-1])
        text = "\n".join(lines)
    return _clip_output(text, max_chars=CLIP_BASH, tag=tag, original=raw)


def tool_bash(
    workdir: Path, command: str, timeout: float = BASH_TIMEOUT, *, pipefail: bool = False,
    env: dict | None = None,
) -> str:
    if not isinstance(command, str) or not command.strip():
        return "[error] bash requires a non-empty command"
    if timeout <= 0:
        return "[timeout after 0s]\n"
    workdir = workdir.resolve()
    warn = "" if pipefail else _pipe_exit_warning(command)
    shell = ["bash", "-o", "pipefail"] if pipefail else ["bash"]
    try:
        proc = subprocess.Popen(
            [*shell, "-c", command],
            cwd=str(workdir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=task_environment(workdir) if env is None else env,
        )
        out, _ = proc.communicate(timeout=timeout)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        try:
            # start_new_session makes the PID the process group ID. Children
            # may still hold stdout open after the shell itself has exited.
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, _ = proc.communicate()
        return f"[timeout after {timeout}s]\n{_shell_output(out, 'timeout')}{warn}"
    if rc in (139, -signal.SIGSEGV):
        warn += "\n[hint] Possible SIGSEGV. Check runtime and shared libraries before retrying."
    elif rc in (141, -signal.SIGPIPE):
        warn += "\n[hint] Possible SIGPIPE. A downstream reader such as head may have closed early."
    return f"[exit={rc}]\n{_shell_output(out, 'bash')}{warn}"


def _read_prefix(numbered: list[str], max_chars: int) -> list[str]:
    kept: list[str] = []
    size = 0
    for line in numbered:
        add = len(line) + (1 if kept else 0)
        if kept and size + add > max_chars:
            break
        if not kept and len(line) > max_chars:
            kept.append(line[:max_chars])
            break
        kept.append(line)
        size += add
    return kept


def tool_read(workdir: Path, path: str, start_line: int = 1, end_line: int = READ_DEFAULT_END) -> str:
    workdir = workdir.resolve()
    p = _resolve(workdir, path)
    if not p.is_file():
        return f"[error] file not found: {path}"
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    requested_end = int(end_line)
    s = max(1, int(start_line))
    e = min(len(lines), requested_end)
    if s > e:
        return f"[{path}:{s}-{e}/{len(lines)}]\n"
    numbered = [f"{i}: {lines[i - 1]}" for i in range(s, e + 1)]
    body = "\n".join(numbered)
    if len(body) <= CLIP_READ:
        return f"[{path}:{s}-{e}/{len(lines)}]\n{body}"
    kept = _read_prefix(numbered, CLIP_READ)
    last_line = s + len(kept) - 1
    shown = "\n".join(kept)
    return (
        f"[{path}:{s}-{last_line}/{len(lines)}]\n"
        f"{shown}\n"
        f"[truncated at line {last_line} of requested {requested_end}; "
        f"call read start_line={last_line + 1}]"
    )


def tool_edit(workdir: Path, path: str, old_string: str, new_string: str) -> str:
    workdir = workdir.resolve()
    p = _resolve(workdir, path)
    if not p.is_file():
        return f"[error] file not found: {path}"
    text = p.read_text(encoding="utf-8", errors="replace")
    count = text.count(old_string)
    if count == 0:
        return f"[error] old_string not found in {path}"
    if count > 1:
        return f"[error] old_string matched {count} times in {path}; make it unique"
    if old_string == new_string:
        return f"[error] no change in {path}: old_string and new_string are identical"
    updated = text.replace(old_string, new_string, 1)
    p.write_text(updated, encoding="utf-8")
    diff = "".join(
        difflib.unified_diff(
            text.splitlines(keepends=True),
            updated.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            n=2,
        )
    )
    return f"[edited {path}]\n{_clip_output(diff, max_chars=CLIP_DIFF, tag='diff')}"


def source_files(target: Path, *, suffixes: frozenset = SOURCE_SUFFIXES):
    """Walk source trees without following links into other checkouts."""
    for root, dirs, files in os.walk(target, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in GREP_SKIP_DIRS)
        for name in sorted(files):
            if name.startswith(".") or Path(name).suffix.lower() not in suffixes:
                continue
            file = Path(root) / name
            if file.is_symlink() or not file.is_file():
                continue
            # Bound generated files for the newly supported languages.
            try:
                if file.suffix != ".py" and file.stat().st_size > 2 * 1024 * 1024:
                    continue
            except OSError:
                continue
            yield file


def tool_grep(workdir: Path, pattern: str, path: str = ".") -> str:
    workdir = workdir.resolve()
    target = _resolve(workdir, path)
    try:
        rx = re.compile(pattern)
    except re.error as exc:
        return f"[error] invalid regex: {exc}"
    hits = []
    truncated = False
    files = [target] if target.is_file() else source_files(target)
    for f in files:
        rel = f.relative_to(workdir)
        if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
            continue
        try:
            data = f.read_bytes()
        except OSError:
            if f == target:
                raise
            continue
        if f != target and b"\0" in data:
            continue
        for i, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), 1):
            if rx.search(line):
                snippet = line.strip()
                if len(snippet) > GREP_LINE_CHARS:
                    snippet = snippet[:GREP_LINE_CHARS] + "..."
                hits.append(f"{rel}:{i}: {snippet}")
                if len(hits) >= GREP_MAX_HITS:
                    truncated = True
                    break
        if truncated:
            break
    if not hits:
        text = "[no matches]"
    else:
        text = "\n".join(hits)
        if truncated:
            text += f"\n... [hit limit {GREP_MAX_HITS}; more matches omitted]"
    return _clip_output(text, max_chars=CLIP_GREP, tag="grep")


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command in repo root.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a narrow line range around the target (start_line/end_line); avoid reading whole files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Replace unique old_string with new_string; returns unified diff.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Regex search in source files or a given file.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
                "required": ["pattern"],
            },
        },
    },
]


def dispatch_tool(
    workdir: Path, name: str, args: dict, *, pipefail: bool = False, env: dict | None = None,
    bash_timeout: float | None = None,
) -> str:
    workdir = Path(workdir).resolve()
    try:
        return _dispatch_tool(workdir, name, args, pipefail=pipefail, env=env, bash_timeout=bash_timeout)
    except Exception as exc:
        return f"[error] {type(exc).__name__}: {exc}"


def _dispatch_tool(
    workdir: Path, name: str, args: dict, *, pipefail: bool, env: dict | None,
    bash_timeout: float | None = None,
) -> str:
    if name == "bash":
        command = args.get("command") or args.get("cmd", "")
        timeout = BASH_TIMEOUT if bash_timeout is None else min(BASH_TIMEOUT, bash_timeout)
        return tool_bash(workdir, command, timeout=timeout, pipefail=pipefail, env=env)
    if name == "read":
        return tool_read(
            workdir,
            args.get("path") or args.get("file_path", ""),
            args.get("start_line", 1),
            args.get("end_line", READ_DEFAULT_END),
        )
    if name == "edit":
        return tool_edit(
            workdir,
            args.get("path") or args.get("file_path", ""),
            args.get("old_string", ""),
            args.get("new_string", ""),
        )
    if name == "grep":
        return tool_grep(workdir, args.get("pattern", ""), args.get("path", "."))
    return f"[error] unknown tool: {name}"

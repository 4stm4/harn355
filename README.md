# harn355

A small Python coding agent for OpenAI-compatible chat endpoints with native tool calls. Run a task in a working directory, or compare repeated attempts on fresh copies of a checkout.

**v0.2.0** adds a local Qwen profile, a single-task CLI, and checks for incompatible evaluation runs. See the [changelog](CHANGELOG.md).

## Quick start

The harness needs Python 3.10+ and Bash. It uses only the Python standard library. The test suite runs against scripted responses, including a loopback HTTP server, without model weights or an API key.

```bash
python3 cli.py --version
python3 -m unittest discover -v
```

### Run with local Qwen

For a dedicated [Ollama](https://ollama.com/) instance, start the server in one terminal. Skip this step if the instance is already running.

```bash
OLLAMA_HOST=127.0.0.1:11435 OLLAMA_NO_CLOUD=1 OLLAMA_CONTEXT_LENGTH=32768 ollama serve
```

In a second terminal, download the weights once and try a small task.

```bash
OLLAMA_HOST=127.0.0.1:11435 ollama pull qwen3.5:9b-q4_K_M

workdir="$(mktemp -d)"
printf 'def add(a, b):\n    return a - b\n' > "$workdir/calc.py"
python3 cli.py --profile qwen-local --workdir "$workdir" \
  --prompt 'Fix add in calc.py. Run a Python assertion to check that add(2, 3) equals 5.'
(cd "$workdir" && python3 -c 'from calc import add; assert add(2, 3) == 5')
```

**Execution boundary.** The CLI edits its working directory in place. The model can run Bash commands with your permissions. Use a disposable, isolated environment without secrets. A temporary directory alone does not isolate shell commands. The final assertion above independently checks the result.

### Profiles and options

Both `cli.py` and `eval.py` accept the same model options.

| Profile | API root | Model | Max output per call | Reasoning effort |
| --- | --- | --- | ---: | --- |
| `v2` (default) | `http://127.0.0.1:8080/v1` | `4stm4/Muse-Glimmer-1.5-27B-Text-EN-RU-MLX-4bit` | 1,024 | omitted |
| `qwen-local` | `http://127.0.0.1:11435/v1` | `qwen3.5:9b-q4_K_M` | 4,096 | `none` |

Override individual settings with `--base-url`, `--model`, `--max-tokens`, and `--reasoning-effort`. For an Ollama instance on its usual port, pass `--base-url http://127.0.0.1:11434/v1`. The server sets the context window. The output limit applies to each model reply.

The agent has four tools, `bash`, `read`, `edit`, and `grep`. It defaults to 12 model turns. Use `--max-turns` to change the budget. Both profiles compact older tool results after two turns, keeping edit diffs and the latest reads of edited files or files in the last traceback. Use `--no-compact` for append-only history and `--trace PATH` on the single-task CLI to save a new JSONL trace.

## Run an evaluation

The bundled `tasks.jsonl` targets a compatible [pyjobkit](https://github.com/4stm4/pyjobkit) checkout with its test environment in `.venv`. Each task needs a unique `id`, a `prompt`, and a shell `verify_cmd`. Optional `patches` introduce the initial defect. Only use trusted tasks.

```bash
python3 eval.py --profile qwen-local \
  --repo ./eval_src --tasks tasks.jsonl \
  --out ./eval_out --attempts 3 --max-turns 10
```

Each attempt starts from a fresh copy of the checkout. If present, the checkout's `.venv` is shared by symlink. The verifier determines success by its exit code. Avoid pipelines that hide failures.

- `run_config.json` records the version, profile, request settings, checkout path, attempt count and task file SHA-256.
- `runs.jsonl` contains one row per scored attempt. `summary.json` aggregates completed runs. Each trace lives in `traces/`. For multi-tool replies, only the first tool event carries the turn's token counts.
- A chat HTTP 429 stops evaluation immediately and leaves the interrupted attempt unscored. After the endpoint recovers, rerun the same command to skip completed attempts and restart the interrupted one.
- Choose a fresh `--out` for a different configuration, legacy output, changed checkout contents or replaced model weights. The resume check compares the recorded configuration. It cannot detect changes to files at the same checkout path or model weights under the same tag.

To prepare a SWE-bench Lite task template, run `python3 convert_swebench.py --in swebench_lite.jsonl --out tasks_swebench.jsonl --limit 20`. Prepare the corresponding checkout and test environment separately.

## Evaluation history

The [published pyjobkit smoke runs](https://huggingface.co/datasets/4stm4/harn355-eval-runs) recorded 36/36 passes for the earlier v2 profile. The [LOCAL-02 research note](docs/local-02.md) compares separate development builds, including E36+E37. **Neither experiment measures the v0.2.0 release.**

## License

[MIT](LICENSE)

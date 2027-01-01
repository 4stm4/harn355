# harn355

A small Python coding agent for OpenAI-compatible chat endpoints with native tool calls. Run a task in a working directory, or compare repeated attempts on fresh copies of a checkout.

**v0.3.0** adds two optional execution strategies and a small [local comparison](#compare-strategies-with-qwen). See the [changelog](CHANGELOG.md).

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
python3 cli.py --profile qwen-local --strategy efficient --workdir "$workdir" \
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

### Execution strategies

Select the model with `--profile` and the agent behavior with `--strategy`. Both entry points support the following strategies.

| Strategy | Behavior |
| --- | --- |
| `classic` (default) | Keeps the v0.2 prompt and accepts the first final answer. |
| `checked` | Enables Bash `pipefail` and can ask once per attempt for a check after an edit. |
| `efficient` | Adds a prompt to batch independent lookups and reuses duplicate reads and searches within a reply. |

Tools run in order. Each tool call receives a response with its own ID. Only identical successful `read` and `grep` requests can share a result. An edit, a shell command or a new turn clears that reuse window. The model decides whether to batch calls.

A successful `edit` resets `post_edit_shell` to `missing`. The latest subsequent Bash result sets it to `ok` or `failed`. A zero exit code only shows that the command succeeded. It cannot establish that tests ran. Changes made through Bash alone are outside this check. Read-only tasks need no edit.

The optional reminder uses the normal turn budget. Its trace event has `finish="gate"`. If the budget ends there, the attempted answer is discarded. If the agent finishes again without a successful command, the CLI warns on stderr. Only the external verifier scores an evaluation.

### Compare strategies with Qwen

With the same isolated Ollama setup as above, run the three strategies on a small public set of [repair tasks](fixtures/tasks.jsonl).

```bash
python3 compare_local.py --out ./eval_out/strategy-check --attempts 3
```

This runs 27 attempts in total on SQLite event history, CSV records and intervals. Each attempt starts with a fresh copy of [the broken code](fixtures/repair). The external checks and reference fixes stay outside that copy. The command writes per-strategy results under `--out` and prints a JSON comparison to stdout. Gains and losses pair the same task and attempt number with `classic`. The programs run sequentially, so cache warmup and run order can affect timing.

Use the same command to resume after a quota pause. Choose a new output directory if you change the model weights or source files. This small, public suite checks the integration. A claim about general performance needs a separate evaluation on unseen tasks.

## Run an evaluation

The bundled `tasks.jsonl` targets a compatible [pyjobkit](https://github.com/4stm4/pyjobkit) checkout with its test environment in `.venv`. Each task needs a unique `id`, a `prompt`, and a shell `verify_cmd`. Optional `patches` introduce the initial defect. Only use trusted tasks.

```bash
python3 eval.py --profile qwen-local --strategy efficient \
  --repo ./eval_src --tasks tasks.jsonl \
  --out ./eval_out --attempts 3 --max-turns 10
```

Each attempt starts from a fresh copy of the checkout. If present, the checkout's `.venv` is shared by symlink. The verifier runs with Bash `pipefail` for all strategies. Choose a command that fails when the required tests fail or do not run.

- `run_config.json` records the version, profile, strategy, request settings, checkout path, attempt count and task file SHA-256.
- `runs.jsonl` contains one row per scored attempt. `summary.json` aggregates completed runs. Each trace lives in `traces/`. For multi-tool replies, only the first tool event carries the turn's token counts.
- `model_calls` counts usable model responses, including rejected stops. `tool_calls` counts requested actions, `batch_turns` counts multi-tool replies, and `reused_reads` counts avoided read or grep executions. `pre_stop_rejections` counts gate events.
- A chat HTTP 429 or verifier timeout pauses evaluation and leaves the interrupted attempt unscored. Rerun the same command to skip completed attempts and restart the interrupted one.
- Choose a fresh `--out` for a different configuration, legacy output, changed checkout contents or replaced model weights. The resume check compares the recorded configuration. It cannot detect changes to files at the same checkout path or model weights under the same tag.

To prepare a SWE-bench Lite task template, run `python3 convert_swebench.py --in swebench_lite.jsonl --out tasks_swebench.jsonl --limit 20`. Prepare the corresponding checkout and test environment separately.

## Evaluation history

The [published pyjobkit smoke runs](https://huggingface.co/datasets/4stm4/harn355-eval-runs) recorded 36/36 passes for the earlier v2 profile. The [LOCAL-02 research note](docs/local-02.md) compares separate development builds, including E36+E37. The strategies here independently implement ideas from that report. **The historical measurements do not score v0.2.0 or v0.3.0.**

## License

[MIT](LICENSE)

# harn355

Minimal stdlib-only Python coding-agent harness. It talks to an OpenAI-compatible `/v1/chat/completions` server with native `tool_calls`.

## What is in the repo

| file | role |
|---|---|
| `tools.py` | Four tools: `bash`, `read`, `edit`, `grep`. `edit` returns a unified diff. `read` defaults to 120 lines and, when clipped, returns a contiguous prefix plus the next `start_line`. `grep` keeps at most 20 hits and 120 characters per line. Long tool output is clipped. If `pytest`/`unittest` is piped to `head` or `tail`, `bash` appends a warning that the exit code may be lost. |
| `harness.py` | Agent loop, static system prompt, anti-collapse on a repeated error signature, an edit-miss hint with nearby source lines, and compaction of older `read`/`grep`/`bash` results. The latest `read` of a file that was edited or named in the last traceback stays uncompacted. |
| `eval.py` | Copies a repo, applies per-task patches, runs the agent, and writes `runs.jsonl` / `summary.json`. |
| `convert_swebench.py` | Converts SWE-bench Lite JSONL into the `tasks.jsonl` shape (`id`, `repo`, `base_commit`, `prompt`, `verify_cmd`). |
| `tasks.jsonl` | Twelve isolated pyjobkit smoke tasks. |

Default profile is **v2**: grep/read limits plus compaction of `read`/`grep`/`bash` outputs older than the last 2 turns. Edit diffs stay in the transcript. Pass `--no-compact` to keep history append-only.

Anti-collapse: if the same tool error repeats twice, the harness appends a short instruction to re-read or change strategy.

No third-party Python packages.

```bash
python3 -m unittest test_harn355.py
```

## Run

Against a local OpenAI-compatible server, for example `mlx_lm.server` with `4stm4/Muse-Glimmer-1.5-27B-Text-EN-RU-MLX-4bit`:

```bash
python3 eval.py \
  --repo ./eval_src \
  --tasks tasks.jsonl \
  --attempts 3 \
  --max-turns 10 \
  --base-url http://192.168.88.52:8080/v1 \
  --model 4stm4/Muse-Glimmer-1.5-27B-Text-EN-RU-MLX-4bit
```

`--repo` must point at a checkout that the tasks can patch and test. The original project tree is copied per attempt; the harness does not edit the source checkout in place.

SWE-bench Lite template:

```bash
python3 convert_swebench.py --in swebench_lite.jsonl --out tasks_swebench.jsonl --limit 20
```

## Eval runs

Published traces and summaries: [https://huggingface.co/datasets/4stm4/harn355-eval-runs](https://huggingface.co/datasets/4stm4/harn355-eval-runs)

On the pyjobkit smoke set, v2 passed 36/36 with average `tokens_in` 16630.4 and average `cached_tokens` 4091.8. That profile is the default in this repository.

## License

MIT. See `LICENSE`.

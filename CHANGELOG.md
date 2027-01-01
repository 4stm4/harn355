# Changelog

## Unreleased (0.4.0.dev0)

- In `efficient`, discard a truncated reply and request one smaller action within the existing budget. Trace token usage without executing or retaining partial calls.
- Detect repeated actions with unchanged results across turns. Keep recent shell errors and file locations when compacting. Never require a speculative edit.
- Add `--time-budget` for individual tasks and evaluations. Timed runs default to 48 turns, with explicit turn caps preserved. Count time, output and turn limits separately.
- Search source trees across languages including Go and Cython. Include those files and text outputs in local patch measurements.
- Collapse terminal progress updates and show hints for possible SIGSEGV and SIGPIPE while preserving exit status.
- Use a fresh evaluation directory for this development build.

## v0.3.0 — 2027-01-01

- Configure the total context window and maximum reply with `--context-window` and `--max-tokens` or the corresponding `HLB_CONTEXT_WINDOW` and `HLB_MAX_OUTPUT_TOKENS` variables. Fit each reply to the estimated space and reject truncated completions.
- Send a bearer token with `--api-key-env NAME`, `HARN355_API_KEY` or `--api-key`. Keep credentials out of saved settings, redirect headers and tool and verifier environments.
- Select `checked` or `efficient` with `--strategy` independently of the model profile. Keep `classic` as the default until a live comparison establishes the trade-offs.
- Ask for a missing or failed post-edit shell check at most once per attempt. Record each rejected stop in the trace and count it against the model budget.
- Batch independent lookups in `efficient` when the model emits several calls. Reuse matching successful lookups only within an uninterrupted sequence of reads and searches.
- Count model responses, requested tools, batches and reused results separately. Preserve the existing per-turn token accounting.
- Enable Bash `pipefail` in the external verifier for every strategy. A verifier timeout pauses the run. Empty commands and identical replacements return a tool error. Use a new output directory after upgrading.
- Run `compare_local.py` for a paired local smoke comparison on three public repair tasks.

The implementation draws on the E36 and E37 experiment descriptions. The original source snapshots and the historical performance results belong to a separate experiment.

## v0.2.0 — 2027-01-01

- Run one task in place with `cli.py`. Both entry points support `--version` and `--profile qwen-local` for Qwen3.5-9B through Ollama.
- Configure the per-response token limit and reasoning effort. The default v2 profile omits reasoning effort for compatibility.
- Accept tool arguments as JSON strings or objects. Record usage once per model turn when several tools share a reply.
- Stop on a chat HTTP 429 without retrying or scoring the interrupted attempt. Resume completed work with the same evaluation configuration.
- Exercise the CLI and evaluator against scripted responses and a loopback HTTP server.

### Upgrading

The default v2 endpoint now uses loopback. Set `--base-url` for a remote server. The evaluator uses only the selected checkout's `.venv`. Start a new output directory when upgrading from earlier evaluations without `run_config.json`.

The [LOCAL-02 measurements](docs/local-02.md) describe separate experimental builds. This release does not ship the E36+E37 or E41 implementations.

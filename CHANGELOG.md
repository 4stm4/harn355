# Changelog

## v0.2.0 — 2027-01-01

- Run one task in place with `cli.py`. Both entry points support `--version` and `--profile qwen-local` for Qwen3.5-9B through Ollama.
- Configure the per-response token limit and reasoning effort. The default v2 profile omits reasoning effort for compatibility.
- Accept tool arguments as JSON strings or objects. Record usage once per model turn when several tools share a reply.
- Stop on a chat HTTP 429 without retrying or scoring the interrupted attempt. Resume completed work with the same evaluation configuration.
- Exercise the CLI and evaluator against scripted responses and a loopback HTTP server.

### Upgrading

The default v2 endpoint now uses loopback. Set `--base-url` for a remote server. The evaluator uses only the selected checkout's `.venv`. Start a new output directory when upgrading from earlier evaluations without `run_config.json`.

The [LOCAL-02 measurements](docs/local-02.md) describe separate experimental builds. This release does not ship the E36+E37 or E41 implementations.

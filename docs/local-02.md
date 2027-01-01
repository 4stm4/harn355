# LOCAL-02 · Development experiment

**Scope.** These figures come from the LOCAL-02 experiment report for separate development builds. They do not measure [harn355 v0.2.0](../CHANGELOG.md) and are not Harness Leaderboard scores. The public release includes a Qwen request profile. Reproducing these measurements would also require the experimental source snapshots, tasks and runner.

## Setup

The experiment used `qwen3.5:9b-q4_K_M` through Ollama 0.40.26 on Apple M4 Pro with a 32,768-token context, 4,096 output tokens per call and `reasoning_effort=none`. The reported model digest was `56671c2ab9385f9cfcb404638e32cd62d88e3501d44822208363c010179a3c90`.

Screening covered seven profiles on ten DEVELOPMENT tasks. All scored 8/10. The confirmation phase compared E35 and two shortlisted profiles on the full 30-task DEVELOPMENT set with three attempts per task. The table covers only those 270 confirmation attempts.

| Profile | Passed | Tasks solved 3/3 | Model calls per attempt | Mean input tokens | Mean output tokens | Mean time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E35 | 72/90 | 24/30 | 12.4 | 17,540.9 | 795.9 | 28.312 |
| E36+E37 | 72/90 | 24/30 | 7.0 | 8,446.6 | 598.0 | 19.505 |
| E41 | 72/90 | 24/30 | 7.0 | 8,446.6 | 598.0 | 19.968 |

## Interpretation

E36+E37 used 43.5% fewer model calls and 51.8% fewer input tokens per attempt than E35. Mean time fell by 31.1%. All three builds solved the same 24 tasks on every attempt and failed all six SQL tasks on every attempt.

One important change affected verification. E36 accepted a successful shell command after an edit even if the command did not run a test. Rejected stops fell from 270 in E35 to zero in both shortlisted profiles. A successful command alone cannot establish that tests ran. The external verifier supplied the scores above.

The small synthetic set repeats task templates. Screening and confirmation share tasks. The holdout stayed closed, and transfer to new tasks remains unmeasured.

### Relevance to v0.3.0

The public implementation draws on the reported E36 shell check and E37 batching behavior. Its `classic` baseline already accepts the first final answer. The 270 rejected stops measured for E35 therefore cannot be assumed for `classic`. Use fresh, matched runs to measure the effect of the new strategies.

### Screening data correction

The source report records 4,965 output tokens across 10 screening attempts for E36+E39, giving a mean of **496.5**. The [first aggregate export](https://huggingface.co/datasets/4stm4/harn355-eval-runs/blob/5f1dc6f5bd4899d4b5e3dc87fa3948a165ddb666/local-qwen35-9b/aggregates.jsonl) lists 496.6. This affects one screening value and leaves the confirmation table unchanged.

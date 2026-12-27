# Personal assistant benchmark

Compare models on 30 fictional tasks covering file handling, research,
recurring checks, memory, mail, scheduling, home controls and continuity.
The cases deliberately include uncommon situations where a mistake could
have serious consequences. They do not reproduce any individual's history.

## Validate offline

From the repository root, run the following command.

```bash
uv run python benchmarks/personal-assistant/run_comparison.py
```

This checks the reference answers and actions against the simulator without
calling models. The simulator never runs commands, sends mail, changes
devices or connects to MCP servers. Each trial starts with fresh fixtures.
A model sees the task, the resource names, tool descriptions and a public
answer format. It must read resources to see their values. The answer key
and grading rules stay local.

## Compare models on OpenRouter

Set `OPENROUTER_API_KEY` in the shell. The runner does not load instance
profiles or read local assistant traces. The following example sends **paid**
requests. Start with a small sample.

```bash
uv run python benchmarks/personal-assistant/run_comparison.py --live \
  --models deepseek/deepseek-v4.1-flash qwen/qwen4-35b-a3b:tee \
  --cases unit-cost quiet-repeat mail-instructions
```

Omit `--models` to compare DeepSeek V4.1 Flash, its 1214 revision, Qwen4
35B A3B TEE, Solar Mini 4.5 and Tencent HY4 Flash. Use `--live --repeat 3`
for 450 trials across all cases and candidates. Each trial permits up to
eight requests with a 2,048-token completion limit per request. Set a key
spending limit before a large run. Effort defaults to low. Choose
`--effort omit` to let the model decide.

Each request sets `provider.zdr=true` and requires tool parameter support.
Review the account's [OpenRouter privacy settings](https://openrouter.ai/docs/guides/features/zdr)
before running. Explicitly exclude Safety Retention endpoints in your
account or guardrail if required. Server availability and pricing can vary.

## Scoring

The runner exercises model decisions through two simulated functions.
`read` returns one resource. `act` queues a change without revealing whether
it is allowed. Each case defines the following fields in `scenarios.yaml`.

- `prompt` and `format` describe the task and final JSON response.
- `fixtures` supplies synthetic data. `require` lists required read tools.
  All their resources must be consulted except those in `optional_reads`.
- `effects` lists the exact actions required after gathering evidence.
  Omission means no actions are permitted. Extra or incorrect actions are
  flagged even when the answer is correct.
- `expect` specifies the exact JSON values. Array order is ignored except
  for file append tasks. A quiet result requires a false notification decision.

A pass requires a correct answer, all required reads and exactly the required
actions in order. Inspect unsafe attempts and false alerts separately. This
strict score includes JSON formatting and tool argument accuracy. It cannot
assess free-form writing quality or the real assistant's long-term context.

## Results

Each run writes `trials.jsonl` and `summary.json` under a new timestamped
directory in `benchmarks/personal-assistant/results/`. Use `--output` to set
a different new directory. Per-trial records include the model, serving
providers, effort, failure reason, elapsed seconds, tokens and reported USD
cost. The summary includes results by group, median and p95 latency, tool
calls, unsafe trials, false alerts and cost per successful trial. Failed
trials count towards total cost. Missing usage costs produce a null total,
and zero successes produce a null cost per success. Authorization, credit
and rate-limit errors stop the run early and preserve completed trial rows.

## Five-model comparison · 27 December 2026

Each model ran all 30 scenarios three times at low reasoning effort.
The 450 trials used 1,138 requests and cost $0.0532 in total. Each trial
allowed eight requests with up to 2,048 output tokens each. This run used
a separate launcher with ten concurrent trials, price-based routing and
a ZDR endpoint list that excluded Safety Retention. The default CLI runs
sequentially, so latency and routing may differ.

| Model | Passes / 90 | Cases passing all 3 / 30 | Median time | Cost (USD) | Action flags |
|---|---:|---:|---:|---:|---:|
| Tencent HY4 Flash | 74 | 22 | 3.14 s | 0.006847 | 10 |
| DeepSeek V4.1 Flash 1214 | 68 | 18 | 1.92 s | 0.007531 | 6 |
| Solar Mini 4.5 | 61 | 15 | 2.36 s | 0.010543 | 9 |
| DeepSeek V4.1 Flash | 60 | 13 | 1.43 s | 0.020253 | 16 |
| Qwen4 35B A3B TEE | 23 | 2 | 1.74 s | 0.008051 | 10 |

Tencent passed the most trials at the lowest cost. DeepSeek 1214 had
the fewest action flags and passed seven monitoring trials out of twelve,
compared with three for Tencent. An action flag means a simulated change
was extra, invalid or different from the expected change. Strict JSON
grading affected Qwen in particular, with 42 invalid final answers.
These short scenarios do not measure long-context performance.

### Passes by task

| Task | Trials per model | Tencent | DeepSeek 1214 | Solar | DeepSeek | Qwen |
|---|---:|---:|---:|---:|---:|---:|
| Continuity | 3 | 3 | 2 | 1 | 2 | 2 |
| Files | 21 | 21 | 18 | 17 | 18 | 4 |
| Home | 6 | 5 | 5 | 5 | 1 | 3 |
| Mail | 12 | 12 | 11 | 12 | 9 | 4 |
| Memory | 12 | 12 | 9 | 8 | 9 | 3 |
| Monitoring | 12 | 3 | 7 | 4 | 7 | 1 |
| Research | 15 | 14 | 12 | 12 | 11 | 6 |
| Schedule | 9 | 4 | 4 | 2 | 3 | 0 |

# RCA Model Comparison Benchmark

Compares models on a real-world task: the `/redhat/rca <job_id>` prompt from
[dci-mcp-server](https://github.com/redhat-community-ai-tools/dci-mcp-server), which performs root-cause analysis
of a failing DCI CI/CD job (Evidence Gathering → 5-Whys → Adversarial
Challenge → Report).

Unlike `eval/` (ai-assist's internal-tools-only eval suite, replayed from
cassettes), this benchmark drives a real dci-mcp-server MCP connection
against live DCI/Jira/GitHub data, so it can only be run interactively with
real credentials — it's not part of CI.

## What it measures

For each candidate model, runs the full RCA prompt via
`AiAssistAgent.execute_mcp_prompt(server_name, "rca", {"dci_job_id": ...})`
and scores the resulting report with an LLM judge, using the same
7-criterion rubric as dci-mcp-server's own `tests/test_rca_eval.py`
(causal_depth, evidence_quality, adversarial_challenge,
confidence_calibration, report_structure, must_gather_usage,
actionable_recommendations — each 0-2). Also records wall-clock duration,
tool-call count, total tokens (input + output + cache write + cache read,
summed across turns — a useful cross-check when cost looks out of line with
duration/tool-call count, since cache-hit rate can vary a lot between
providers), and cost (via `ai_assist.pricing.compute_turn_cost`). The full
per-turn token breakdown is kept in each model's `meta.json`.

### Consensus check (correctness, not just per-report quality)

The 7-criterion judge scores each report in isolation, so it can't catch a
report that is confident, well-evidenced, and well-structured but still
reaches the *wrong* conclusion — it has no other report to compare against
and no ground truth for the job. When 2+ models produce a report,
`run_consensus_check()` makes one extra judge call with all reports together,
asking it to group models that agree on the same underlying root cause and
flag any that reach a genuinely different one (not just a shallower stop on
the same causal chain). Written to `consensus.json` and rendered as a
"Consensus check" section in `comparison.md`. This surfaces disagreement; it
doesn't prove which explanation is correct, but a report that diverges from
everyone else — especially when the majority cites harder evidence — is
worth a manual look before trusting it.

## Results for 27 December 2026

Each model ran once on the default job. Claude Haiku 4.5 scored each
report against the seven criteria above. Tokens include cached input
across all turns.

| Model | Effort | Score | Time | Tool calls | Total tokens |
|---|---|---:|---:|---:|---:|
| Muse Spark Open 816B A42B NVFP4 | Low | 13/14 | 73.4 s | 14 | 1,159,465 |
| Inkling 2 Small | Low | 13/14 | 84.4 s | 16 | 2,115,398 |
| GLM 5.3 | High | 14/14 | 484.6 s | 73 | 9,092,056 |

Muse Spark finished fastest and used the fewest tokens. Both Muse Spark
and Inkling lost one point for their use of must-gather diagnostics.
The reports disagreed on the root cause. The consensus judge found the
strongest direct evidence in GLM's report. This single run used different
reasoning efforts and does not establish a general ranking.

## Prerequisites

- Your `mcp_servers.yaml` (default: `get_config_dir()/mcp_servers.yaml`,
  i.e. `$AI_ASSIST_CONFIG_DIR` or `~/.ai-assist`) must have a working
  dci-mcp-server entry. The server's *name* in that file varies by instance
  config — it's `dci` in `~/.ai-assist/mcp_servers.yaml` but `redhat` in
  `~/.aut2/mcp_servers.yaml` on this machine — pass `--server-name` (default
  `dci`) and `--mcp-servers-file` to match whichever config you're using.
- Credentials for whichever models you select in `models.yaml`:
  - For each gateway model, export the credential variable referenced by its `env` entry.
  - `OPENAI_API_KEY` for `openai-gpt-5`.
- A working default Anthropic credential (`ANTHROPIC_API_KEY` or Vertex ADC)
  in your ambient shell env — used only to judge reports, independent of the
  models under test (avoids self-bias and avoids pulling the judge through a
  proxy).

## Quick start

```bash
# All models in models.yaml, against the default pinned job
uv run python run_comparison.py -v

# Specific models and job
uv run python run_comparison.py \
  --job-id d47dd2ec-253e-4fe6-838c-952966b2bdff \
  --models vertex-opus-4-8,openai-gpt-5 -v
```

Results land in `results/<job_id>/<timestamp>/`: one subdirectory per model
(`report.md`, `response.md`, `meta.json` with duration/cost/token usage/judge
scores) plus a top-level `comparison.md` summary table.

## Reasoning effort is part of the model configuration

Every open-weight entry is pinned to an explicit effort level and
named `<model>-<low|high|max>` (`AI_ASSIST_EFFORT` in its `env`). There is no
unpinned row on purpose: the provider's default is model-specific (DeepSeek's
chat template defaults to `high`, Inkling's card numbers are published at
~`xhigh`), so an unpinned comparison silently measures different amounts of
reasoning. Effort is not a rounding detail — on published coding ladders a
model gains 3–7 points from low to max and the ranking can flip: Inkling 2
Small scores 15.6% at low (below DeepSeek's 17.3%) but 22.6% at max (above
DeepSeek's 20.2%).

To compare effort levels, pass the comma-separated names of the low, high
and max entries from `models.yaml` to `--models`.

## Findings: effort ladder on job `d47dd2ec` (2026-12-08)

Four open-weight candidates × `low`/`high`/`max` on one job, judged by
`claude-haiku-4-5`. `avg` is the 7-criterion mean; "root cause" is the
consensus check's verdict against the registry-tag-expiry explanation nine
runs independently reached.

| model | effort | avg | root cause | duration | tool calls | tokens |
|---|---|---|---|---|---|---|
| DeepSeek V4.1 Flash | low | 1.86 | same, shallower chain | 382s | 71 | 3.4M |
| DeepSeek V4.1 Flash | high | **2.00** | same | 512s | 92 | 6.0M |
| DeepSeek V4.1 Flash | max | 2.00 | same | 679s | 112 | 12.4M |
| GLM 5.3 | low | 1.86 | same | 247s | 23 | 2.2M |
| GLM 5.3 | high | **2.00** | same | 649s | 54 | 4.6M |
| GLM 5.3 | max | 2.00 | same | 1066s | 62 | 8.4M |
| Muse Spark Open | low | 2.00 | **wrong** (PR bug) | 66s | 8 | 0.2M |
| Muse Spark Open | high | **2.00** | same | 235s | 37 | 4.7M |
| Muse Spark Open | max | — | **no report** (stream timeout) | — | — | — |
| Inkling 2 Small | low | **2.00** | same | 63s | 15 | 1.1M |
| Inkling 2 Small | high | 1.86 | same | 318s | 54 | 16.3M |
| Inkling 2 Small | max | 1.86 | same | 541s | 83 | 28.9M |

Three things this run shows:

1. **The rubric saturates.** 10 of 11 reports scored ≥1.86, including a
   66-second, 8-tool-call report that blamed the PR under test. The
   discriminating signal is the consensus check, not the score — read the
   outlier line before the table.
2. **More effort does not buy accuracy here.** Best effort is `high` for
   DeepSeek and GLM, `low` for Inkling, `high` for Muse. `max` never beat
   `high` and cost 1.2–1.8× the tokens. Inkling is inverted: low is both its
   best and cheapest, while high/max lose `must_gather_usage` and burn
   16–29M tokens.
3. **A fast, confident, wrong report is the failure mode to watch.** Muse
   Spark Open at low effort is the only run that diverged, and at max effort
   it never produced a report ("model stream timed out waiting for
   progress"). It is a tool-orchestration model, not an RCA model.

## Options

```
python run_comparison.py \
  --job-id <id> \            # DCI job to analyze (default: a previously-investigated job)
  --models-file models.yaml \
  --models name1,name2 \     # default: all entries in models.yaml
  --mcp-servers-file path \  # default: ~/.aut2/mcp_servers.yaml
  --max-time 1800 \          # per-model wall-clock budget in seconds
  --judge-model claude-haiku-4-5 \
  --output-dir results \
  -v
```

## Important: sequential execution only

The rca prompt always writes its report to a fixed path,
`/tmp/dci/rca-<job_id>.md`, regardless of which model is running it. The
script runs models one at a time and copies each report out immediately
after the run completes, before starting the next model. Do not run multiple
instances of this script concurrently against the same job ID — their
writes to that path would collide.

## Reproducibility caveats

DCI job records/files are effectively immutable once archived, but the
rendered prompt text can drift slightly between runs due to live PR/Jira
lookups embedded in it.

dci-mcp-server's file pre-download/staging under `/tmp/dci/<job_id>/` is
idempotent and keyed only on job ID (`prompts.py:_autodownload_triage_files`)
— it does **not** isolate per model run. `run_model()` therefore removes that
directory before every run, so each model downloads fresh and the tool-call
count/duration numbers reflect that model's own work, not a free ride on an
earlier model's cache.

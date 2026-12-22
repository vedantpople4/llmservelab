# LLMServeLab

[![CI](https://github.com/vedantpople4/llmservelab/actions/workflows/ci.yml/badge.svg)](https://github.com/vedantpople4/llmservelab/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Runs](https://img.shields.io/badge/reportable%20runs-375-informational)
[![Paper](https://img.shields.io/badge/paper-PDF-lightgrey)](paper/main.pdf)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A research platform for measuring LLM-serving performance and testing request schedulers.

- **Question.** Can a workload-aware admission scheduler in front of vLLM reduce tail time to
  first token (TTFT) for short requests, compared with FIFO, without costing throughput?
- **Answer.** Not on the platform measured. The delay comes from long prompts prefilling inside
  vLLM, and one server flag removes most of it. An admission order then has little left to fix.
- **Platform.** One M5 MacBook Air (24 GB) running vLLM 0.31.0 through vllm-metal, serving
  `Qwen/Qwen2.5-7B-Instruct-AWQ`.
- **Paper.** [Admission Order Is Not the Lever](paper/main.pdf), 10 pages.

## Contents

- [Key results](#key-results)
- [Hypotheses](#hypotheses)
- [Requirements](#requirements)
- [Setup](#setup)
- [Running it](#running-it)
- [How it works](#how-it-works)
- [Methodology](#methodology)
- [Data and paper](#data-and-paper)
- [Project status](#project-status)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)
- [Limitations](#limitations)
- [License](#license)

## Key results

All figures are interactive P95 TTFT unless stated. Every number is rebuilt from stored runs by
`llmserve report`.

- **Head-of-line blocking is real.** Short requests wait 15.3 s in a mixed workload against
  2.7 s on their own, at equal load.
- **A server flag fixes most of it.** `--long-prefill-token-threshold 256` cut the tail by about
  10 s at ρ 0.8 and 0.95, with throughput unchanged. Long-context P95 rose by 8 to 12 s.
- **Below capacity, the gateway is the cost.** At ρ 0.95: no gateway 5.8 s, gateway FIFO 51.5 s,
  gateway SPF 28.4 s, all at equal throughput. A gateway cap of 32 or more never queues.
- **WAAS matches FIFO where the test is fair.** Across 4 workloads × 3 loads × 2 seeds, WAAS is
  within ±6% of FIFO in every cell whose paired runs had matched GPU clocks. Every 95% CI
  crosses zero.
- **Past capacity, ordering only moves the tail.** Mixed bursty load at ρ 1.2:
  - WAAS: interactive P95 205 s → 127 s, but generation-heavy P95 188 s → 315 s
  - No gateway: 87 s and 68 s, better on both
- **KV pressure dominates scheduling.** A 19.5k-token KV pool with 40% long-context requests
  causes about 240 preemptions per run and a P95 above 4 minutes under every setup.
- **The GPU clock confounds laptop benchmarks.** The fanless Air's sustained GPU clock varied
  from 649 to 1237 MHz between runs. A 90 MHz drop turned a 12 s tail into 117 s. Every apparent
  scheduler effect in the final matrix traced to a clock gap.

## Hypotheses

Each rule was fixed in `llmserve/analysis/hypotheses.py` before the runs it judges, except H6.
Seed pairing was added afterwards. If a machine check rejects one run of a WAAS and FIFO pair, its
partner is left out too.

| ID | Claim | Verdict |
|---|---|---|
| H1 | Throughput saturates with concurrency, and tail TTFT degrades only at or after saturation | Refuted, with a caveat |
| H2 | Short requests see a worse tail in a mixed workload than alone | Supported |
| H3 | At concurrency 1, TTFT is quadratic in prompt length with R² ≥ 0.95 | Supported |
| H4 | Shortest prompt first beats FIFO on the interactive tail at ρ ≥ 0.8 | Inconclusive |
| H5 | WAAS beats FIFO on the interactive tail at ≥ 95% of FIFO's throughput | Inconclusive |
| H6 | WAAS's gain grows as the KV pool shrinks | Inconclusive |

### H1: saturation and the TTFT knee

- **Claim.** Throughput saturates with concurrency, and tail TTFT degrades sharply only at or
  after that point.
- **Verdict.** Refuted, with a caveat.
- **Evidence.** The P99 TTFT knee appears at C = 2, before throughput plateaus at C = 4.
- **Caveat.** In a closed loop with fixed lengths, requests finish together and their
  replacements prefill as one batch. The knee measures that batching, not saturation.
- **Suite.** `concurrency-p128`.

### H2: head-of-line blocking

- **Claim.** In a mixed workload, short interactive requests see worse tail TTFT than the same
  requests in a homogeneous workload at equal load.
- **Verdict.** Supported.
- **Evidence.** Interactive P95 15.3 s mixed against 2.7 s homogeneous. 95% CI of the
  difference +10.4 to +13.6 s.
- **Suites.** `h2-mixed`, `h2-interactive`.

### H3: prefill cost

- **Claim.** At concurrency 1, TTFT ≈ a + b·p + c·p² in prompt length p, with R² ≥ 0.95.
- **Verdict.** Supported.
- **Evidence.** R² = 0.999. The fit is the prefill term of the cost model SJF and WAAS use.
- **Suite.** `prompt-length`.

### H4: shortest prompt first

- **Claim.** In the mixed workload at ρ ≥ 0.8, shortest prompt first gives interactive requests
  a lower P95 TTFT than FIFO.
- **Verdict.** Inconclusive.
- **Evidence** (gateway cap 16):
  - ρ 0.8: 33.3 s → 14.8 s (CI −35.6 to −4.3 s)
  - ρ 0.95: 27.1 s → 22.8 s (CI −13.1 to +1.3 s)
- **Suite.** `matrix-mixed`.

### H5: WAAS against FIFO

- **Claim.** In the mixed workload at ρ ≥ 0.85, on held-out seeds, WAAS gives interactive
  requests a lower P95 TTFT than FIFO while keeping at least 95% of FIFO's generated tok/s.
- **Verdict.** Inconclusive.
- **Evidence.**
  - ρ 0.85: +0.05 s (CI −0.97 to +1.19 s), 4 seed pairs
  - ρ 0.95: −0.49 s (CI −4.28 to +2.13 s), 5 seed pairs
  - Throughput above 99% of FIFO's
  - `paper_01`: within ±6% of FIFO in all 5 clock-matched cells, every CI across zero
- **Suites.** `eval-mixed`, `paper-01`.

### H6: WAAS under KV pressure

- **Claim.** WAAS's interactive P95 gain over FIFO grows as the KV pool shrinks, at each
  long-context share.
- **Verdict.** Inconclusive. The rule was written after the data.
- **Evidence.**
  - Pool 0.5 → 0.4 with a 25% → 40% long-context share takes P95 from 5 s to 542 s and
    preemptions from 0 to about 240 per run.
  - WAAS beats FIFO in 5 of 11 seed pairs, with no trend in pool size or share.
- **Suite.** `kv-pressure`.

## Requirements

**Software**

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/) for the environment
- macOS or Linux. Windows works through WSL.
- LaTeX (`latexmk`) only to rebuild the paper

**Hardware, by what you want to run**

| Goal | Needs | Time |
|---|---|---|
| Check the pipeline | Any computer, no GPU, no model | ~15 min |
| Compare schedulers on your own model | A laptop or desktop running Ollama, LM Studio, llama.cpp or MLX, with a 1B to 4B model and ~6 GB of free memory | ~15 min |
| The comparison on the paper's engine | An NVIDIA GPU running vLLM | ~15 min |
| Reproduce the paper | An Apple-silicon Mac (24 GB) running vllm-metal 0.31.0, on AC power | ~54 h |

## Setup

```bash
git clone https://github.com/vedantpople4/llmservelab && cd llmservelab
uv sync --extra dev --extra mock
```

Verify the install:

```bash
uv run pytest                                          # ~590 tests, about 3 minutes
uv run ruff check . && uv run mypy llmserve tests      # lint and types
```

## Running it

[Run it yourself](docs/run-it-yourself.md) has full commands for every server and explains how
to read the output.

**1. No model needed.** The whole pipeline on a built-in simulated server:

```bash
make reproduce-mock          # report and figures in results/mock/report/
```

**2. Your own model.** Start a local server, then compare gateway FIFO, gateway WAAS and no
gateway on identical requests:

```bash
OLLAMA_NUM_PARALLEL=4 ollama serve &                    # or LM Studio, llama.cpp, MLX, vLLM
ollama pull qwen2.5:1.5b
uv run llmserve try --kind ollama --endpoint http://localhost:11434/v1 --model qwen2.5:1.5b
```

- Measures your machine's capacity first, then runs each setup for 3 minutes at 90% of it.
- Prints P95 TTFT for each request type, and saves every run under `results/try/`.

**3. The paper's full run** on an Apple-silicon Mac ([Mac runbook](docs/runbooks/mac.md)):

```bash
caffeinate -is scripts/run_paper01.sh     # starts vLLM; pauses on battery or other GPU apps
make reproduce                            # builds docs/reports/ with every figure
```

**Other commands**

| Command | What it does |
|---|---|
| `llmserve benchmark <config>` | One experiment: warm-up, repetitions, parquet and metadata |
| `llmserve suite <suite> [--plan]` | A resumable sweep of experiments, or a list of points and their status |
| `llmserve report` | Rebuild the report, hypothesis verdicts and every paper figure from stored runs |
| `llmserve analyze <run>` | Summarize one run |
| `llmserve trace <run> --request <id>` | One request's timeline |
| `make paper` | Build `paper/main.pdf` |

## How it works

```
workload (seeded) → load driver (open loop) → gateway + scheduler → vLLM → per-request records → report
```

- **Frozen workloads.** Every request is drawn before any is sent, so every setup at a seed
  serves identical requests of exact length.
- **Open-loop load.** Requests arrive on a schedule, as real users do, whether or not the server
  keeps up.
- **Gateway.** An in-process admission controller with an in-flight cap. It only controls which
  waiting request enters vLLM next.
- **Schedulers.** FIFO, shortest prompt first, shortest job first, strict priority and WAAS.
  [Add your own](docs/extending.md) in about 20 lines.
- **WAAS.** Admits the smallest `arrival time + 2 × predicted service time`. No request is
  bypassed more than 32 times.
- **One clock.** All timestamps come from one monotonic clock, and every run stores its config,
  metadata and per-request parquet.

Details: [architecture](docs/architecture.md).

## Methodology

- **Load** is stated as ρ, the offered rate over the workload's measured capacity.
- **Steady window.** Statistics exclude a warm-up and a cool-down. A run with more than 1%
  failed requests is invalid.
- **Pairing.** Compared setups run back to back within each (seed, workload, ρ) block, in an
  order that alternates between blocks.
- **Statistics.** Bootstrap 95% CIs (10,000 resamples) on percentile differences, with at least
  20 requests per side.
- **Machine checks.** A run is reportable only if it ran:
  - on vllm-metal, from a clean git tree
  - on AC power, with at most 1 s of sleep
  - with at most 10% thermal drift
- **Reruns.** Runs that fail a machine check are rerun automatically.
- **Clock matching.** Pairs whose GPU clocks differ by more than 15 MHz are flagged and not
  read as scheduler effects.

Details: [benchmarking](docs/benchmarking.md).

## Data and paper

- **Paper.** [`paper/main.pdf`](paper/main.pdf), with its LaTeX source in `paper/`. Its figures
  come from [`paper/figures.yaml`](paper/figures.yaml).
- **Run summaries.** [`results/summaries/`](results/summaries/index.csv) holds the summary,
  config and metadata of all 375 reportable runs. Host names and home paths are redacted.
- **Raw runs.** A 385 MB archive on the
  [`results-2026-12-20` release](https://github.com/vedantpople4/llmservelab/releases/tag/results-2026-12-20).
  `llmserve report` builds the full report from it alone.
- **Findings write-ups.**
  - [Where the time goes](docs/findings/where-the-time-goes.md): profiling, Phase 4
  - [WAAS on a threshold server](docs/findings/waas-on-a-threshold-server.md): H5, the gateway cap, overload, H6
  - [WAAS across workloads](docs/findings/paper-01.md): the 78-point final matrix

## Project status

All eight phases are complete.

| Phase | Delivered |
|---|---|
| 0. Foundations | Data model, config schema, decision records, CI |
| 1. Serving baseline | Streaming client, token-ID prompts, environment check, smoke test |
| 2. Benchmark harness | `llmserve benchmark`: warm-up, repetitions, parquet, metadata |
| 3. Baseline characterization | Resumable suites, capacity measurement, H1 to H3 |
| 4. Profiling | powermetrics and vLLM `/metrics` sampling, phase breakdowns, `llmserve trace` |
| 5. Scheduling baselines | Gateway with in-flight cap; FIFO, SPF, SJF, priority; H4 |
| 6. WAAS | Scheduler, output-length estimators, tuning, held-out H5 |
| 7. Evaluation | Cap sweep, overload, KV pressure (H6), the 78-point `paper_01` matrix with an Azure trace |
| 8. Release | `make reproduce`, `llmserve try`, documentation, published data, the paper |

One open item: the 100-request smoke check against real vLLM has run only at 20 and 30 requests.

## Repository layout

| Path | Contents |
|---|---|
| `llmserve/config` | Experiment config schema (pydantic), loader, config hash |
| `llmserve/workload` | Arrival processes, length distributions, token-ID prompt builder, traces |
| `llmserve/client` | Streaming client, SSE parser, per-backend capabilities |
| `llmserve/gateway` | Admission controller and output-length estimators |
| `llmserve/scheduler` | `Scheduler` interface: FIFO, SPF, SJF, priority, WAAS |
| `llmserve/metrics` | Request records, latency metrics, GPU, server and power samplers |
| `llmserve/runner` | Experiment and suite runners, environment check, machine checks |
| `llmserve/analysis` | Statistics, hypothesis verdicts, figures, the report |
| `llmserve/mock` | Simulated OpenAI-compatible server for tests and the CPU reproduction |
| `configs/` | Experiment configs, suites, workloads, cost models, traces |
| `experiments/` | The paper's suites and their CPU mock copies |
| `paper/` | LaTeX source, figures, `figures.yaml`, built PDF |
| `scripts/` | Suite generator, unattended Mac runner, trace cutter, results publisher |
| `results/summaries/` | Committed summaries of the reportable runs (raw output is git-ignored) |
| `docs/` | Guides, findings, runbooks, decision records |

## Documentation

| Document | Read it for |
|---|---|
| [Run it yourself](docs/run-it-yourself.md) | Running the comparison on your own machine |
| [Architecture](docs/architecture.md) | Components, interfaces and the request path |
| [Benchmarking](docs/benchmarking.md) | Methodology and what makes two numbers comparable |
| [Extending](docs/extending.md) | Adding a scheduler, workload or experiment |
| [Decision records](docs/adr/) | Why the design is the way it is (ADR-0001 to 0014) |
| [Mac runbook](docs/runbooks/mac.md) | Installing and running vllm-metal |
| [Implementation plan](docs/IMPLEMENTATION_PLAN.md) | The original phase-by-phase plan |

## Limitations

- **One machine and one model.** Transfer to datacenter GPUs is untested.
- **Workloads.** Synthetic request classes plus two windows of one public trace (Azure LLM
  inference 2023).
- **Admission order only.** The gateway controls which request enters vLLM, not batch
  composition or prefill interleaving.
- **Output-length estimates.** WAAS was evaluated with a per-class median prior. The estimator
  ablation was not run.
- **Seeds.** Two seeds per matrix cell, and 5 of 12 headline cells clock-matched. The
  mixed-bursty result is unresolved.
- **Local servers.** Results from Ollama, LM Studio, llama.cpp and MLX are development results.
  Those servers can't force exact output lengths.

## License

[MIT](LICENSE). The Azure LLM inference trace windows in `configs/traces/` are from the
[Azure Public Dataset](https://github.com/Azure/AzurePublicDataset) under CC BY 4.0, with
attribution in each file's header.

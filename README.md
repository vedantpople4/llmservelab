# LLMServeLab

A research platform for studying LLM-serving performance and request scheduling.

**Research question:** Can a workload-aware scheduling policy improve tail latency and serving
efficiency compared with FIFO under heterogeneous LLM workloads, on one Apple-silicon machine
serving a 7B model through vLLM (ADR-0013)?

**Why:** Production inference creates tradeoffs between latency, throughput, memory, and scheduling
that model-quality work doesn't cover.

## Try it on your machine

```bash
git clone https://github.com/vedantpople4/llmservelab && cd llmservelab
uv sync --extra dev --extra mock
make reproduce-mock                       # no model needed: the whole pipeline in ~15 min
```

With a local model, start Ollama, LM Studio, llama.cpp or MLX and compare FIFO, WAAS and no
gateway on it in about 15 minutes:

```bash
ollama pull qwen2.5:1.5b && OLLAMA_NUM_PARALLEL=4 ollama serve      # in another terminal
uv run llmserve try --kind ollama --endpoint http://localhost:11434/v1 --model qwen2.5:1.5b
```

[Run it yourself](docs/run-it-yourself.md) covers every server, NVIDIA GPUs with vLLM, and how
to read the result.

## Findings so far

Measured on the M5 MacBook Air with vllm-metal 0.31.0 and Qwen2.5-7B-Instruct-AWQ. Every number
comes from stored runs through `llmserve report` or `llmserve.analysis`. Write-ups:
[where the time goes](docs/findings/where-the-time-goes.md) (Phase 4),
[WAAS on a threshold server](docs/findings/waas-on-a-threshold-server.md) (Phases 6 and 7) and
[WAAS across workloads](docs/findings/paper-01.md) (the Phase 7 `paper_01` matrix).
The paper, [Admission Order Is Not the Lever](paper/main.pdf), collects them (LaTeX source in
`paper/`, built with `make paper`).
The summaries, configs and redacted metadata of all 375 reportable runs are committed under
[`results/summaries/`](results/summaries/index.csv). The raw runs are on the
`results-2026-12-20` GitHub release, and `scripts/publish_results.py` rebuilds both.

**Short answer to the research question: not on this platform.** The interactive tail in a mixed
workload comes mostly from long prompts prefilling inside vLLM, not from the order requests are
admitted. Setting vLLM's `--long-prefill-token-threshold 256` removes most of it. On that
server, sending requests straight to vLLM with no gateway beats every gateway ordering tried
below capacity, including WAAS. Past capacity (ρ 1.2), WAAS shortens the interactive tail only
by making generation-heavy requests wait far longer. Under KV pressure the tail grows by two
orders of magnitude, and WAAS still gains nothing. Across four workloads and a public trace
(`paper_01`), WAAS stays within ±6% of FIFO wherever the GPU clocks match.

| Hypothesis | Verdict | Evidence |
|---|---|---|
| H1: throughput plateaus and P99 TTFT knees with concurrency | Refuted, with a caveat | The P99 knee at C = 2 comes before the plateau at C = 4, but closed-loop cohorts batch their prefills, so the knee is not saturation |
| H2: short requests see a worse tail in a mixed workload | Supported | Interactive P95 TTFT 15.3 s mixed against 2.7 s homogeneous at equal load (diff CI +10.4 to +13.6 s) |
| H3: prefill time fits prompt length | Supported | R² 0.999 |
| H4: shortest prompt first beats FIFO on the interactive tail at ρ ≥ 0.8 | Inconclusive | Gateway cap 16: ρ 0.8 33.3 s to 14.8 s (CI −35.6 to −4.3 s); ρ 0.95 27.1 s to 22.8 s (CI −13.1 to +1.3 s) |
| H5: WAAS beats FIFO on interactive P95 TTFT at no throughput cost | Inconclusive | Held-out seeds, threshold server: +0.37 s at ρ 0.85, −0.49 s at ρ 0.95 (CI −4.28 to +2.13 s), throughput within 1%. `paper_01`: within ±6% of FIFO in all 5 clock-matched (workload, ρ) cells, every CI across zero |
| H6: WAAS gain grows with KV pressure and long-context share | Inconclusive (rule written after the data) | Shrinking the KV pool from 0.5 to 0.4 and raising the long share from 25% to 40% takes interactive P95 from 5 s to 606 s and preemptions from 0 to 250 per run, but WAAS beats FIFO in only 5 of 12 cells, with no trend |

Key measurements behind the short answer, interactive P95 TTFT:

- **Server threshold.** At matched GPU clocks, threshold 256 cut FIFO's interactive P95 by
  about 10 s at ρ 0.8 and 0.95. Long-context P95 rose by 8 to 12 s, and throughput held.
- **No gateway against a capped gateway** (threshold server, ρ 0.95): 5.8 s with no gateway
  against 51.5 s for gateway FIFO and 28.4 s for gateway SPF at in-flight cap 16, at equal
  throughput. vLLM's own priority scheduling adds nothing over FCFS.
- **The cap is the cost.** At ρ 0.95 a gateway cap of 32 or more never fills, so ordering has no
  queue to act on. Cap 16 is the only cap that queues, and it alone produces the long tail.
- **Overload** (ρ 1.2, one clock-matched seed): WAAS 23.5 s against 39.4 s for FIFO and 38.7 s
  with no gateway, at equal throughput. Its generation-heavy P95 rose to 155 s, against 38 s
  and 18 s.
- **KV pressure** (ρ 0.95, H6): shrinking the KV pool to 19.5k tokens with 40% long-context
  requests drives 250 preemptions per run and an interactive P95 above 4 minutes under every
  setup. WAAS is below FIFO in 5 of 12 cells, above in 7.
- **Four workloads and a trace** (`paper_01`, ρ 0.5 to 1.2, two seeds): below capacity WAAS,
  FIFO and no gateway are within 0.5 s of each other at matched clocks. Under bursty overload
  WAAS cuts interactive P95 from 205 s to 127 s while generation-heavy P95 rises from 188 s to
  315 s, and no gateway beats both at 87 s and 68 s. On the bursty trace window the gateway
  cuts every class's tail by 40% to 50% against no gateway (one seed).
- **GPU clock confound.** The fanless Air's sustained GPU clock varies about 650 to 1240 MHz between
  runs, which alone moves interactive P95 several-fold at high load. Comparisons above pair runs
  back to back and report clocks.

## Status

- **Phase 0 (foundations):** data model, config schema, ADRs and CI are in place.
- **Phase 1 (serving baseline):** the streaming client, token-ID prompt builder, env check and
  smoke check are built and pass against the in-package mock backend — 100 sequential requests,
  0 failures, 0 usage mismatches. Against real vLLM (vllm-metal on the Mac) only 20- and
  30-request checks have run so far; the 100-request check is still to do.
- **Phase 2 (benchmark harness):** done. `llmserve benchmark <config>` runs warm-up, N
  repetitions, parquet output, per-rep and cross-rep summaries and full metadata against the
  mock or vllm-metal on the Mac. Known gaps carried into Phase 3 are listed in the
  implementation plan.
- **Phase 3 (baseline characterization):** done. `llmserve suite` runs the resumable sweeps in
  `configs/suites/`, and `llmserve report` builds the Baseline Performance Report (H1–H3
  verdicts, capacity, cost model) from them. Measured capacity is 0.4 req/s for 128/128 and
  interactive, 0.2 req/s for the mixed workload. Run order: [Phase 3 runbook](docs/runbooks/phase3.md).
- **Phase 4 (profiling):** done. powermetrics and vLLM `/metrics` sampling, per-request phase
  breakdowns and `llmserve trace`. Decode is 79% to 98% of end-to-end time, and in the mixed
  workload long-context prefills stall running requests for up to 5.6 s per step.
- **Phase 5 (scheduling baselines):** done. A gateway with an in-flight cap and FIFO, SPF, SJF
  and Priority schedulers. Greedy orders starve generation-heavy requests at ρ 0.95.
- **Phase 6 (WAAS):** done. Age-weighted cost order with a bypass bound
  ([ADR-0014](docs/adr/0014-waas-design-from-phase-5.md)), output estimators, the server
  threshold sweep, tuning (cost_weight 2, max_bypass 32) and the held-out H5 evaluation.
- **Phase 7 (evaluation):** done. The gateway against no-gateway cross-check, the in-flight
  cap sweep, the overload suite, the regression baseline, H6 (`kv-pressure`), the 78-point
  `paper_01` matrix with an Azure trace replay, and `paper/figures.yaml`, from which
  `llmserve report` builds every paper figure.
- **Phase 8 (report and release):** done. `make reproduce` and `make reproduce-mock`, the
  architecture, benchmarking and extending docs, published results and the paper. Plan and
  departures: [Phase 8 runbook](docs/runbooks/phase8.md).

Measurement platform: an M5 MacBook Air running vLLM 0.31.0 through vllm-metal, serving
`Qwen2.5-7B-Instruct-AWQ` (ADR-0013, [runbook](docs/runbooks/mac.md)). The earlier free-T4 route
(ADR-0011, Kaggle and Colab) is superseded and kept only as unused code.

See [docs/PLAN.md](docs/PLAN.md) and the detailed [implementation plan](docs/IMPLEMENTATION_PLAN.md).

## Setup

```bash
uv sync --extra dev --extra mock
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run mypy llmserve tests
uv run llmserve validate $(find configs -name '*.yaml' -not -path 'configs/workloads/*')
```

### Reproduce the paper

```bash
make reproduce-mock   # CPU only, about 15 minutes: the whole pipeline on the mock server
make reproduce        # the Mac: needs vLLM serving as docs/runbooks/mac.md says, about 54 hours
```

`make reproduce-mock` starts the in-package mock server, runs small copies of the paper suites
(`experiments/mock/`) and writes the report and figures to `results/mock/report/`, under a
development-results banner because its numbers say nothing about vLLM. `make reproduce` runs
`experiments/paper_01.yaml` and `paper_01_trace.yaml` into `results/` and builds
`docs/reports/`. Both resume, so rerunning skips finished points. For an unattended Mac run,
`scripts/run_paper01.sh` starts vLLM and waits out power loss and other GPU apps; run
`make reproduce` afterwards to build the report.

### Phase 1 exit check (no GPU needed)

```bash
uv run python -m llmserve.mock --port 8001      # shell 1: mock OpenAI-compatible server
uv run python scripts/smoke.py configs/dev/smoke_mock.yaml   # shell 2: 100 sequential requests
```

Exit code 0 means every request ended `ok` (no timeout, HTTP error, connection error or usage
mismatch). Against vLLM on the Mac, start the server per [the Mac runbook](docs/runbooks/mac.md)
and run the same script on `configs/baseline/e01.yaml`.

## Layout

Start with [architecture](docs/architecture.md) for how the pieces fit,
[benchmarking](docs/benchmarking.md) for the methodology and what makes two numbers comparable,
and [extending](docs/extending.md) to add a scheduler, workload or experiment.

| Path | Contents |
|---|---|
| `llmserve/config` | Experiment config schema (pydantic), loader, config hash |
| `llmserve/workload` | Request specs, length distributions, prompt builder (exact token counts) |
| `llmserve/client` | SSE parser, streaming client (one request → `RequestRecord`), backend capabilities, API-key auth |
| `llmserve/mock` | Mock delay model + OpenAI-compatible SSE server for laptop development (ADR-009) |
| `llmserve/scheduler` | `Scheduler` interface plus FIFO, SPF, SJF, priority, WAAS |
| `llmserve/metrics` | TTFT/TPOT/ITL, records, GPU (NVML), server (vLLM `/metrics`) |
| `llmserve/runner` | Clock, env check, experiment runner: config → warm-up → run → store |
| `llmserve/analysis` | Aggregation, statistics, hypothesis verdicts, plots, the report and the paper's figures |
| `configs/` | Committed experiment configs and suites |
| `experiments/` | The paper's suites (`paper_01`, its trace replay) and their CPU mock copies |
| `paper/` | `figures.yaml`: every paper figure, the suite it comes from, its metric and plot |
| `docker/` | vLLM compose file (pinned image, §6 flags) — GPU host only |
| `docs/runbooks/` | [Mac](docs/runbooks/mac.md) (the measurement platform, ADR-0013); [Phase 3](docs/runbooks/phase3.md) run order; Kaggle and Colab (superseded T4 routes, ADR-0011) |
| `scripts/` | `smoke.py` (Phase 1 exit check), `matrix_suites.py` (generates the suites), `run_paper01.sh` (the unattended Mac run), `azure_trace.py` |
| `results/` | Raw run output (git-ignored) |
| `docs/adr/` | Architecture decision records |

# Architecture

LLMServeLab drives an OpenAI-compatible LLM server with a frozen workload, optionally through an
admission-control gateway, records every request, and turns stored runs into reports. Everything
runs in one Python process except the server under test. This page names the components, the
data that passes between them, and the files a run leaves behind.

```
config YAML ──► config.schema ──► workload.generator ──► runner.run (load driver)
                                                    │
                                   gateway.core ◄───┤ gateway.enabled
                                   (scheduler)      │
                                        └──────────►└──► client.openai_stream ──► server under test
                                                                     │
                       runner.storage ◄── metrics.records ◄──────────┘
                             │
                 results/<experiment>/<run_id>/ ──► analysis.runs ──► analysis.report ──► docs/reports/
```

## Components

| Package | Owns | Key interface |
|---|---|---|
| `config` | The pydantic schema of an experiment (ADR-0008) and YAML loading with `$ref`s | `load_config(path) -> ExperimentConfig`; `ExperimentConfig.canonical()` and its hash |
| `workload` | Arrival processes, length distributions, token-ID prompts and trace files | `generator.materialize(cfg, rep=...)` |
| `runner.run` | The load driver: closed loop (fixed concurrency) or open loop (scheduled arrivals) | `run.drive(...)`, which returns one `RequestRecord` per request |
| `gateway` | In-process admission control under `max_in_flight` (ADR-0001, ADR-0002) and output-length estimators | `gateway.core.Gateway.submit(spec, arrival_ns)`; `gateway.estimators.create(name, prior)` |
| `scheduler` | The policies the gateway asks which waiting request to admit next | `Scheduler.select_next(waiting, state) -> Request \| None` |
| `client` | One streaming request and its timestamps; no retries | `openai_stream.stream_completion(...)` |
| `metrics` | Request records, latency metrics, and the GPU, server and power samplers | `records.RequestRecord`; `latency.ttft(r)`, `latency.tpot(r)` |
| `runner.experiment` | One config to one run directory: git gate, warm-up, thermal probe, reps, metadata | `run_experiment(cfg, out_root=...)` |
| `runner.suite` | Many configs that differ along one axis, resumable by config hash | `load_suite`, `plan_suite`, `run_suite` |
| `analysis` | Reading runs back, statistics, hypothesis verdicts, figures, the report | `Run`, `load_suite_runs`, `build_report` |
| `mock` | An OpenAI-compatible simulator with a continuous-batching engine, for tests and the CPU reproduce | `python -m llmserve.mock --engine cb` |

The CLI (`llmserve validate | generate-workload | benchmark | suite | regress | analyze | trace |
report`) is a thin layer over these.

## The request path

1. **Materialize.** `workload.generator` draws every request of a repetition before any is
   sent (ADR-0004): arrival offsets, class, prompt and output lengths, and prompt token IDs,
   each from its own child of `SeedSequence(seed, spawn_key=(rep,))`. A trace file instead
   supplies offsets and lengths.
2. **Drive.** The open-loop driver sleeps until each request's scheduled offset and fires it
   without waiting, so arrivals pace the run, not the server. `t_arrival` is the scheduled
   time, so TTFT includes any client lateness, which `client_lag_ns` records separately.
3. **Admit.** With `gateway.enabled`, the request joins the gateway's queue. The dispatch loop
   wakes on enqueue, on completion and on a 5 ms timer, and admits through the scheduler while
   fewer than `max_in_flight` requests are in flight. The record keeps the decision's context:
   scheduler name, score, queue depth, in-flight count and bypass count.
4. **Send.** `client.openai_stream` streams one completion. `t_first_token` is the first chunk
   that carries a token. Token counts come from the server's `usage`, and a length mismatch is
   a failure status, not a success.
5. **Record.** Every timestamp is integer nanoseconds on one monotonic `RunClock` for the whole
   process (ADR-0006), so warm-up, probes and every rep share a time base.

## What a run leaves

```
results/<experiment>/<run_id>/          run_id = <utc-ts>-<config_hash8>-<git_sha7>
  config.resolved.yaml  metadata.json  workload.parquet  summary.json
  rep-00/ workload.parquet requests.parquet chunks.parquet summary.json
         gpu.parquet server.parquet power.parquet events.jsonl
```

`metadata.json` holds what a reader needs to trust or reject the run: server version and launch
flags, git commit and dirtiness, thermal probes, power source, sleep time and the clock anchor.
A suite writes `results/_suites/<suite>.json`, the manifest that maps each point to its run.

## From runs to the report

`analysis.runs.Run` reads a run directory back and applies the same steady window the runner
summarized, so "measured" has one definition. `Run.reportable` decides whether a run may appear
in a report (see [benchmarking](benchmarking.md)). `analysis.report.build_report` reads suite
manifests only, computes the H1 to H6 verdicts, writes `baseline.md` and its figures, and draws
every figure `paper/figures.yaml` lists through `analysis.paper`. The same inputs give
byte-identical output.

## Where the decisions are recorded

`docs/adr/` holds the decisions behind this shape. The ones a reader meets first are the
in-process gateway that controls admission only (ADR-0001, ADR-0002), closed and open loop load
(ADR-0003), frozen workloads (ADR-0004), token-ID prompts (ADR-0005), one monotonic clock
(ADR-0006) and the M5 MacBook as the measurement platform (ADR-0013).

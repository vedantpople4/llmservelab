# Extending LLMServeLab

## Add a scheduler in about 20 lines

A scheduler answers one question: of the requests waiting at the gateway, which one is admitted
next? The gateway asks whenever a slot frees under `max_in_flight`. It never reorders requests
already inside vLLM, because the study controls admission order only (ADR-0001).

### 1. Write the policy

Most policies rank each request by a number that doesn't change while it waits. Subclass
`StaticKeyScheduler` and return that number from `key`. The smallest key is admitted first. Ties
go to the earlier arrival, then the smaller request id, so the choice never depends on queue
order. The key is computed once per request, which keeps a decision under the 100 µs budget
at a queue depth of 1,000.

This example admits the request whose TTFT deadline expires first. Save it as
`llmserve/scheduler/edf.py`:

```python
"""Earliest deadline first: admit the request whose TTFT SLO expires first."""

from __future__ import annotations

from llmserve.scheduler.base import Request, StaticKeyScheduler


class EarliestDeadlineFirst(StaticKeyScheduler):
    name = "edf"

    def __init__(self, default_slo_ms: float = 5000.0) -> None:
        super().__init__()
        self.default_slo_ms = default_slo_ms

    def key(self, r: Request) -> float:
        slo_ms = r.slo_ttft_ms if r.slo_ttft_ms is not None else self.default_slo_ms
        return r.arrival_time + slo_ms / 1000
```

A `Request` carries what a scheduler may use: arrival time, prompt tokens, the output estimate
`output_tokens_est`, priority, class and SLOs. `max_output_tokens` is the true output length,
because outputs are forced, so a policy must not read it. Use `output_tokens_est`, which the
configured estimator fills (`oracle`, `none`, `class_prior` or `online`).

A policy whose ranking changes as requests wait, like WAAS's age term, implements
`select_next(waiting, state)` directly. `state` gives the clock, queue depth, in-flight count and
KV utilization. Returning `None` holds admission. The gateway retries on a 5 ms timer.

### 2. Register it

Add the class to the tuple in `llmserve/scheduler/registry.py`:

```python
for cls in (FIFOScheduler, ShortestPromptFirst, ShortestJobFirst, PriorityScheduler, WAAS,
            EarliestDeadlineFirst)
```

Config validation now accepts `edf`, and checks its params against `__init__`'s signature
without building the scheduler.

### 3. Run it

Point any experiment's gateway at it:

```yaml
gateway:
  enabled: true
  max_in_flight: 16
  scheduler: {name: edf, params: {default_slo_ms: 3000}}
```

Try it on the mock server first. No GPU is needed:

```bash
uv run python -m llmserve.mock --engine cb --port 8001     # shell 1
uv run llmserve benchmark configs/dev/bursty_mock.yaml     # shell 2, after setting the scheduler
```

The run directory's `requests.parquet` records each decision's `sched_name`, `sched_score` (the
key) and `queue_depth_at_dispatch`. Use `llmserve analyze <run_dir>` to see the summary.

### 4. Test it

Schedulers are pure functions of the waiting list, so a test needs no server. See
`tests/test_scheduler.py` for the invariants every policy keeps, such as returning a member of
`waiting` and ignoring its order. `tests/test_extending.py` runs the example above.

## Add a workload

A workload is a list of classes, each with a weight, priority, SLOs, and a prompt and output
length distribution (`fixed`, `uniform`, `choice`, `lognormal`, `empirical`). Copy
`configs/workloads/mixed.yaml`, change the classes, and reference it from an experiment with
`workload: {$ref: ...}`. To replay a trace instead, write a CSV with
`offset_s,prompt_tokens,output_tokens` and set both `workload.trace` and a `replay` arrival to
it. `scripts/azure_trace.py` shows how the Azure windows were cut.

## Add an experiment matrix

Suites are generated, not hand-written. Add a function to `scripts/matrix_suites.py` that returns
the suite's dict, write it out in `main`, and run the script. Points that share a block, meaning
the setups you will compare, should run back to back in an order that alternates between blocks
([benchmarking](benchmarking.md)). Then add a figure entry to `paper/figures.yaml` if the result
belongs in the paper.

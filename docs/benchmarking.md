# Benchmarking methodology

This is how LLMServeLab measures, and what a reader has to assume for two numbers to be
comparable. The rules were fixed before the data they judge, except where a section says it was
amended. The code that enforces each rule is named next to it.

## The platform

Every reported number comes from one machine: an M5 MacBook Air (fanless, 24 GB) running
vllm-metal 0.31.0 and serving `Qwen/Qwen2.5-7B-Instruct-AWQ` at a pinned revision (ADR-0013,
[the Mac runbook](runbooks/mac.md)). The server runs with prefix caching off (ADR-0005), so a
repeated prompt cannot look fast, and with its launch flags recorded in each run's metadata. The
paper's runs use `--long-prefill-token-threshold 256 --gpu-memory-utilization 0.5`, a 52,784
token KV cache.

## Workloads

- **Frozen.** A repetition's requests are drawn in full before any is sent, from
  `SeedSequence(seed, spawn_key=(rep,))` with separate child streams for arrivals, classes,
  prompt lengths, output lengths and prompt content (ADR-0004). Two setups at one seed see
  identical requests.
- **Exact lengths.** Prompts are token IDs (ADR-0005), and output length is forced. A request
  whose `usage` disagrees with its requested length is a failure, not a success.
- **Classes.** interactive (128 to 512 prompt tokens, 128 output), long_context (2,048,
  4,096 or 8,192 prompt tokens, 128 output) and generation_heavy (256 prompt tokens, 512 or
  1,024 output), mixed by weight. A trace replay takes its lengths
  and arrival offsets from the file, and labels classes by thresholds.

## Load and ρ

Open loop (ADR-0003): the driver fires each request at its scheduled time whether or not
earlier ones finished, so the arrival process sets the load. ρ is the offered rate over the
workload's **capacity**, the highest rate the Mac sustains, measured per workload
(`analysis.capacity`). A rate is sustained when, as across-rep means:

1. the completion ratio (completions over realized arrivals in the steady window) is at least
   0.95, and
2. queueing is bounded: median slowdown of the last third of the window is at most twice the
   first third's, where slowdown is TTFT over the unloaded TTFT the prefill fit predicts.

The slowdown form was amended in October 2026. Raw TTFT moved with whether one 8k-token prompt
landed in a third.

## The steady window

Statistics use only requests scheduled to arrive in `[warmup_s, duration_s − cooldown_s)`
(`analysis.aggregate`). Every request is still sent, so the server stays loaded through the trim.
Throughput counts completions inside the window over its length. Failures are never dropped. A
summary with more than 1% failed requests is marked invalid.

## Replication and comparison

- **The unit is a run** (ADR-0007): one config, one seed, its repetitions. The paper's matrix
  uses one repetition per run and two seeds per cell.
- **Pairing.** The setups being compared run back to back within a (seed, workload, ρ) block,
  in an order that alternates between blocks, so slow drift falls evenly on each.
- **Statistics.** Percentile differences get a bootstrap 95% CI (10,000 resamples, fixed seed,
  `analysis.stats`). A comparison needs at least 20 requests per side, and a
  seed counts only if both of its runs are reportable (`policies.complete_pairs`).
- **Clock matching.** A pair whose GPU clocks differ by more than 15 MHz is not compared like
  for like. Tables mark it, and the headline figure draws it hollow (see below).

## Machine checks

A run may appear in a report only if every check passes (`analysis.runs.Run.reportable`):

| Check | Rule | Why |
|---|---|---|
| Backend | `server.kind` is `vllm-metal` | Mock and development backends say nothing about vLLM |
| Clean tree | git tree clean at run start | The commit must describe the code that ran |
| Valid | at most 1% failed requests | A failing server is not a slow server |
| Thermal drift | probe TPOT P50 after the run within 10% of before | Heat changed the machine under the run |
| Sleep | the Mac slept at most 1 s | A sleeping Mac stalls the clock and the requests |
| Power | AC power throughout | Battery lowers the GPU clock |

The last three are machine checks. A suite reruns a point that fails one instead of skipping it.
The thermal probe is a fixed batch of 16 requests (128-token prompts, 32 output tokens) run
before the first rep and after the last. The "before" probe repeats until the Mac reads cool.

Practice outside the code:

- Run long jobs under `caffeinate -is`, on AC, with the lid open.
- Quit LM Studio, Hermes, Unsloth and any other GPU app. They crash vLLM's Metal allocator or
  steal its clock.
- Wait 10 minutes between points. `scripts/run_paper01.sh` does all of this and resumes after
  an interruption.

## The GPU clock confound

The fanless Air's sustained GPU clock varies from about 650 to 1240 MHz between runs, and
macOS offers no way to pin it. At ρ 1.2 a 90 MHz drop turned a 12 s interactive P95 into a
117 s one. The thermal probe compares a run with itself, so it does not catch two runs that
each held steady at different clocks. Each run records its mean GPU clock from `powermetrics`,
and every scheduler comparison reports it. The paper treats a cell with mismatched clocks as
unresolved rather than as a scheduler effect.

## Repeatability assumptions

A reader comparing two LLMServeLab numbers assumes:

- the same model revision, server version and launch flags (all in `metadata.json`)
- the same workload seed, so the same requests
- runs that passed every machine check
- GPU clocks within 15 MHz for paired comparisons

Across machines, only ratios and verdicts are expected to transfer, not seconds.
`make reproduce-mock` checks the pipeline on any CPU. Its numbers are not measurements.

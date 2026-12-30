# Colab Pro runbook: NVIDIA L4 cross-platform replication

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vedantpople4/llmservelab/blob/main/notebooks/colab_pro.ipynb)

This runbook reproduces LLMServeLab's core study on **Google Colab Pro** using an actively cooled
datacenter GPU (**NVIDIA L4, 24 GB**, recommended) serving `Qwen/Qwen2.5-7B-Instruct-AWQ` on
CUDA `vllm==0.10.2` with `--long-prefill-token-threshold 256` and `--gpu-memory-utilization 0.50`.

## Why run this on Colab Pro?

1. **Cross-platform transfer (Paper Limitation #1):** Tests whether *"Admission Order Is Not the
   Lever"* holds on datacenter CUDA vLLM as well as Apple-silicon `vllm-metal`.
2. **Stable clocks (Paper Limitation #5):** Eliminates the fanless M5 Air's 649–1237 MHz clock
   drift so `mixed-bursty` cells run with matched NVML SM clocks (`gpu.parquet`).

## One SKU per results directory

**Never mix Mac (`vllm-metal`), T4, L4, and A100 runs in one table or aggregate.** Keep each GPU
SKU in its own Drive directory (default: `MyDrive/llmservelab/results_l4/`).

## One-time setup

1. Open [`notebooks/colab_pro.ipynb`](../../notebooks/colab_pro.ipynb) in Colab.
2. **Runtime → Change runtime type → L4 GPU** (24 GB).
3. Optional: add `HF_TOKEN` under Colab's **Secrets** panel to speed up weight downloads.
4. Run **Sections 0–4** first to confirm:
   - `nvidia-smi` reports `NVIDIA L4`
   - `vllm serve` starts healthy with `--long-prefill-token-threshold 256`
   - `env_check` and 100-request `smoke.py` pass on [`configs/cuda/e01_l4.yaml`](../../configs/cuda/e01_l4.yaml)

## Recommended session order

1. **Calibration (Section 5):** Set `RUN_CALIBRATION = True`. Runs `prompt_length` and
   `concurrency_p128` point-by-point via `run_next_points()`, then rebuilds
   `results_l4/report/cost_model.json` via `llmserve report --backend vllm`.
2. **Capacity sweeps (Section 6c):** Run each L4-calibrated capacity suite under
   `configs/cuda/suites/` (keeping `CUDA_SETS` enabled):
   - `configs/cuda/suites/capacity_mixed.yaml` (0.6–3.5 req/s)
   - `configs/cuda/suites/capacity_interactive.yaml` (1.5–7.0 req/s)
   - `configs/cuda/suites/capacity_long_context_heavy.yaml` (0.4–2.0 req/s)
   - `configs/cuda/suites/capacity_generation_heavy.yaml` (0.5–2.2 req/s)
   - `configs/cuda/suites/capacity_azure_conv.yaml` (0.5–3.0 req/s)
   Run **Section 6d** (`rebuild_report()`) and confirm the measured L4 capacities pre-filled in
   `L4_CAP` in **Section 0**:
   - `interactive`: **4.5 req/s**
   - `mixed`: **1.0 req/s**
   - `long_context_heavy`: **0.7 req/s**
   - `generation_heavy`: **0.8 req/s**
   - `azure_conv`: **1.0 req/s**
   Sections 7–10 refuse to run if any required `L4_CAP` key is unset, preventing M5 Mac rates from
   accidentally running on L4.
3. **H2 head-of-line blocking (Section 7):** Runs `h2_interactive.yaml` and `h2_mixed.yaml` at
   `ρ = 0.85` using `L4_CAP`. With `L4_SAMPLE_MATCHED = True` (default), uses `480 s` windows
   (`40 s` warm-up, `20 s` cool-down); set `False` for verbatim `1800 s` M5 wall-clock windows.
4. **Core matrix (Section 8, 72 points):** Four per-workload mini-cells for
   `experiments/paper_01.yaml` (`interactive`, `lch`, `gh`, and bursty `mixb`), scaling each
   workload with `L4_CAP` and keeping strict `max_in_flight = 32` parity. With
   `L4_SAMPLE_MATCHED = True` (default), uses `360 s` windows (`36 s` warm-up, `18 s` cool-down;
   `72 s`/`18 s` bursty cycles for `mixb`) for ~2–3× M5's sample count per point in ~16.5 h /
   ~45 compute units across Sections 7–10. Set `False` for verbatim `1200 s` M5 windows.
5. **Azure conversation trace (Section 9, 6 points):** Two mini-cells (`steady`, `bursty`) for
   `experiments/paper_01_trace.yaml`, scaling `time_scale` by `L4_CAP["azure_conv"] / 0.1` and
   scaling `warmup_s` / `cooldown_s` inversely (`12.0 s` / `6.0 s` at `cap = 1.0 req/s`) so L4's
   ~176 s replay is not trimmed away by M5's 120 s / 60 s window defaults.
6. **KV pressure — H6 (Section 10, 36 points):** Three mini-cells (`kv050`, `kv040`, `kv045`) for
   `configs/suites/kv_pressure.yaml` (keeping strict `max_in_flight = 32` parity and
   `L4_SAMPLE_MATCHED` window scaling). Each cell calls `start_vllm(gpu_mem_util=...)` to safely
   restart vLLM only when the active pool size differs.
7. **Final report & cleanup (Section 11):** Calls `rebuild_report()`, prints `timings.jsonl`, and
   persists logs to Drive.

## Report & NVML clock matching

Build the CUDA report directly from your Drive results directory:

```bash
uv run llmserve report /content/drive/MyDrive/llmservelab/results_l4 \
  -o /content/drive/MyDrive/llmservelab/results_l4/report \
  --backend vllm
```

With `--backend vllm`:
- `Run.reasons_for("vllm")` enforces clean git tree, valid summary (`≤ 1%` failures), and
  thermal/machine checks on CUDA `vllm` runs while excluding `vllm-metal` and `mock` runs.
- `policies.gpu_mhz()` automatically falls back to mean NVML `sm_clock` from `gpu.parquet` when
  macOS `power.parquet` is absent, keeping the same `±15 MHz` clock-matching discipline as the Mac
  study.

## Avoiding Colab disconnects

Long multi-point suite cells are more vulnerable to Colab GPU idle timeouts and silent stalls.
[`notebooks/colab_pro.ipynb`](../../notebooks/colab_pro.ipynb) splits the entire study into small,
resumable cells:

- **30-second heartbeat:** `run()` starts a background `heartbeat_thread()` that prints UTC time,
  elapsed minutes, `nvidia-smi` (GPU %, temperature °C, SM MHz), and live vLLM `/metrics`
  (`run`, `wait`, `kv%`) every 30 seconds so you can immediately tell whether a point is making
  progress or stalled.
- **`start_vllm()` safe restarts:** Reuses an already-healthy server when `gpu_memory_utilization`
  matches, and cleanly terminates any stale `vllm serve` process before restarting for Section 10
  KV-pool sweeps (`0.50`, `0.40`, `0.45`).
- **`MAX_POINTS` (default `2`):** `run_next_points(...)` checks `http://127.0.0.1:8000/health`
  and the active `gpu_memory_utilization`, reads pending labels via `llmserve suite --plan`, and
  executes each point individually via `--only <label>`, saving logs to Drive after every single
  point. Set `MAX_POINTS = 1` if a connection is particularly flaky.
- **Automatic L4 cost model for WAAS:** Sections 8–10 inject
  `configs/cost_models/l4_qwen7b_awq.json` on `-waas` points only (matching `--plan` hashes so
  resuming always skips completed `-waas` runs) while leaving `-fifo` and `-none` points untouched.
- **Live health & progress dashboard (Section 6a):** Prints a one-glance GPU/vLLM snapshot,
  active `gpu_memory_utilization`, and `done` / `pending` counts across all 5 L4 capacity suites
  plus Sections 7–10 whenever their `L4_CAP` entries are set.

## Session discipline

- All suite results write straight to `MyDrive/llmservelab/results_l4/`, so rerunning the same
  `SUITE` (or mini-cell) skips finished valid points.
- Disconnect (**Runtime → Disconnect and delete runtime**) when idle so compute units don't drain.

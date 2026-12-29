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
   `concurrency_p128`, then generates `results_l4/report/cost_model.json` via
   `llmserve report --backend vllm`.
2. **Capacity sweeps (Section 6):** Set `SUITE` to each L4-calibrated capacity suite under
   `configs/cuda/suites/` (keeping `CUDA_SETS` enabled):
   - `configs/cuda/suites/capacity_interactive.yaml` (1.5–7.0 req/s)
   - `configs/cuda/suites/capacity_mixed.yaml` (0.6–3.5 req/s)
   - `configs/cuda/suites/capacity_long_context_heavy.yaml` (0.4–2.0 req/s)
   - `configs/cuda/suites/capacity_generation_heavy.yaml` (0.5–2.2 req/s)
   - `configs/cuda/suites/capacity_azure_conv.yaml` (0.5–3.0 req/s)
   Record the measured L4 capacities reported in `results_l4/report/baseline.md`.
3. **Matrix & Azure trace (Section 6):**
   - `experiments/paper_01.yaml` (72 points; update capacities/scale first for the L4 or pass
     per-workload `--only` subsets)
   - `experiments/paper_01_trace.yaml` (6 points)
4. **KV pressure (optional, restart server per pool size):**
   - `configs/suites/kv_pressure.yaml` (pass `GPU_MEM_UTIL` matching each pool group: `0.5`,
     `0.45`, `0.4`)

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
Section 6 of [`notebooks/colab_pro.ipynb`](../../notebooks/colab_pro.ipynb) splits execution into
small, resumable cells:

- **30-second heartbeat:** `run()` starts a background `heartbeat_thread()` that prints UTC time,
  elapsed minutes, `nvidia-smi` (GPU %, temperature °C, SM MHz), and live vLLM `/metrics`
  (`run`, `wait`, `kv%`) every 30 seconds so you can immediately tell whether a point is making
  progress or stalled.
- **`MAX_POINTS` (default `2`):** `run_next_points(suite_path, max_points=MAX_POINTS)` checks
  `http://127.0.0.1:8000/health`, reads pending labels via `llmserve suite --plan`, and executes
  each point individually via `--only <label>`, saving logs to Drive after every single point.
  Set `MAX_POINTS = 1` if a connection is particularly flaky.
- **Per-suite mini-cells:** Section 6c gives each of the five L4 capacity suites its own cell;
  re-running any cell resumes from the next pending point.
- **Live Health & Progress Check (Section 6a):** Prints a one-glance GPU/vLLM snapshot and the
  `done` / `pending` counts across all five L4 capacity suites without starting a measurement.

## Session discipline

- All suite results write straight to `MyDrive/llmservelab/results_l4/`, so rerunning the same
  `SUITE` (or mini-cell) skips finished valid points.
- Disconnect (**Runtime → Disconnect and delete runtime**) when idle so compute units don't drain.

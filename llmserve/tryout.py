"""`llmserve try`: the project's FIFO, WAAS and no-gateway comparison on any OpenAI-compatible
server, sized to the machine it runs on, in about 15 minutes.

1. **Probe.** A closed loop of `slots` concurrent requests from the laptop mix measures how many
   requests per second this server completes. That rate is the capacity ρ is relative to.
2. **Compare.** Three open-loop runs at `rho` × capacity, one per setup, back to back on the
   same seed so each faces identical requests: gateway FIFO and gateway WAAS with an in-flight
   cap of `slots`, then no gateway.
3. **Report.** P95 TTFT per class and generated tok/s for each setup.

The laptop mix keeps every request under 2,200 tokens, so it fits the 4,096-token context most
local servers give each slot. Its numbers are development results (ADR-0009): they show how
the comparison behaves on this machine and never enter the paper's report.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from llmserve.analysis.policies import measured
from llmserve.analysis.runs import Run
from llmserve.config.schema import ExperimentConfig
from llmserve.runner.experiment import run_experiment

LAPTOP_CLASSES: list[dict[str, Any]] = [
    {
        "name": "interactive",
        "weight": 0.60,
        "priority": "high",
        "slo": {"ttft_ms": 1500, "tpot_ms": 200},
        "prompt": {"distribution": "uniform", "min": 64, "max": 256},
        "output": {"distribution": "fixed", "tokens": 64},
    },
    {
        "name": "long_context",
        "weight": 0.25,
        "priority": "medium",
        "slo": {"ttft_ms": 9000, "tpot_ms": 200},
        "prompt": {"distribution": "choice", "values": [1024, 2048]},
        "output": {"distribution": "fixed", "tokens": 64},
    },
    {
        "name": "generation_heavy",
        "weight": 0.15,
        "priority": "low",
        "slo": {"ttft_ms": 6000, "tpot_ms": 300},
        "prompt": {"distribution": "fixed", "tokens": 128},
        "output": {"distribution": "choice", "values": [256, 512]},
    },
]
SETUPS: list[tuple[str, dict[str, Any]]] = [
    ("fifo", {"enabled": True, "scheduler": {"name": "fifo"}}),
    (
        "waas",
        {"enabled": True, "scheduler": {"name": "waas", "params": {"cost_weight": 2.0}}},
    ),
    ("none", {"enabled": False}),
]
PROBE_ROUNDS = 6  # requests per slot in the capacity probe
CLASS_ORDER = ("interactive", "long_context", "generation_heavy")


def base_config(kind: str, endpoint: str, model: str, seed: int) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "experiment": "try",
        "seed": seed,
        "repetitions": 1,
        "server": {"kind": kind, "endpoint": endpoint, "model": model},
        "workload": {"classes": LAPTOP_CLASSES},
        "measurement": {"warmup": {"requests": 4}, "request_timeout_s": 900},
    }


def probe_config(base: dict[str, Any], slots: int) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            **base,
            "experiment": "try-probe",
            "load": {"mode": "closed", "concurrency": slots, "requests": slots * PROBE_ROUNDS},
        }
    )


def compare_config(
    base: dict[str, Any],
    setup: str,
    gateway: dict[str, Any],
    *,
    capacity: float,
    rho: float,
    minutes: float,
    slots: int,
) -> ExperimentConfig:
    duration = minutes * 60
    return ExperimentConfig.model_validate(
        {
            **base,
            "experiment": f"try-{setup}",
            "load": {
                "mode": "open",
                "duration_s": duration,
                "capacity_rps": capacity,
                "arrival": {"process": "poisson", "rho": rho},
            },
            "gateway": {"max_in_flight": slots, **gateway},
            "measurement": {
                **base["measurement"],
                "warmup_s": round(duration * 0.1, 1),
                "cooldown_s": round(duration * 0.05, 1),
            },
        }
    )


def summarize(run_dir: Path) -> dict[str, Any]:
    """P95 TTFT per class over the measured requests, generated tok/s and request counts."""
    run = Run(run_dir)
    frame = measured(run)
    row: dict[str, Any] = {"n": len(frame)}
    for cls in CLASS_ORDER:
        ttft = frame.loc[frame["workload_class"] == cls, "ttft_s"].dropna().to_numpy()
        row[cls] = float(np.percentile(ttft, 95)) if len(ttft) else float("nan")
    toks = run.rep_metric("throughput.gen_toks_s")
    row["gen_toks_s"] = float(np.mean(toks)) if toks else float("nan")
    return row


def table(rows: dict[str, dict[str, Any]]) -> str:
    head = (
        f"{'setup':<6} {'interactive':>12} {'long_context':>13} {'gen_heavy':>10} "
        f"{'tok/s':>7} {'requests':>9}"
    )
    lines = [head, "-" * len(head)]
    for setup, r in rows.items():
        lines.append(
            f"{setup:<6} {r['interactive']:>11.2f}s {r['long_context']:>12.2f}s "
            f"{r['generation_heavy']:>9.2f}s {r['gen_toks_s']:>7.1f} {r['n']:>9d}"
        )
    return "\n".join(lines)


async def run_try(
    *,
    kind: str,
    endpoint: str,
    model: str,
    slots: int,
    rho: float,
    minutes: float,
    seed: int,
    out: Path,
    progress: Callable[[str], None] = print,
) -> dict[str, dict[str, Any]]:
    base = base_config(kind, endpoint, model, seed)
    progress(f"[probe] {slots} concurrent requests x {PROBE_ROUNDS} rounds to size the load")
    _, summary = await run_experiment(
        probe_config(base, slots), out_root=out, allow_dirty=True, progress=progress
    )
    capacity = summary["throughput"]["req_s"]["mean"]
    if not capacity:
        raise RuntimeError("the probe completed no requests; check the server and model name")
    progress(
        f"[probe] capacity ~{capacity:.3f} req/s; comparing at rho {rho:g} "
        f"({capacity * rho:.3f} req/s), {minutes:g} min per setup"
    )
    rows: dict[str, dict[str, Any]] = {}
    for setup, gateway in SETUPS:
        progress(f"[{setup}] running")
        cfg = compare_config(
            base, setup, gateway, capacity=capacity, rho=rho, minutes=minutes, slots=slots
        )
        run_dir, _ = await run_experiment(cfg, out_root=out, allow_dirty=True, progress=progress)
        rows[setup] = summarize(run_dir)
    return rows


def main(
    *,
    kind: str,
    endpoint: str,
    model: str,
    slots: int,
    rho: float,
    minutes: float,
    seed: int,
    out: str,
) -> int:
    rows = asyncio.run(
        run_try(
            kind=kind,
            endpoint=endpoint,
            model=model,
            slots=slots,
            rho=rho,
            minutes=minutes,
            seed=seed,
            out=Path(out),
        )
    )
    print("\nP95 time to first token by class, same requests for every setup:\n")
    print(table(rows))
    print(
        "\nfifo and waas queue at a gateway that admits "
        f"{slots} at a time; none sends straight to the server.\n"
        "Development results: they describe this machine, not the paper's platform. "
        f"Runs are under {out}/."
    )
    return 0

"""Write the Phase 5 comparison-matrix suites (plan Phase 5 item 5, resized for the Mac).

    uv run python scripts/matrix_suites.py --max-in-flight 16

The plan's {FIFO, SPF, SJF, Priority} × 3 workloads × ρ {0.5, 0.8, 0.95} × 5 reps is ~90 h on the
Mac. The resized matrix keeps the full ρ axis on the mixed workload, where H4 lives, and runs the
other two workloads at ρ 0.8 only:

- `matrix-mixed`: 4 policies × ρ {0.5, 0.8, 0.95} × 3 seeds = 36 runs.
- `matrix-interactive`, `matrix-long-context-heavy`: 4 policies × ρ 0.8 × 2 seeds = 8 runs each.
- `xcheck-vllm-priority` (plan Phase 5 item 6): the mixed points at ρ {0.8, 0.95} with no
  gateway, against a vLLM started with `--scheduling-policy priority` and each request carrying
  its class priority. Each point pairs with `matrix-mixed`'s gateway Priority point at the same
  ρ and seed. 2 × 3 = 6 runs.
- `prefill-threshold` (ADR-0014): FIFO on the mixed workload against a vLLM started with
  `--long-prefill-token-threshold` 0 (unset), 256 and 1024, at ρ {0.8, 0.95}, 2 seeds = 12 runs.
  Points are grouped by threshold, so the server restarts twice; run each group with `--only`.
- `threshold-paired`: `prefill-threshold`'s unset and 256 thresholds at ρ {0.8, 0.95} on 3
  seeds = 12 runs. `prefill-threshold` ran each threshold as one block, and the unset block's
  GPU clock averaged ~8% below the others'. Here each seed runs both thresholds back to back,
  in reversed order on alternate seeds. Restart the server before each (seed, threshold) block
  and run its two points with `--only`.
- `waas-tuning` (ADR-0014): WAAS's `cost_weight` × `max_bypass` grid and FIFO on the mixed
  workload at ρ 0.95, 2 tuning seeds = 18 runs, against a vLLM started with
  `--long-prefill-token-threshold 256`, the threshold `prefill-threshold` chose. Schedulers see
  the class-prior output estimate (`configs/output_priors/mixed.json`), not the oracle.
  Superseded by `waas-paired`: the GPU clock varied ~20% between its runs, which moved the
  tail more than the settings did.
- `waas-paired`: FIFO and WAAS at cost_weight {0.5, 1, 2} (max_bypass 32) under the same
  conditions, 3 tuning seeds = 12 runs. Each seed runs its policies back to back, in reversed
  order on alternate seeds, so slow drift in the machine's state falls evenly on every policy.

Every point is one repetition. Points are ordered seed, then ρ, then policy, so the policies of
one cell run back to back on the same machine state, and a session that stops early leaves
whole seeds. Policies at one seed see identical requests: a rep's workload is drawn from the
config seed alone. The in-flight cap comes from the `inflight-cap` suite.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from llmserve.config.schema import Replay
from llmserve.workload.arrivals import replay_rate

POLICIES = ("fifo", "spf", "sjf", "priority")
SEED = 42
SUITES = Path(__file__).resolve().parent.parent / "configs" / "suites"

# The classes of configs/workloads/mixed.yaml, verbatim apart from weights.
CLASSES: dict[str, dict[str, Any]] = {
    "interactive": {
        "priority": "high",
        "slo": {"ttft_ms": 1500, "tpot_ms": 200},
        "prompt": {"distribution": "uniform", "min": 128, "max": 512},
        "output": {"distribution": "fixed", "tokens": 128},
    },
    "long_context": {
        "priority": "medium",
        "slo": {"ttft_ms": 9000, "tpot_ms": 200},
        "prompt": {
            "distribution": "choice",
            "values": [2048, 4096, 8192],
            "weights": [0.5, 0.3, 0.2],
        },
        "output": {"distribution": "fixed", "tokens": 128},
    },
    "generation_heavy": {
        "priority": "low",
        "slo": {"ttft_ms": 6000, "tpot_ms": 300},
        "prompt": {"distribution": "fixed", "tokens": 256},
        "output": {"distribution": "choice", "values": [512, 1024]},
    },
}


def classes(weights: dict[str, float]) -> list[dict[str, Any]]:
    return [{"name": name, "weight": w, **CLASSES[name]} for name, w in weights.items()]


# (suite, description of the workload, class weights, capacity in req/s, ρ values, seeds)
MATRICES: list[tuple[str, str, dict[str, float], float, list[float], int]] = [
    (
        "matrix-mixed",
        "E07's mixed workload (capacity 0.15 req/s, capacity-mixed-long)",
        {"interactive": 0.60, "long_context": 0.25, "generation_heavy": 0.15},
        0.15,
        [0.5, 0.8, 0.95],
        3,
    ),
    (
        "matrix-interactive",
        "the interactive class alone (capacity 0.4 req/s, capacity-interactive)",
        {"interactive": 1.0},
        0.4,
        [0.8],
        2,
    ),
    (
        "matrix-long-context-heavy",
        "the mixed classes with long_context at half the arrivals "
        "(capacity 0.1 req/s, capacity-long-context-heavy)",
        {"interactive": 0.35, "long_context": 0.50, "generation_heavy": 0.15},
        0.1,
        [0.8],
        2,
    ),
]


def suite(
    name: str,
    workload: str,
    weights: dict[str, float],
    capacity: float,
    rhos: list[float],
    seeds: int,
    max_in_flight: int,
) -> dict[str, Any]:
    load: dict[str, Any] = {
        "mode": "open",
        "arrival": {"process": "poisson"},
        "duration_s": 1200,
        "capacity_rps": capacity,
    }
    points = [
        {
            "label": f"{policy}-rho{round(rho * 100):03d}-s{k}",
            "set": {
                "seed": SEED + k,
                "gateway.scheduler.name": policy,
                "load.arrival.rho": rho,
            },
        }
        for k in range(seeds)
        for rho in rhos
        for policy in POLICIES
    ]
    return {
        "suite": name,
        "description": (
            f"Phase 5 comparison matrix on {workload}: {', '.join(POLICIES)} behind the gateway "
            f"(max_in_flight {max_in_flight}) at rho {', '.join(f'{r:g}' for r in rhos)}, "
            f"{seeds} seeds, Poisson for 1200 s (warm-up 120 s, cool-down 60 s trimmed). "
            "Generated by scripts/matrix_suites.py; edit that, not this file."
        ),
        "base": "../baseline/e07.yaml",
        "set": {
            "repetitions": 1,
            "gateway": {"enabled": True, "max_in_flight": max_in_flight},
            "load": load,
            "workload": {"classes": classes(weights)},
            "measurement.warmup_s": 120,
            "measurement.cooldown_s": 60,
            "measurement.request_timeout_s": 1800,
        },
        "points": points,
    }


def xcheck() -> dict[str, Any]:
    mixed = suite(*MATRICES[0][:4], [0.8, 0.95], 3, max_in_flight=1)
    mixed["set"]["gateway"] = {"enabled": False}
    mixed["set"]["server.scheduling_policy"] = "priority"
    points = [p for p in mixed["points"] if p["set"]["gateway.scheduler.name"] == "priority"]
    for p in points:
        del p["set"]["gateway.scheduler.name"]
        p["label"] = p["label"].replace("priority-", "vllm-priority-")
    return {
        **mixed,
        "suite": "xcheck-vllm-priority",
        "description": (
            "Phase 5 cross-check: E07's mixed workload with no gateway against vLLM's native "
            "priority scheduling (serve with --scheduling-policy priority), at rho 0.8 and 0.95, "
            "3 seeds; pairs with matrix-mixed's priority points. Generated by "
            "scripts/matrix_suites.py; edit that, not this file."
        ),
        "points": points,
    }


THRESHOLDS = (0, 256, 1024)
PAIRED_SEEDS = 3


def prefill_threshold(max_in_flight: int) -> dict[str, Any]:
    mixed = suite(*MATRICES[0][:4], [0.8, 0.95], 2, max_in_flight)
    mixed["set"]["gateway.scheduler.name"] = "fifo"
    fifo = [p for p in mixed["points"] if p["set"].pop("gateway.scheduler.name") == "fifo"]
    points = [
        {
            "label": f"t{t:04d}-{p['label'].removeprefix('fifo-')}",
            "set": {**p["set"], "server.long_prefill_token_threshold": t},
        }
        for t in THRESHOLDS
        for p in fifo
    ]
    return {
        **mixed,
        "suite": "prefill-threshold",
        "description": (
            "Phase 6 server experiment (ADR-0014): E07's mixed workload under FIFO behind the "
            f"gateway (max_in_flight {max_in_flight}) against a vLLM started with "
            f"--long-prefill-token-threshold {', '.join(map(str, THRESHOLDS))} (0 = unset), at "
            "rho 0.8 and 0.95, 2 seeds. Restart the server for each threshold and run its points "
            "with --only. Generated by scripts/matrix_suites.py; edit that, not this file."
        ),
        "points": points,
    }


PAIRED_THRESHOLDS = (0, 256)


def threshold_paired(max_in_flight: int) -> dict[str, Any]:
    by_threshold = prefill_threshold(max_in_flight)
    base = by_threshold["points"][0]["set"]
    points = []
    for k in range(PAIRED_SEEDS):
        for t in PAIRED_THRESHOLDS if k % 2 == 0 else reversed(PAIRED_THRESHOLDS):
            for rho in (0.8, 0.95):
                points.append(
                    {
                        "label": f"s{k}-t{t:04d}-rho{round(rho * 100):03d}",
                        "set": {
                            **base,
                            "seed": SEED + k,
                            "load.arrival.rho": rho,
                            "server.long_prefill_token_threshold": t,
                        },
                    }
                )
    return {
        **by_threshold,
        "suite": "threshold-paired",
        "description": (
            "Phase 6 server experiment, paired (ADR-0014): E07's mixed workload under FIFO behind "
            f"the gateway (max_in_flight {max_in_flight}) against a vLLM started with "
            f"--long-prefill-token-threshold {' and '.join(map(str, PAIRED_THRESHOLDS))} "
            f"(0 = unset), at rho 0.8 and 0.95, {PAIRED_SEEDS} seeds, each seed's thresholds back "
            "to back in alternating order. Restart the server before each (seed, threshold) "
            "block and run its points with --only. Generated by scripts/matrix_suites.py; edit "
            "that, not this file."
        ),
        "points": points,
    }


TUNING_THRESHOLD = 256
TUNING_RHO = 0.95
COST_WEIGHTS = (0.25, 0.5, 1.0, 2.0)
MAX_BYPASSES = (8, 32)


def waas_tuning(max_in_flight: int) -> dict[str, Any]:
    mixed = suite(*MATRICES[0][:4], [TUNING_RHO], 2, max_in_flight)
    mixed["set"]["server.long_prefill_token_threshold"] = TUNING_THRESHOLD
    mixed["set"]["gateway"] |= {
        "output_estimator": "class_prior",
        "output_prior": "configs/output_priors/mixed.json",
    }
    fifo = [p for p in mixed["points"] if p["set"]["gateway.scheduler.name"] == "fifo"]
    points = []
    for p in fifo:
        seed = p["label"].rsplit("-", 1)[1]
        points.append({"label": f"fifo-{seed}", "set": p["set"]})
        for w in COST_WEIGHTS:
            for b in MAX_BYPASSES:
                points.append(
                    {
                        "label": f"waas-w{round(w * 100):03d}-b{b:02d}-{seed}",
                        "set": {
                            **p["set"],
                            "gateway.scheduler.name": "waas",
                            "gateway.scheduler.params": {"cost_weight": w, "max_bypass": b},
                        },
                    }
                )
    return {
        **mixed,
        "suite": "waas-tuning",
        "description": (
            "Phase 6 WAAS tuning (ADR-0014): E07's mixed workload behind the gateway "
            f"(max_in_flight {max_in_flight}) at rho {TUNING_RHO:g}, FIFO and WAAS at cost_weight "
            f"{', '.join(f'{w:g}' for w in COST_WEIGHTS)} x max_bypass "
            f"{', '.join(map(str, MAX_BYPASSES))}, 2 tuning seeds, class-prior output estimates, "
            f"against a vLLM started with --long-prefill-token-threshold {TUNING_THRESHOLD}. "
            "Generated by scripts/matrix_suites.py; edit that, not this file."
        ),
        "points": points,
    }


PAIRED_COST_WEIGHTS = (0.5, 1.0, 2.0)
PAIRED_MAX_BYPASS = 32


def waas_paired(max_in_flight: int) -> dict[str, Any]:
    tuning = waas_tuning(max_in_flight)
    base = {k: v for k, v in tuning["points"][0]["set"].items() if k != "seed"}
    settings: list[tuple[str, dict[str, Any]]] = [("fifo", {})]
    for w in PAIRED_COST_WEIGHTS:
        params = {"cost_weight": w, "max_bypass": PAIRED_MAX_BYPASS}
        label = f"waas-w{round(w * 100):03d}-b{PAIRED_MAX_BYPASS:02d}"
        settings.append(
            (label, {"gateway.scheduler.name": "waas", "gateway.scheduler.params": params})
        )
    points = []
    for k in range(PAIRED_SEEDS):
        for label, extra in settings if k % 2 == 0 else reversed(settings):
            points.append({"label": f"s{k}-{label}", "set": {**base, "seed": SEED + k, **extra}})
    return {
        **tuning,
        "suite": "waas-paired",
        "description": (
            "Phase 6 WAAS tuning, paired (ADR-0014): E07's mixed workload behind the gateway "
            f"(max_in_flight {max_in_flight}) at rho {TUNING_RHO:g}, FIFO and WAAS at cost_weight "
            f"{', '.join(f'{w:g}' for w in PAIRED_COST_WEIGHTS)} (max_bypass {PAIRED_MAX_BYPASS}), "
            f"{PAIRED_SEEDS} tuning seeds, each seed's policies back to back in alternating "
            "order, class-prior output estimates, against a vLLM started with "
            f"--long-prefill-token-threshold {TUNING_THRESHOLD}. Generated by "
            "scripts/matrix_suites.py; edit that, not this file."
        ),
        "points": points,
    }


EVAL_SEED = 1000
EVAL_SEEDS = 5
EVAL_RHOS = (0.85, 0.95)
EVAL_COST_WEIGHT = 2.0


def eval_mixed(max_in_flight: int) -> dict[str, Any]:
    tuning = waas_tuning(max_in_flight)
    base = {k: v for k, v in tuning["points"][0]["set"].items() if k != "seed"}
    params = {"cost_weight": EVAL_COST_WEIGHT, "max_bypass": PAIRED_MAX_BYPASS}
    settings: list[tuple[str, dict[str, Any]]] = [
        ("fifo", {}),
        ("waas", {"gateway.scheduler.name": "waas", "gateway.scheduler.params": params}),
    ]
    points = []
    for k in range(EVAL_SEEDS):
        for i, rho in enumerate(EVAL_RHOS):
            for label, extra in settings if (k + i) % 2 == 0 else reversed(settings):
                points.append(
                    {
                        "label": f"s{k}-rho{round(rho * 100):03d}-{label}",
                        "set": {
                            **base,
                            "seed": EVAL_SEED + k,
                            "load.arrival.rho": rho,
                            **extra,
                        },
                    }
                )
    return {
        **tuning,
        "suite": "eval-mixed",
        "description": (
            "Phase 7 held-out evaluation for H5 (ADR-0014): E07's mixed workload behind the "
            f"gateway (max_in_flight {max_in_flight}) at rho "
            f"{', '.join(f'{r:g}' for r in EVAL_RHOS)}, FIFO and WAAS frozen at cost_weight "
            f"{EVAL_COST_WEIGHT:g}, max_bypass {PAIRED_MAX_BYPASS} from waas-paired, "
            f"{EVAL_SEEDS} held-out seeds from {EVAL_SEED}, each (seed, rho) pair's policies back "
            "to back in alternating order, class-prior output estimates, against a vLLM started "
            f"with --long-prefill-token-threshold {TUNING_THRESHOLD}. Generated by "
            "scripts/matrix_suites.py; edit that, not this file."
        ),
        "points": points,
    }


XCHECK_RHOS = (0.85, 0.95)


def xcheck_paired(max_in_flight: int) -> dict[str, Any]:
    mixed = suite(*MATRICES[0][:4], list(XCHECK_RHOS), PAIRED_SEEDS, max_in_flight)
    mixed["set"]["server.long_prefill_token_threshold"] = TUNING_THRESHOLD
    blocks: list[tuple[str, list[tuple[str, dict[str, Any]]]]] = [
        (
            "fcfs",
            [
                ("fifo", {"gateway.scheduler.name": "fifo"}),
                ("spf", {"gateway.scheduler.name": "spf"}),
            ],
        ),
        (
            "prio",
            [("vllm", {"gateway.enabled": False, "server.scheduling_policy": "priority"})],
        ),
    ]
    points = []
    for k in range(PAIRED_SEEDS):
        for block, settings in blocks if k % 2 == 0 else reversed(blocks):
            for i, rho in enumerate(XCHECK_RHOS):
                for label, extra in settings if (k + i) % 2 == 0 else reversed(settings):
                    points.append(
                        {
                            "label": f"s{k}-{block}-rho{round(rho * 100):03d}-{label}",
                            "set": {"seed": SEED + k, "load.arrival.rho": rho, **extra},
                        }
                    )
    return {
        **mixed,
        "suite": "xcheck-paired",
        "description": (
            "Phase 7 cross-check, paired: E07's mixed workload at rho "
            f"{', '.join(f'{r:g}' for r in XCHECK_RHOS)}, {PAIRED_SEEDS} seeds, against a vLLM "
            f"started with --long-prefill-token-threshold {TUNING_THRESHOLD}. Gateway FIFO and "
            f"SPF (max_in_flight {max_in_flight}) on a FCFS server, and vLLM's native priority "
            "with no gateway (serve with --scheduling-policy priority). Each seed runs its fcfs "
            "and prio blocks back to back in alternating order; restart the server before each "
            "block. Generated by scripts/matrix_suites.py; edit that, not this file."
        ),
        "points": points,
    }


def xcheck_control(max_in_flight: int) -> dict[str, Any]:
    paired = xcheck_paired(max_in_flight)
    points = [
        {
            "label": f"s{k}-none-rho{round(rho * 100):03d}-vllm",
            "set": {"seed": SEED + k, "load.arrival.rho": rho, "gateway.enabled": False},
        }
        for k in range(PAIRED_SEEDS)
        for rho in (XCHECK_RHOS if k % 2 == 0 else XCHECK_RHOS[::-1])
    ]
    return {
        **paired,
        "suite": "xcheck-control",
        "description": (
            "Phase 7 cross-check control: xcheck-paired's mixed workload, rho and seeds with no "
            "gateway against a FCFS vLLM started with --long-prefill-token-threshold "
            f"{TUNING_THRESHOLD}. Against xcheck-paired's prio block it isolates vLLM's priority "
            f"ordering; against its gateway FIFO it isolates the max_in_flight {max_in_flight} "
            "cap. Generated by scripts/matrix_suites.py; edit that, not this file."
        ),
        "points": points,
    }


CAP_SWEEP = (16, 32, 64, 256)
CAP_SEEDS = 2
CAP_RHO = 0.95


def cap_paired(max_in_flight: int) -> dict[str, Any]:
    paired = xcheck_paired(max_in_flight)
    points = [
        {
            "label": f"s{k}-cap{cap:03d}",
            "set": {
                "seed": SEED + k,
                "load.arrival.rho": CAP_RHO,
                "gateway.scheduler.name": "fifo",
                "gateway.max_in_flight": cap,
            },
        }
        for k in range(CAP_SEEDS)
        for cap in (CAP_SWEEP if k % 2 == 0 else CAP_SWEEP[::-1])
    ]
    caps = ", ".join(map(str, CAP_SWEEP))
    return {
        **paired,
        "suite": "cap-paired",
        "description": (
            f"Phase 7 in-flight cap on a threshold server: gateway FIFO on E07's mixed workload "
            f"at rho {CAP_RHO:g}, max_in_flight {caps} (256 is vLLM's --max-num-seqs, so "
            "uncapped), against a FCFS vLLM started with --long-prefill-token-threshold "
            f"{TUNING_THRESHOLD}. Each seed runs its caps back to back on one server, in "
            "alternating order. Generated by scripts/matrix_suites.py; edit that, not this file."
        ),
        "points": points,
    }


OVERLOAD_RHOS = (1.05, 1.2)
OVERLOAD_SEEDS = 2
OVERLOAD_CAP = 32


def overload_mixed(max_in_flight: int) -> dict[str, Any]:
    evaluation = eval_mixed(max_in_flight)
    base = {k: v for k, v in evaluation["points"][0]["set"].items() if k != "seed"}
    params = {"cost_weight": EVAL_COST_WEIGHT, "max_bypass": PAIRED_MAX_BYPASS}
    settings: list[tuple[str, dict[str, Any]]] = [
        ("fifo", {"gateway.max_in_flight": OVERLOAD_CAP}),
        (
            "waas",
            {
                "gateway.max_in_flight": OVERLOAD_CAP,
                "gateway.scheduler.name": "waas",
                "gateway.scheduler.params": params,
            },
        ),
        ("none", {"gateway.enabled": False}),
    ]
    points = []
    for k in range(OVERLOAD_SEEDS):
        for i, rho in enumerate(OVERLOAD_RHOS):
            for label, extra in settings if (k + i) % 2 == 0 else reversed(settings):
                points.append(
                    {
                        "label": f"s{k}-rho{round(rho * 100):03d}-{label}",
                        "set": {**base, "seed": EVAL_SEED + k, "load.arrival.rho": rho, **extra},
                    }
                )
    return {
        **evaluation,
        "suite": "overload-mixed",
        "description": (
            "Phase 7 overload: E07's mixed workload at rho "
            f"{', '.join(f'{r:g}' for r in OVERLOAD_RHOS)}, gateway FIFO and WAAS (cost_weight "
            f"{EVAL_COST_WEIGHT:g}, max_bypass {PAIRED_MAX_BYPASS}, class-prior estimates) at "
            f"max_in_flight {OVERLOAD_CAP}, and no gateway, {OVERLOAD_SEEDS} held-out seeds from "
            f"{EVAL_SEED}, each (seed, rho) pair's setups back to back in alternating order, "
            f"against a FCFS vLLM started with --long-prefill-token-threshold {TUNING_THRESHOLD}. "
            "Generated by scripts/matrix_suites.py; edit that, not this file."
        ),
        "points": points,
    }


# vllm-metal sizes the pool as this fraction of the Metal limit (19.07 GB) minus the model and
# overhead (6.51 GB): 0.5, 0.45 and 0.4 give 52,784, 36,160 and 19,536 KV tokens. 0.3 leaves a
# negative budget and the engine refuses to start; 0.4 still fits two 10,240-token requests.
KV_LEVELS = (0.5, 0.4, 0.45)
KV_LONG_SHARES = (0.25, 0.40)
KV_SEEDS = 2
KV_RHO = 0.95


def kv_pressure(max_in_flight: int) -> dict[str, Any]:
    """H6: the overload suite's three setups at rho 0.95 across KV pool sizes and long-context
    shares. The server restarts once per KV level, so each level is one block; inside it every
    (seed, share) runs its setups back to back in alternating order."""
    overload = overload_mixed(max_in_flight)
    base = {
        k: v
        for k, v in overload["points"][0]["set"].items()
        if k not in ("seed", "load.arrival.rho", "gateway.max_in_flight")
    }
    names = [c["name"] for c in overload["set"]["workload"]["classes"]]
    assert names == ["interactive", "long_context", "generation_heavy"], names
    heavy = overload["set"]["workload"]["classes"][2]["weight"]
    settings = [
        ({k: v for k, v in point["set"].items() if k.startswith("gateway.")}, point["label"])
        for point in overload["points"][:3]
    ]
    points = []
    for kv in KV_LEVELS:
        for k in range(KV_SEEDS):
            for j, share in enumerate(KV_LONG_SHARES):
                order = settings if (k + j) % 2 == 0 else list(reversed(settings))
                for extra, label in order:
                    setup = label.rsplit("-", 1)[1]
                    tag = f"kv{round(kv * 100):03d}-s{k}-lc{round(share * 100):02d}"
                    points.append(
                        {
                            "label": f"{tag}-{setup}",
                            "set": {
                                **base,
                                "seed": EVAL_SEED + k,
                                "load.arrival.rho": KV_RHO,
                                "server.gpu_memory_utilization": kv,
                                "workload.classes.0.weight": round(1 - share - heavy, 2),
                                "workload.classes.1.weight": share,
                                **extra,
                            },
                        }
                    )
    return {
        **overload,
        "suite": "kv-pressure",
        "description": (
            f"Phase 7 H6: E07's mixed workload at rho {KV_RHO:g}, KV pool from "
            f"--gpu-memory-utilization {', '.join(f'{v:g}' for v in KV_LEVELS)} (one server per "
            f"level, in that order), long-context share "
            f"{', '.join(f'{s:g}' for s in KV_LONG_SHARES)} "
            f"taken from interactive, gateway FIFO and WAAS (cost_weight {EVAL_COST_WEIGHT:g}, "
            f"max_bypass {PAIRED_MAX_BYPASS}) at max_in_flight {OVERLOAD_CAP} and no gateway, "
            f"{KV_SEEDS} held-out seeds from {EVAL_SEED}, against a FCFS vLLM started with "
            f"--long-prefill-token-threshold {TUNING_THRESHOLD}. "
            "Generated by scripts/matrix_suites.py; edit that, not this file."
        ),
        "points": points,
    }


# Phase 7 `paper_01`: three setups on four workloads at three loads, against the threshold-256
# server with the KV pool of the capacity suites. Capacities are each workload's ρ = 1.
PAPER_SEED = 2000
PAPER_SEEDS = 2
PAPER_RHOS = (0.5, 0.85, 1.2)
PAPER_KV = 0.5
EXPERIMENTS = SUITES.parent.parent / "experiments"
# (label, description, class weights, capacity in req/s, bursty arrivals)
PAPER_WORKLOADS: list[tuple[str, str, dict[str, float], float, bool]] = [
    ("interactive", "the interactive class alone", {"interactive": 1.0}, 0.4, False),
    (
        "lch",
        "long_context at half the arrivals",
        {"interactive": 0.35, "long_context": 0.50, "generation_heavy": 0.15},
        0.1,
        False,
    ),
    (
        "gh",
        "generation_heavy at half the arrivals",
        {"interactive": 0.35, "long_context": 0.15, "generation_heavy": 0.50},
        0.1,
        False,
    ),
    (
        "mixb",
        "E07's mixed classes under bursty arrivals",
        {"interactive": 0.60, "long_context": 0.25, "generation_heavy": 0.15},
        0.15,
        True,
    ),
]
# A bursty cycle: 240 s at half the mean rate, then 60 s at three times it, so the mean is
# rho × capacity. Four cycles fill the 1200 s window.
BURST_CYCLES = 4
BURST_QUIET_S, BURST_QUIET_X = 240, 0.5
BURST_PEAK_S, BURST_PEAK_X = 60, 3.0


@dataclass(frozen=True)
class PaperScale:
    """How big a paper suite is. `PAPER` is the Mac run; `MOCK` is the CPU rehearsal that
    `make reproduce-mock` runs against the in-package mock server: one seed at rho 0.85, every
    rate `speedup` times the Mac's and every window shortened to match, so the whole pipeline
    runs in minutes. Mock suites keep the paper suites' names and labels, so the report and
    `paper/figures.yaml` read them unchanged."""

    seeds: int
    rhos: tuple[float, ...]
    speedup: float
    duration_s: float
    trace_duration_s: float
    warmup_s: float
    cooldown_s: float
    server: dict[str, Any]

    @property
    def burst_scale(self) -> float:
        return self.duration_s / (BURST_CYCLES * (BURST_QUIET_S + BURST_PEAK_S))


PAPER = PaperScale(
    seeds=PAPER_SEEDS,
    rhos=PAPER_RHOS,
    speedup=1.0,
    duration_s=1200,
    trace_duration_s=1800,
    warmup_s=120,
    cooldown_s=60,
    server={
        "server.long_prefill_token_threshold": TUNING_THRESHOLD,
        "server.gpu_memory_utilization": PAPER_KV,
    },
)
MOCK = PaperScale(
    seeds=1,
    rhos=(0.85,),
    speedup=30.0,
    duration_s=40,
    trace_duration_s=60,
    warmup_s=5,
    cooldown_s=5,
    server={
        "server": {
            "kind": "mock",
            "endpoint": "http://127.0.0.1:8001/v1",
            "model": "mock",
            "prefix_caching": False,
        },
    },
)


def _whole(seconds: float) -> float | int:
    """Whole seconds as an int, so the Mac suite's YAML and config hashes stay as they were."""
    return int(seconds) if float(seconds).is_integer() else round(seconds, 6)


def bursty(mean_rps: float, scale: PaperScale = PAPER) -> dict[str, Any]:
    cycle = [
        {
            "duration_s": _whole(BURST_QUIET_S * scale.burst_scale),
            "rate": round(mean_rps * BURST_QUIET_X, 6),
        },
        {
            "duration_s": _whole(BURST_PEAK_S * scale.burst_scale),
            "rate": round(mean_rps * BURST_PEAK_X, 6),
        },
    ]
    return {"process": "bursty", "phases": cycle * BURST_CYCLES}


PAPER_SETUPS: list[tuple[str, dict[str, Any]]] = [
    ("fifo", {"gateway.scheduler.name": "fifo"}),
    (
        "waas",
        {
            "gateway.scheduler.name": "waas",
            "gateway.scheduler.params": {
                "cost_weight": EVAL_COST_WEIGHT,
                "max_bypass": PAIRED_MAX_BYPASS,
            },
        },
    ),
    ("none", {"gateway.enabled": False}),
]


def paper_common(prior: str, scale: PaperScale = PAPER) -> dict[str, Any]:
    """Gateway FIFO and WAAS share the overload suite's cap; `none` turns the gateway off."""
    return {
        "repetitions": 1,
        "gateway": {
            "enabled": True,
            "max_in_flight": OVERLOAD_CAP,
            "output_estimator": "class_prior",
            "output_prior": prior,
        },
        **scale.server,
        "measurement.warmup_s": scale.warmup_s,
        "measurement.cooldown_s": scale.cooldown_s,
        "measurement.request_timeout_s": 1800,
    }


def paper_01(scale: PaperScale = PAPER) -> dict[str, Any]:
    """One suite, one server. Points run seed, then workload, then rho, so a stop leaves whole
    seeds; each (seed, workload, rho) block runs its setups back to back, in reversed order on
    alternate blocks."""
    setups = PAPER_SETUPS
    points = []
    block = 0
    for k in range(scale.seeds):
        for name, _, weights, mac_capacity, burst in PAPER_WORKLOADS:
            capacity = mac_capacity * scale.speedup
            for rho in scale.rhos:
                load: dict[str, Any] = {
                    "mode": "open",
                    "duration_s": scale.duration_s,
                    "capacity_rps": capacity,
                    "arrival": (
                        bursty(rho * capacity, scale)
                        if burst
                        else {"process": "poisson", "rho": rho}
                    ),
                }
                for setup, extra in setups if block % 2 == 0 else reversed(setups):
                    points.append(
                        {
                            "label": f"s{k}-{name}-rho{round(rho * 100):03d}-{setup}",
                            "set": {
                                "seed": PAPER_SEED + k,
                                "load": load,
                                "workload.classes": classes(weights),
                                **extra,
                            },
                        }
                    )
                block += 1
    workloads = "; ".join(
        f"{name} ({text}, capacity {cap:g} req/s)" for name, text, _, cap, _ in PAPER_WORKLOADS
    )
    return {
        "suite": "paper-01",
        "description": (
            f"Phase 7 paper_01: gateway FIFO and WAAS (cost_weight {EVAL_COST_WEIGHT:g}, "
            f"max_bypass {PAIRED_MAX_BYPASS}, class-prior estimates) at max_in_flight "
            f"{OVERLOAD_CAP}, and no gateway, on four workloads: {workloads}. rho "
            f"{', '.join(f'{r:g}' for r in PAPER_RHOS)} of each capacity, {PAPER_SEEDS} held-out "
            f"seeds from {PAPER_SEED}, 1200 s windows (warm-up 120 s, cool-down 60 s trimmed). "
            f"mixb is Poisson in {BURST_CYCLES} cycles of {BURST_QUIET_S} s at "
            f"{BURST_QUIET_X:g}x the mean rate then {BURST_PEAK_S} s at {BURST_PEAK_X:g}x; its "
            "rho is in the label. Each (seed, workload, rho) block runs its setups back to back "
            "in alternating order, against one FCFS vLLM started with "
            f"--long-prefill-token-threshold {TUNING_THRESHOLD} --gpu-memory-utilization "
            f"{PAPER_KV:g}. Generated by scripts/matrix_suites.py; edit that, not this file."
        ),
        "base": "../configs/baseline/e07.yaml",
        "set": paper_common("configs/output_priors/mixed.json", scale),
        "points": points,
    }


TRACE_WINDOWS = ("steady", "bursty")
TRACE_RHO = 0.85
TRACE_CAPACITY = 0.1
# The classes of configs/suites/capacity_azure_conv.yaml: thresholds as in
# scripts/azure_trace.py, lengths unused because the trace supplies them.
TRACE_CLASSES: list[dict[str, Any]] = [
    {
        "name": "long_context",
        "match": {"prompt_min": 2048},
        **{k: v for k, v in CLASSES["long_context"].items() if k != "prompt"},
        "prompt": {"distribution": "fixed", "tokens": 2048},
    },
    {
        "name": "generation_heavy",
        "match": {"output_min": 256},
        **{k: v for k, v in CLASSES["generation_heavy"].items() if k != "output"},
        "output": {"distribution": "fixed", "tokens": 512},
    },
    {"name": "interactive", **CLASSES["interactive"]},
]


def paper_01_trace(scale: PaperScale = PAPER) -> dict[str, Any]:
    """The paper_01 setups replaying both Azure trace windows at rho 0.85 of the trace's
    capacity. A window's arrivals and lengths are fixed, so one seed."""
    setups = PAPER_SETUPS
    points = []
    for j, window in enumerate(TRACE_WINDOWS):
        trace = f"configs/traces/azure-conv-2023-{window}.csv"
        raw = replay_rate(Replay(process="replay", trace=str(EXPERIMENTS.parent / trace)))
        time_scale = round(TRACE_RHO * TRACE_CAPACITY * scale.speedup / raw, 6)
        for setup, extra in setups if j % 2 == 0 else reversed(setups):
            points.append(
                {
                    "label": f"{window}-{setup}",
                    "set": {
                        "load": {
                            "mode": "open",
                            "duration_s": scale.trace_duration_s,
                            "arrival": {
                                "process": "replay",
                                "trace": trace,
                                "time_scale": time_scale,
                            },
                        },
                        "workload": {"trace": trace, "classes": TRACE_CLASSES},
                        **extra,
                    },
                }
            )
    return {
        "suite": "paper-01-trace",
        "description": (
            "Phase 7 trace replay: the paper_01 setups (azure-conv class priors) on the steady "
            "and bursty windows of the Azure LLM inference trace 2023 (conversation, "
            f"configs/traces/), each slowed to rho {TRACE_RHO:g} of the trace's capacity "
            f"({TRACE_CAPACITY:g} req/s, capacity-azure-conv). 150 requests over about 1765 s "
            "in an 1800 s window (warm-up 120 s, cool-down 60 s trimmed). Each window runs its "
            "setups back to back in alternating order, on the paper_01 server. Generated by "
            "scripts/matrix_suites.py; edit that, not this file."
        ),
        "base": "../configs/baseline/e07.yaml",
        "set": {
            **paper_common("configs/output_priors/azure-conv.json", scale),
            "seed": PAPER_SEED,
        },
        "points": points,
    }


def paper_suite_files() -> list[tuple[Path, dict[str, Any]]]:
    mock = EXPERIMENTS / "mock"
    return [
        (EXPERIMENTS / "paper_01.yaml", paper_01()),
        (EXPERIMENTS / "paper_01_trace.yaml", paper_01_trace()),
        (mock / "paper_01.yaml", mock_description(paper_01(MOCK))),
        (mock / "paper_01_trace.yaml", mock_description(paper_01_trace(MOCK))),
    ]


def mock_description(body: dict[str, Any]) -> dict[str, Any]:
    """A mock suite sits one folder deeper, and says what it is not."""
    return {
        **body,
        "description": (
            f"CPU rehearsal of {body['suite']} for `make reproduce-mock`: the in-package mock "
            f"server on port 8001, one seed at rho {', '.join(f'{r:g}' for r in MOCK.rhos)}, "
            f"rates {MOCK.speedup:g}x the Mac's, {MOCK.duration_s:g} s windows "
            f"({MOCK.trace_duration_s:g} s for the trace). It checks the pipeline end to end; "
            "its numbers say nothing about vLLM. Generated by scripts/matrix_suites.py; edit "
            "that, not this file."
        ),
        "base": "../" + body["base"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--max-in-flight", type=int, required=True)
    args = parser.parse_args()
    for name, workload, weights, capacity, rhos, seeds in MATRICES:
        path = SUITES / f"{name.replace('-', '_')}.yaml"
        body = suite(name, workload, weights, capacity, rhos, seeds, args.max_in_flight)
        header = f"# Generated by scripts/matrix_suites.py --max-in-flight {args.max_in_flight}.\n"
        path.write_text(header + yaml.safe_dump(body, sort_keys=False, width=100))
        print(f"wrote {path.relative_to(SUITES.parent.parent)} ({len(body['points'])} points)")
    path = SUITES / "xcheck_vllm_priority.yaml"
    body = xcheck()
    path.write_text(
        "# Generated by scripts/matrix_suites.py.\n"
        + yaml.safe_dump(body, sort_keys=False, width=100)
    )
    print(f"wrote {path.relative_to(SUITES.parent.parent)} ({len(body['points'])} points)")
    for path, body in (
        (SUITES / "prefill_threshold.yaml", prefill_threshold(args.max_in_flight)),
        (SUITES / "waas_tuning.yaml", waas_tuning(args.max_in_flight)),
        (SUITES / "waas_paired.yaml", waas_paired(args.max_in_flight)),
        (SUITES / "threshold_paired.yaml", threshold_paired(args.max_in_flight)),
        (SUITES / "eval_mixed.yaml", eval_mixed(args.max_in_flight)),
        (SUITES / "xcheck_paired.yaml", xcheck_paired(args.max_in_flight)),
        (SUITES / "xcheck_control.yaml", xcheck_control(args.max_in_flight)),
        (SUITES / "cap_paired.yaml", cap_paired(args.max_in_flight)),
        (SUITES / "overload_mixed.yaml", overload_mixed(args.max_in_flight)),
        (SUITES / "kv_pressure.yaml", kv_pressure(args.max_in_flight)),
    ):
        header = f"# Generated by scripts/matrix_suites.py --max-in-flight {args.max_in_flight}.\n"
        path.write_text(header + yaml.safe_dump(body, sort_keys=False, width=100))
        print(f"wrote {path.relative_to(SUITES.parent.parent)} ({len(body['points'])} points)")
    for path, body in paper_suite_files():
        path.parent.mkdir(exist_ok=True)
        path.write_text(
            "# Generated by scripts/matrix_suites.py.\n"
            + yaml.safe_dump(body, sort_keys=False, width=100)
        )
        print(f"wrote {path.relative_to(SUITES.parent.parent)} ({len(body['points'])} points)")


if __name__ == "__main__":
    main()

"""The Baseline Performance Report (plan Phase 3 item 7) and the Phase 5 scheduler comparisons:
`baseline.md`, its figures and the fitted cost model, generated from suite manifests alone.

Rules:

- **Inputs** are the suite manifests under `<results_root>/_suites/` (`suites.load_suite_runs`).
  A suite with no manifest renders as "not yet run" with the command that runs it.
- **Reportability** (ADR-0009, ADR-0013): by default every run whose `Run.reportable` is False
  is excluded and listed with its reasons. With `dev=True` they are included, and a banner marks
  the report and every figure title as development results. Dev mode also falls back to the Mac
  dev suites (`dev-concurrency`, `dev-prompt-length`) when the study suite is absent.
- **Determinism:** the same inputs give byte-identical output. Nothing here reads the clock;
  every row is sorted; stale figures and cost models from an earlier build are removed.
- **Cost model:** prefill from the H3 fit; decode from per-rep TPOT P50 vs C over the
  concurrency sweep (the output-length sweep runs at a single C, so it cannot fit a slope).
  `cost_model.json` is written only when both fits exist.
- **Output-length prior:** per-class median output tokens of `matrix-mixed`, written as
  `output_prior.json` for the `class_prior` and `online` estimators.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from matplotlib.figure import Figure

from llmserve.analysis import paper, plots
from llmserve.analysis.breakdown import PHASES, class_breakdown, dispatch_cohorts
from llmserve.analysis.capacity import Capacity, capacity_points, find_capacity
from llmserve.analysis.hypotheses import (
    H2_CLASS,
    H5_SUITE,
    H6_SUITE,
    Verdict,
    h1,
    h2,
    h3,
    h4,
    h5,
    h6,
    interactive_ttft,
    prefill_fit,
    prefill_points,
)
from llmserve.analysis.policies import (
    MATCHED_MHZ,
    THRESHOLD_TAG,
    against_baseline,
    choose_cap,
    class_ttft,
    inflight_cap_table,
    matrix_requests,
    output_prior,
    paired,
    policy_summary,
    prefill_interference,
    slowdown_deciles,
    split_policy,
)
from llmserve.analysis.profile import Profile, kv_at_dispatch, profile
from llmserve.analysis.runs import MEASUREMENT_KIND, Run, latest_run
from llmserve.analysis.stats import Estimate, mean_ci
from llmserve.analysis.suites import SuiteRuns, load_suite_runs, suite_file_for, sweep_table
from llmserve.scheduler.estimators import CostModel, DecodeFit, PrefillFit, fit_decode

DEV_BANNER = "DEVELOPMENT RESULTS — not reportable (ADR-0009/0013)"

CONCURRENCY = ("concurrency-p128", "dev-concurrency")
CONCURRENCY_MIXED = ("concurrency-mixed",)
PROMPT_LENGTH = ("prompt-length", "dev-prompt-length")
OUTPUT_LENGTH = ("output-length",)
CAPACITY = (
    ("p128", "capacity-p128"),
    ("mixed", "capacity-mixed"),
    ("interactive", "capacity-interactive"),
    ("long-context-heavy", "capacity-long-context-heavy"),
    ("generation-heavy", "capacity-generation-heavy"),
    ("azure-conv trace", "capacity-azure-conv"),
)
BURSTY = ("bursty",)
PROFILE_P128 = ("profile-p128",)
PROFILE_MIXED = ("profile-mixed",)
H2_MIXED = ("h2-mixed",)
H2_HOMOGENEOUS = ("h2-interactive",)
INFLIGHT_CAP = ("inflight-cap",)
MATRICES = (
    ("mixed", "matrix-mixed"),
    ("interactive", "matrix-interactive"),
    ("long-context-heavy", "matrix-long-context-heavy"),
)
XCHECK = ("xcheck-vllm-priority",)
THRESHOLD = ("threshold-paired",)
WAAS_TUNING = ("waas-paired",)
PRIOR_SUITE = ("matrix-mixed",)
DEV_SUITES = frozenset({"dev-concurrency", "dev-prompt-length"})
BASELINE = tuple(f"e{n:02d}" for n in range(1, 8))
EXIT_SUCCESS_RATE = 0.99

SWEEP_METRICS = (
    "throughput.gen_toks_s",
    "latency.ttft_s.p50",
    "latency.ttft_s.p99",
    "latency.tpot_s.p50",
    "latency.tpot_s.p99",
)


@dataclass(frozen=True)
class Excluded:
    suite: str
    label: str
    run_id: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class Exhibit:
    """A figure or table in the report and the runs it was drawn from."""

    ref: str
    title: str
    suite_files: tuple[str, ...]
    runs: tuple[tuple[str, Run], ...]  # (point label, run)


class _Report:
    """One build: loaded suites, exclusions, and the exhibits written so far."""

    def __init__(
        self, root: Path, out_dir: Path, dev: bool, backend: str = MEASUREMENT_KIND
    ) -> None:
        self.root = root
        self.out_dir = out_dir
        self.dev = dev
        self.backend = backend
        self.excluded: list[Excluded] = []
        self.exhibits: list[Exhibit] = []
        self.baseline: list[tuple[str, Run]] = []  # E01–E07 shown, filled by _baseline_section
        self._suites: dict[str, SuiteRuns | None] = {}

    def suite(self, names: Sequence[str]) -> SuiteRuns | None:
        """The first of `names` with a manifest (dev suites only in dev mode), filtered."""
        for name in names:
            if name in DEV_SUITES and not self.dev:
                continue
            loaded = self._load(name)
            if loaded is not None:
                return loaded
        return None

    def run(self, names: Sequence[str]) -> Run | None:
        suite = self.suite(names)
        return suite.points[0].run if suite is not None and suite.points else None

    def missing(self, names: Sequence[str]) -> str:
        """Why `names` has nothing to show: not yet run, or no reportable points."""
        name = names[0]
        for candidate in names:
            loaded = self._suites.get(candidate)
            if loaded is not None and loaded.pending:
                return (
                    f"`{candidate}` is unfinished ({loaded.pending} points pending). "
                    f"Resume it with `llmserve suite {loaded.suite_file}`."
                )
            if loaded is not None:
                return f"`{candidate}` has no reportable runs (see Excluded runs)."
        return f"Not yet run. Run it with `llmserve suite {suite_file_for(name)}`."

    def title(self, text: str) -> str:
        return f"{DEV_BANNER}\n{text}" if self.dev else text

    def save(self, fig: Figure, name: str, suites: Iterable[SuiteRuns], title: str) -> str:
        ref = self.figure(fig, name)
        self.cite(ref, title, suites)
        return f"![{title}]({ref})"

    def figure(self, fig: Figure, name: str) -> str:
        figures = self.out_dir / "figures"
        figures.mkdir(parents=True, exist_ok=True)
        fig.savefig(figures / f"{name}.png", dpi=110, metadata={"Software": None})
        return f"figures/{name}.png"

    def cite(self, ref: str, title: str, suites: Iterable[SuiteRuns]) -> None:
        suites = list(suites)
        self.exhibits.append(
            Exhibit(
                ref=ref,
                title=title,
                suite_files=tuple(s.suite_file for s in suites),
                runs=tuple((p.label, p.run) for s in suites for p in s.points),
            )
        )

    def _load(self, name: str) -> SuiteRuns | None:
        if name not in self._suites:
            loaded = load_suite_runs(self.root, name)
            if loaded is not None and not self.dev:
                for point in loaded.points:
                    reasons = point.run.reasons_for(self.backend)
                    if reasons:
                        self.excluded.append(
                            Excluded(name, point.label, point.run.run_id, tuple(reasons))
                        )
                loaded = loaded.keep(lambda run: not run.reasons_for(self.backend))
            self._suites[name] = loaded
        return self._suites[name]


def build_report(
    results_root: Path,
    out_dir: Path,
    *,
    dev: bool = False,
    figures: Path | None = None,
    backend: str = MEASUREMENT_KIND,
) -> Path:
    """Write `baseline.md`, `figures/*.png` and (when fittable) `cost_model.json` to `out_dir`.
    With `figures` (`paper/figures.yaml`), also every paper figure it lists."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in sorted((out_dir / "figures").glob("*.png")):
        stale.unlink()
    (out_dir / "cost_model.json").unlink(missing_ok=True)
    (out_dir / "output_prior.json").unlink(missing_ok=True)

    r = _Report(results_root, out_dir, dev, backend=backend)
    concurrency = r.suite(CONCURRENCY)
    prompt = r.suite(PROMPT_LENGTH)
    verdicts = [
        h1(concurrency),
        h2(r.run(H2_MIXED), r.run(H2_HOMOGENEOUS)),
        h3(prompt),
        h4(r.suite(("matrix-mixed",))),
        h5(r.suite((H5_SUITE,))),
        h6(r.suite((H6_SUITE,))),
    ]
    model = _cost_model(prefill_fit(verdicts[2]), concurrency)
    body = [
        *_baseline_section(r),
        *_breakdown_section(r, prefill_fit(verdicts[2])),
        *_profile_section(r, prefill_fit(verdicts[2])),
        *_capacity_section(r, prefill_fit(verdicts[2])),
        *_concurrency_section(r, verdicts[0], prefill_fit(verdicts[2])),
        *_prompt_section(r, prompt, verdicts[2]),
        *_output_section(r),
        *_bursty_section(r),
        *_h2_section(r, verdicts[1]),
        *_cost_model_section(r, model),
        *_inflight_cap_section(r),
        *_scheduling_section(r, verdicts[3], model),
        *_threshold_section(r),
        *_tuning_section(r),
        *_output_prior_section(r),
        *(_paper_section(r, paper.load_figures(figures)) if figures is not None else []),
    ]
    lines = ["# Baseline performance report", ""]
    if dev:
        lines += [f"> **{DEV_BANNER}**", ""]
    lines += [
        f"Generated by `llmserve report` from `{results_root.name}/_suites/`.",
        "",
        *_verdict_section(verdicts),
        *body,
        *_excluded_section(r),
        *_provenance_section(r),
    ]
    path = out_dir / "baseline.md"
    path.write_text("\n".join(lines).rstrip("\n") + "\n")
    return path


# --- sections ---


def _paper_section(r: _Report, specs: dict[str, paper.FigureSpec]) -> list[str]:
    lines = ["## Paper figures", "", "Each figure is an entry of `paper/figures.yaml`.", ""]
    for name, spec in specs.items():
        lines += [f"### {name}", ""]
        suite = r.suite((spec.suite,))
        if suite is None or not suite.points:
            lines += [r.missing((spec.suite,)), ""]
            continue
        figure = paper.BUILDERS[spec.plot](suite, spec, r.title(spec.title))
        if figure is None:
            lines += [f"`{spec.suite}` has too few requests for this figure.", ""]
            continue
        lines += [r.save(figure, name, [suite], spec.title), ""]
    return lines


def _verdict_section(verdicts: Sequence[Verdict]) -> list[str]:
    lines = ["## Summary of hypotheses", "", "| ID | Hypothesis | Verdict | Evidence |"]
    lines.append("|---|---|---|---|")
    for v in verdicts:
        lines.append(f"| {v.id} | {v.statement} | **{v.status}** | {v.summary} |")
    lines.append("")
    lines.append(
        "Decision rules are fixed in `llmserve/analysis/hypotheses.py` and "
        "`llmserve/analysis/capacity.py` before any data exists (plan §5)."
    )
    return [*lines, ""]


def _baseline_section(r: _Report) -> list[str]:
    """E01–E07, run as plain benchmarks (`configs/baseline/`); the Phase 3 exit check needs
    each at 5 reps with ≥ 99% success."""
    lines = [
        "## Baseline experiments (E01–E07)",
        "",
        "| Exp | Load | Workload | Reps | Success ≥ 99% | TTFT P50 (ms) | TTFT P99 (ms) "
        "| TPOT P50 (ms) | gen tok/s |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    shown: list[tuple[str, Run]] = []
    for exp in BASELINE:
        run = latest_run(r.root, exp)
        if run is not None and not r.dev:
            reasons = run.reasons_for(r.backend)
            if reasons:
                r.excluded.append(Excluded("baseline", exp, run.run_id, tuple(reasons)))
                run = None
        if run is None:
            lines.append(
                f"| {exp} | — | — | — | — | Not yet run: "
                f"`llmserve benchmark configs/baseline/{exp}.yaml` | | | |"
            )
            continue
        shown.append((exp, run))
        cfg = run.config
        load = f"closed C={cfg.load.concurrency}" if cfg.load.mode == "closed" else "open"
        workload = ", ".join(c.name for c in cfg.workload.classes)
        rates = run.rep_metric("success_rate")
        ok = "yes" if rates and min(rates) >= EXIT_SUCCESS_RATE else "no"
        cells = [
            _est(mean_ci(run.rep_metric(metric)), scale, fmt)
            for metric, scale, fmt in (
                ("latency.ttft_s.p50", 1e3, ".1f"),
                ("latency.ttft_s.p99", 1e3, ".1f"),
                ("latency.tpot_s.p50", 1e3, ".2f"),
                ("throughput.gen_toks_s", 1.0, ".1f"),
            )
        ]
        lines.append(
            f"| {exp} | {load} | {workload} | {len(rates)} | {ok} | " + " | ".join(cells) + " |"
        )
    lines += ["", "Cells: across-rep mean [t-based 95% CI].", ""]
    r.baseline = shown
    if shown:
        r.exhibits.append(
            Exhibit(
                ref="table: baseline experiments",
                title="E01–E07",
                suite_files=tuple(f"configs/baseline/{exp}.yaml" for exp, _ in shown),
                runs=tuple(shown),
            )
        )
    return lines


def _breakdown_section(r: _Report, prefill: PrefillFit | None) -> list[str]:
    """Where the time goes in each E01–E07 workload class (plan Phase 4 item 4)."""
    lines = ["## Where the time goes (E01–E07)", ""]
    if not r.baseline:
        return [*lines, "No baseline experiments to break down.", ""]
    if prefill is None:
        return [*lines, "Needs the H3 prefill fit: run the prompt-length suite.", ""]
    frames = []
    for exp, run in r.baseline:
        frame = class_breakdown(run, prefill)
        frame.insert(0, "experiment", exp)
        frame.insert(0, "label", [f"{exp} {c}" for c in frame["workload_class"]])
        frames.append(frame)
    table = pd.concat(frames, ignore_index=True)
    lines += [
        "Mean seconds per measured request, by phase. Server wait is dispatch to first token "
        "minus the unloaded prefill the H3 fit predicts: time in vLLM's queue plus prefill "
        "slowed by sharing steps with running decodes. The phases add up to the mean E2E.",
        "",
        "| Exp | Class | n | Gateway wait (s) | Server wait (s) | Prefill (s) | Decode (s) "
        "| E2E (s) | Server wait share |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in table.itertuples(index=False):
        e2e = sum(getattr(row, p) for p in PHASES)
        share = row.server_wait_s / e2e if e2e > 0 else math.nan
        lines.append(
            f"| {row.experiment} | {row.workload_class} | {row.n} | "
            f"{row.gateway_wait_s:.3f} | {row.server_wait_s:.3f} | {row.prefill_s:.3f} | "
            f"{row.decode_s:.3f} | {e2e:.3f} | {_num(100 * share, '.1f')}% |"
        )
    title = r.title("Where the time goes: mean seconds per request by phase (E01–E07)")
    ref = r.figure(plots.time_breakdown(table, title=title), "time_breakdown")
    r.exhibits.append(
        Exhibit(
            ref=ref,
            title=title,
            suite_files=tuple(f"configs/baseline/{exp}.yaml" for exp, _ in r.baseline),
            runs=tuple(r.baseline),
        )
    )
    return [*lines, "", f"![{title}]({ref})", ""]


def _profile_section(r: _Report, prefill: PrefillFit | None) -> list[str]:
    """What vLLM and the Mac did under load (plan Phase 4 items 1 to 3): vLLM's own split of
    each request, GPU activity, power, energy per token and thermal pressure."""
    lines = ["## Engine and power profile", ""]
    suites = [s for s in (r.suite(PROFILE_P128), r.suite(PROFILE_MIXED)) if s and s.points]
    if not suites:
        return [*lines, r.missing(PROFILE_P128), "", r.missing(PROFILE_MIXED), ""]
    lines += [
        "One repetition per point, whole reps (warm-up and cool-down included). Queue, prefill "
        "and decode are vLLM's own per-request means; tokens per step is its mean batch. GPU "
        "active is 1 − idle ratio, which reads high during memory-bound decode too. Energy is "
        "CPU + GPU + ANE over the rep, idle time included, per generated token. Throttled is the "
        "share of samples with thermal pressure above Nominal.",
        "",
        "| Suite | Point | Rate (req/s) | Finished | vLLM queue (s) | vLLM prefill (s) "
        "| vLLM decode (s) | Tokens/step | Mean running | Peak KV | GPU active | GPU MHz "
        "| Power (W) | J/token | Throttled |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    profiles: dict[str, list[tuple[float | None, Profile]]] = {}
    for suite in suites:
        for point in suite.points:
            p = profile(point.run)
            rate = getattr(point.run.config.load.arrival, "rate", None) or point.value
            profiles.setdefault(suite.suite, []).append((rate, p))
            lines.append(f"| {suite.suite} | {point.label} | {_num(rate)} | {_profile_row(p)} |")
        r.cite(
            f"table: engine and power profile ({suite.suite})", "Engine and power profile", [suite]
        )
    lines.append("")

    p128 = [(rate, p) for rate, p in profiles.get("profile-p128", []) if p.power is not None]
    if p128:
        table = pd.DataFrame(
            [
                {
                    "rate_rps": rate,
                    "gpu_active": p.power.gpu_active,
                    "joules_per_token": p.power.joules_per_token,
                }
                for rate, p in p128
                if p.power is not None
            ]
        )
        title = "GPU activity and energy per output token vs offered rate (128/128)"
        fig = plots.profile_vs_rate(table, title=r.title(title))
        lines += [r.save(fig, "profile_vs_rate", suites[:1], title), ""]

    mixed = r.suite(PROFILE_MIXED)
    if mixed is not None and mixed.points:
        run = mixed.points[0].run
        server, power = run.server(), run.power()
        server = server[server["rep"] == 0] if len(server) else server
        power = power[power["rep"] == 0] if len(power) else power
        title = "The mixed profile run over time, rep 0"
        fig = plots.profile_timeline(server, power, title=r.title(title))
        lines += [r.save(fig, "profile_timeline", [mixed], title), ""]
        title = "TTFT vs KV cache used at dispatch (mixed)"
        fig = plots.kv_vs_ttft(kv_at_dispatch(run), title=r.title(title))
        lines += [r.save(fig, "kv_vs_ttft", [mixed], title), ""]
        lines += _mixed_split(run, profiles["profile-mixed"][0][1], prefill)
    return lines


def _profile_row(p: Profile) -> str:
    e, w = p.engine, p.power
    cells = [
        _num(e and e.finished),
        _num(e and e.queue_s, ".2f"),
        _num(e and e.prefill_s, ".2f"),
        _num(e and e.decode_s, ".1f"),
        _num(e and e.tokens_per_step, ".1f"),
        _num(p.running_mean, ".1f"),
        f"{_num(100 * p.kv_peak, '.0f')}%",
        f"{_num(w and 100 * w.gpu_active, '.0f')}%",
        _num(w and w.gpu_freq_mhz, ".0f"),
        _num(w and w.power_w, ".1f"),
        _num(w and w.joules_per_token, ".2f"),
        f"{_num(w and 100 * w.throttled_share, '.0f')}%",
    ]
    return " | ".join(cells)


def _mixed_split(run: Run, p: Profile, prefill: PrefillFit | None) -> list[str]:
    """The mixed run's per-class breakdown, with its server wait split by vLLM's own means."""
    if prefill is None:
        return []
    table = class_breakdown(run, prefill)
    lines = [
        "Where the time goes in the mixed profile run, by class (mean seconds per measured "
        "request, as in the E01–E07 breakdown):",
        "",
        "| Class | n | Server wait (s) | Prefill (s) | Decode (s) | E2E (s) |",
        "|---|---|---|---|---|---|",
    ]
    for row in table.itertuples(index=False):
        e2e = sum(getattr(row, ph) for ph in PHASES)
        lines.append(
            f"| {row.workload_class} | {row.n} | {row.server_wait_s:.2f} | {row.prefill_s:.2f} "
            f"| {row.decode_s:.1f} | {e2e:.1f} |"
        )
    lines.append("")
    if p.engine is not None and len(table):
        n = table["n"].to_numpy(dtype=float)
        to_first = ((table["server_wait_s"] + table["prefill_s"]).to_numpy() * n).sum() / n.sum()
        unloaded = (table["prefill_s"].to_numpy() * n).sum() / n.sum()
        e = p.engine
        outside = to_first - e.queue_s - e.prefill_s
        lines += [
            f"Across classes, dispatch to first token averages {to_first:.2f} s, of which the "
            f"unloaded prefill fit accounts for {unloaded:.2f} s. vLLM counts {e.queue_s:.2f} s "
            f"in its waiting queue and {e.prefill_s:.2f} s from scheduling to first token, "
            "which includes prefill slowed by sharing steps with running decodes. The remaining "
            f"{outside:.2f} s is outside vLLM's request timers (HTTP, tokenization, streaming) "
            "or the difference between vLLM's whole-rep means and the measured window.",
            "",
        ]
    return lines


def _capacity_section(r: _Report, prefill: PrefillFit | None) -> list[str]:
    lines = [
        "## Capacity (ρ = 1)",
        "",
        "The queueing test was amended in October 2026 to compare slowdown (TTFT ÷ the H3 fit's "
        "unloaded TTFT for the prompt length) instead of raw TTFT, because at low rates a "
        "heterogeneous prompt mix moves the raw median of each third with whichever long "
        "prompts land in it.",
        "",
        "| Workload | ρ = 1 (req/s) | Bracketed | Note |",
    ]
    lines.append("|---|---|---|---|")
    details: list[str] = []
    for workload, name in CAPACITY:
        suite = r.suite((name,))
        if suite is None or not suite.points:
            lines.append(f"| {workload} | — | — | {r.missing((name,))} |")
            continue
        cap = find_capacity(capacity_points(suite, prefill))
        r.cite(f"table: capacity ({workload})", f"Capacity evidence, {workload}", [suite])
        rate = f"{cap.rate_rps:g}" if cap.rate_rps is not None else "—"
        lines.append(f"| {workload} | {rate} | {'yes' if cap.bracketed else 'no'} | {cap.note} |")
        details += _capacity_evidence(workload, cap)
    return [*lines, "", *details]


def _capacity_evidence(workload: str, cap: Capacity) -> list[str]:
    lines = [
        f"**{workload}:** per offered rate (sustained iff completion ratio ≥ 0.95 and slowdown "
        "growth ≤ 2, raw TTFT growth without a prefill fit).",
        "",
        "| Offered (req/s) | Arrived (req/s) | Achieved (req/s) | Completion ratio "
        "| TTFT growth | Slowdown growth | Sustained |",
        "|---|---|---|---|---|---|---|",
    ]
    for e in cap.evidence:
        p = e.point
        lines.append(
            f"| {p.offered_rps:g} | {p.arrived_rps:.3g} | {p.achieved_rps:.3g} "
            f"| {e.completion_ratio:.3f} "
            f"| {_num(p.ttft_growth, '.2f')} | {_num(p.slowdown_growth, '.2f')} "
            f"| {'yes' if e.sustained else 'no'} |"
        )
    return [*lines, ""]


def _concurrency_section(r: _Report, verdict: Verdict, prefill: PrefillFit | None) -> list[str]:
    lines = ["## Concurrency sweep (H1)", ""]
    for names, workload in ((CONCURRENCY, "128/128"), (CONCURRENCY_MIXED, "mixed")):
        s = r.suite(names)
        lines += [f"### {workload}", ""]
        if s is None or not s.points:
            lines += [r.missing(names), ""]
            continue
        table = sweep_table(s, SWEEP_METRICS)
        lines += _sweep_markdown(table, "C")
        title = f"Latency vs concurrency ({workload}, {s.suite})"
        lines.append(
            r.save(
                plots.latency_vs_concurrency(table, title=r.title(title)),
                f"latency_vs_concurrency_{s.suite}",
                [s],
                title,
            )
        )
        title = f"Throughput vs concurrency ({workload}, {s.suite})"
        lines += [
            "",
            r.save(
                plots.throughput_vs_concurrency(table, title=r.title(title)),
                f"throughput_vs_concurrency_{s.suite}",
                [s],
                title,
            ),
            "",
        ]
        if workload == "128/128":
            lines += _cohort_section(r, s, prefill)
    e = verdict.evidence
    lines += [
        f"H1: **{verdict.status}**. {verdict.summary} "
        f"(plateau C = {_num(e.get('plateau_c'))}, knee C = {_num(e.get('knee_c'))})",
        "",
    ]
    return lines


def _cohort_section(r: _Report, suite: SuiteRuns, prefill: PrefillFit | None) -> list[str]:
    """Why closed-loop TTFT far exceeds one prompt's prefill (plan Phase 4 item 3)."""
    lines = ["#### Why TTFT exceeds one prompt's prefill", ""]
    if prefill is None:
        return [*lines, "Needs the H3 prefill fit: run the prompt-length suite.", ""]
    lines += [
        "Requests dispatched within 0.25 s of each other form a cohort. In a closed loop with "
        "fixed lengths, the C requests finish together and are replaced together, so vLLM "
        "prefills the cohort as one batch and each member's TTFT is the prefill of the whole "
        "cohort. vLLM's step budget (`max_num_batched_tokens`) caps a batch, so larger C splits "
        "into cohorts of at most budget ÷ prompt length.",
        "",
        "| C | Cohorts | Median size | Median cohort prompt tokens | Fit: one prompt (s) "
        "| Fit: whole cohort (s) | Dispatch to first token, P50 (s) |",
        "|---|---|---|---|---|---|---|",
    ]
    for point in suite.points:
        cohorts = dispatch_cohorts(point.run)
        if cohorts.empty:
            continue
        tokens = float(cohorts["prompt_tokens"].median())
        one = float((cohorts["prompt_tokens"] / cohorts["size"]).median())
        lines.append(
            f"| {_num(point.value)} | {len(cohorts)} | {_num(float(cohorts['size'].median()))} "
            f"| {tokens:.0f} | {prefill.predict(one):.2f} | {prefill.predict(tokens):.2f} "
            f"| {float(cohorts['ttft_s'].median()):.2f} |"
        )
    r.cite("table: dispatch cohorts (128/128)", "Dispatch cohorts vs TTFT", [suite])
    return [*lines, ""]


def _prompt_section(r: _Report, suite: SuiteRuns | None, verdict: Verdict) -> list[str]:
    lines = ["## Prompt length vs TTFT (H3)", ""]
    if suite is None or not suite.points:
        return [*lines, r.missing(PROMPT_LENGTH), ""]
    fit = prefill_fit(verdict)
    title = f"TTFT vs prompt length at C = 1 ({suite.suite})"
    lines.append(
        r.save(
            plots.prompt_length_ttft(prefill_points(suite), fit, title=r.title(title)),
            f"prompt_length_ttft_{suite.suite}",
            [suite],
            title,
        )
    )
    lines.append("")
    if fit is not None:
        lines += [
            f"Fit: TTFT ≈ {_poly(fit.a, fit.b, fit.c)} s "
            f"(R² = {fit.r2:.4f}, n = {fit.n} requests).",
            "",
        ]
    lines += [f"H3: **{verdict.status}**. {verdict.summary}", ""]
    return lines


def _output_section(r: _Report) -> list[str]:
    lines = ["## Output length vs TPOT (C = 8)", ""]
    suite = r.suite(OUTPUT_LENGTH)
    if suite is None or not suite.points:
        return [*lines, r.missing(OUTPUT_LENGTH), ""]
    r.cite("table: output length vs TPOT", "Output length vs TPOT", [suite])
    return [*lines, *_sweep_markdown(sweep_table(suite, SWEEP_METRICS), "output tokens")]


def _bursty_section(r: _Report) -> list[str]:
    lines = ["## Bursty arrivals", ""]
    suite = r.suite(BURSTY)
    if suite is None or not suite.points:
        return [*lines, r.missing(BURSTY), ""]
    run = suite.points[0].run
    requests, server = run.requests(), run.server()
    if not requests.empty:
        requests = requests[requests["rep"] == 0]
    if not server.empty:
        server = server[server["rep"] == 0]
    title = f"Bursty arrivals over time, rep 0 ({run.run_id})"
    lines.append(
        r.save(
            plots.bursty_timeseries(requests, server, title=r.title(title)),
            "bursty_timeseries",
            [suite],
            title,
        )
    )
    if server.empty:
        lines += ["", "No server `/metrics` samples: queue depth and KV usage are empty."]
    return [*lines, ""]


def _h2_section(r: _Report, verdict: Verdict) -> list[str]:
    lines = ["## Head-of-line blocking (H2)", ""]
    mixed_suite, homo_suite = r.suite(H2_MIXED), r.suite(H2_HOMOGENEOUS)
    mixed, homo = r.run(H2_MIXED), r.run(H2_HOMOGENEOUS)
    for names, run in ((H2_MIXED, mixed), (H2_HOMOGENEOUS, homo)):
        if run is None:
            lines += [f"`{names[0]}`: {r.missing(names)}", ""]
    if mixed is None or homo is None or mixed_suite is None or homo_suite is None:
        return [*lines, f"H2: **{verdict.status}**. {verdict.summary}", ""]
    title = f"TTFT CDF of {H2_CLASS} requests: mixed vs homogeneous workload"
    samples = {"mixed": interactive_ttft(mixed), "homogeneous": interactive_ttft(homo)}
    lines.append(
        r.save(
            plots.ttft_cdf(samples, title=r.title(title)),
            "h2_ttft_cdf",
            [mixed_suite, homo_suite],
            title,
        )
    )
    lines.append("")
    e = verdict.evidence
    if "p95" in e:
        lines += [
            "| Percentile | Mixed (ms) | Homogeneous (ms) | Δ (ms) | 95% CI of Δ (ms) |",
            "|---|---|---|---|---|",
        ]
        for q in ("p95", "p99"):
            d = e[q]
            lines.append(
                f"| {q.upper()} | {d['mixed_s'] * 1e3:.1f} | {d['homogeneous_s'] * 1e3:.1f} "
                f"| {d['diff_s'] * 1e3:+.1f} | {d['ci_lo_s'] * 1e3:+.1f} to "
                f"{d['ci_hi_s'] * 1e3:+.1f} |"
            )
        lines.append("")
        lines.append(
            f"Requests: {e['n_mixed']} mixed, {e['n_homogeneous']} homogeneous; bootstrap "
            f"B = {e['bootstrap']['resamples']}, seed {e['bootstrap']['seed']}."
            + (" P99 is indicative (< 1,000 requests)." if e["p99_indicative"] else "")
        )
        lines.append("")
    by_class = mixed.requests()
    keep = by_class[by_class["ok"] & by_class["in_window"]]
    per_class = {
        f"mixed: {name}": group["ttft_s"].dropna().to_numpy()
        for name, group in sorted(keep.groupby("workload_class"), key=lambda kv: str(kv[0]))
    }
    per_class[f"homogeneous: {H2_CLASS}"] = samples["homogeneous"]
    title = "TTFT CDF per workload class (h2-mixed and h2-interactive)"
    lines.append(
        r.save(
            plots.ttft_cdf(per_class, title=r.title(title)),
            "ttft_cdf_workloads",
            [mixed_suite, homo_suite],
            title,
        )
    )
    return [*lines, "", f"H2: **{verdict.status}**. {verdict.summary}", ""]


def _cost_model(prefill: PrefillFit | None, concurrency: SuiteRuns | None) -> CostModel | None:
    decode = _decode_fit(concurrency)
    return None if prefill is None or decode is None else CostModel(prefill, decode)


def _cost_model_section(r: _Report, model: CostModel | None) -> list[str]:
    lines = ["## Cost model", ""]
    if model is None:
        return [*lines, "Not fitted: needs the H3 prefill fit and the concurrency sweep.", ""]
    model.save(r.out_dir / "cost_model.json")
    prefill, decode = model.prefill, model.decode
    return [
        *lines,
        f"Prefill: TTFT ≈ {_poly(prefill.a, prefill.b, prefill.c)} s (R² = {prefill.r2:.4f}).",
        f"Decode: TPOT ≈ {decode.d0:.4g} {decode.d1:+.4g}·B s (R² = {decode.r2:.4f}, "
        f"n = {decode.n} rep points).",
        "",
        "Written to `cost_model.json`.",
        "",
    ]


def _inflight_cap_section(r: _Report) -> list[str]:
    lines = ["## In-flight cap (Phase 5)", ""]
    suite = r.suite(INFLIGHT_CAP)
    if suite is None or not suite.points:
        return [*lines, r.missing(INFLIGHT_CAP), ""]
    table = inflight_cap_table(suite)
    classes = sorted(c.removeprefix("ttft_p95_") for c in table if c.startswith("ttft_p95_"))
    lines += [
        "FIFO behind the gateway; the largest swept cap stands for uncapped. Wait is gateway "
        "wait (dispatch − arrival) of the measured requests.",
        "",
        "| Cap | Reps | Gen tok/s | Wait P50 (s) | Wait max (s) | E2E P95 (s) | "
        + " | ".join(f"TTFT P95 {c} (s)" for c in classes)
        + " |",
        "|---|---|---|---|---|---|" + "---|" * len(classes),
    ]
    for row in table.itertuples():
        cells = [f"{getattr(row, f'ttft_p95_{c}'):.1f}" for c in classes]
        lines.append(
            f"| {row.cap} | {row.reps} | {row.gen_toks_s:.1f} | {row.wait_p50_s:.1f} "
            f"| {row.wait_max_s:.1f} | {row.e2e_p95_s:.1f} | " + " | ".join(cells) + " |"
        )
    cap = choose_cap(table)
    title = "Throughput and TTFT P95 vs in-flight cap (inflight-cap)"
    lines += [
        "",
        r.save(plots.inflight_cap(table, title=r.title(title)), "inflight_cap", [suite], title),
        "",
        "Smallest cap with ≥ 95% of the largest cap's generated tok/s: "
        + (f"**{cap}**." if cap is not None else "none (needs two caps)."),
        "",
    ]
    return lines


def _scheduling_section(r: _Report, verdict: Verdict, model: CostModel | None) -> list[str]:
    lines = [
        "## Scheduling baselines (H4)",
        "",
        "Each (ρ, policy) cell pools the measured requests of its seeds. Goodput uses the "
        "workload's SLOs, which are still placeholders. Max wait is the longest gateway wait.",
        "",
    ]
    for workload, name in MATRICES:
        suite = r.suite((name,))
        lines += [f"### {workload}", ""]
        if suite is None or not suite.points:
            lines += [r.missing((name,)), ""]
            continue
        requests = matrix_requests(suite)
        ttft = class_ttft(requests)
        lines += _policy_table(policy_summary(suite), ttft)
        r.cite(f"table: policies ({workload})", f"Policy comparison, {workload}", [suite])
        interference = prefill_interference(suite)
        if not interference.empty:
            lines += _interference_table(interference)
            r.cite(
                f"table: prefill interference ({workload})",
                f"Prefill interference, {workload}",
                [suite],
            )
        title = f"TTFT P95 per class and policy ({name})"
        lines += [
            r.save(
                plots.policy_ttft_bars(ttft, title=r.title(title)), f"ttft_{name}", [suite], title
            ),
            "",
        ]
        if model is None:
            lines += ["Slowdown needs the cost model (see Cost model).", ""]
            continue
        title = f"Slowdown by request-size decile ({name})"
        figure = plots.slowdown_by_decile(slowdown_deciles(requests, model), title=r.title(title))
        lines += [r.save(figure, f"slowdown_{name}", [suite], title), ""]
    lines += _xcheck_section(r)
    e = verdict.evidence.get("per_rho", {})
    rows = [(rho, d) for rho, d in sorted(e.items()) if "diff_s" in d]
    if rows:
        lines += [
            "| ρ | SPF P95 (s) | FIFO P95 (s) | Δ (s) | 95% CI of Δ (s) | Requests (SPF, FIFO) |",
            "|---|---|---|---|---|---|",
        ]
        for rho, d in rows:
            lines.append(
                f"| {rho:g} | {d['spf_s']:.2f} | {d['fifo_s']:.2f} | {d['diff_s']:+.2f} "
                f"| {d['ci_lo_s']:+.2f} to {d['ci_hi_s']:+.2f} | {d['n_spf']}, {d['n_fifo']} |"
            )
        lines.append("")
    return [*lines, f"H4: **{verdict.status}**. {verdict.summary}", ""]


def _policy_table(summary: pd.DataFrame, ttft: pd.DataFrame) -> list[str]:
    classes = sorted(ttft["workload_class"].unique()) if not ttft.empty else []
    lines = [
        "| ρ | Policy | Runs | Gen tok/s | Goodput (req/s) | Max wait (s) | GPU MHz | "
        + " | ".join(f"{c} TTFT P50 / P95 / P99 (s)" for c in classes)
        + " |",
        "|---|---|---|---|---|---|---|" + "---|" * len(classes),
    ]
    by_cell = {(row.rho, row.policy, row.workload_class): row for row in ttft.itertuples()}
    for row in summary.itertuples():
        cells = []
        for c in classes:
            t = by_cell.get((row.rho, row.policy, c))
            cells.append("—" if t is None else f"{t.p50:.1f} / {t.p95:.1f} / {t.p99:.1f}")
        lines.append(
            f"| {row.rho:g} | {row.policy} | {row.runs} | {_num(row.gen_toks_s, '.1f')} "
            f"| {_num(row.goodput_s, '.3f')} | {_num(row.max_wait_s, '.1f')} "
            f"| {_num(row.gpu_mhz, '.0f')} | " + " | ".join(cells) + " |"
        )
    return [*lines, ""]


def _threshold_section(r: _Report) -> list[str]:
    """FIFO on the mixed workload against vLLM's long-prefill token threshold (ADR-0014)."""
    lines = [
        "## Long-prefill threshold (ADR-0014)",
        "",
        "FIFO behind the gateway on the mixed workload, against a vLLM started with "
        "`--long-prefill-token-threshold` T. `fifo@lptT` is threshold T; plain `fifo` is unset. "
        "Each seed runs both thresholds back to back, in alternating order from seed to seed, "
        "so a run is compared with the unset run beside it.",
        "",
    ]
    suite = r.suite(THRESHOLD)
    if suite is None or not suite.points:
        return [*lines, r.missing(THRESHOLD), ""]
    requests = matrix_requests(suite)
    ttft = class_ttft(requests)
    lines += _policy_table(policy_summary(suite), ttft)
    r.cite("table: long-prefill threshold", "Long-prefill threshold", [suite])
    lines += _paired_table(paired(suite, "fifo", "interactive"), "fifo")
    diffs = against_baseline(requests, "fifo")
    if not diffs.empty:
        lines += [
            "TTFT P95 against the unset threshold at the same ρ, with 95% bootstrap CIs:",
            "",
            "| ρ | Threshold | Class | P95 (s) | Unset P95 (s) | Δ (s) | 95% CI of Δ (s) |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in diffs.itertuples():
            lines.append(
                f"| {row.rho:g} | {_threshold(row.policy)} | {row.workload_class} "
                f"| {row.value:.1f} | {row.base:.1f} | {row.diff:+.1f} "
                f"| {row.lo:+.1f} to {row.hi:+.1f} |"
            )
        lines.append("")
    interference = prefill_interference(suite, by=("rho", "policy"))
    if not interference.empty:
        lines += [
            "Interactive server TTFT by the long-context prompt tokens still prefilling at "
            "dispatch:",
            "",
            "| ρ | Threshold | Tokens ahead | Requests | Share | Server TTFT P50 (s) | P95 (s) |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in interference.itertuples():
            lines.append(
                f"| {row.rho:g} | {_threshold(row.policy)} | {row.bucket} | {row.n} "
                f"| {row.share:.0%} | {row.p50:.1f} | {row.p95:.1f} |"
            )
        lines.append("")
    title = "TTFT P95 per class and long-prefill threshold (threshold-paired)"
    figure = plots.policy_ttft_bars(ttft, title=r.title(title))
    return [*lines, r.save(figure, "ttft_threshold-paired", [suite], title), ""]


def _tuning_section(r: _Report) -> list[str]:
    """WAAS settings against FIFO, run back to back per tuning seed (ADR-0014)."""
    lines = [
        "## WAAS tuning (ADR-0014)",
        "",
        "FIFO and WAAS settings behind the gateway on the mixed workload, against a vLLM started "
        "with `--long-prefill-token-threshold` 256, with class-prior output estimates. Each "
        "tuning seed runs its policies back to back, in alternating order from seed to seed, so "
        "a run is compared with the FIFO run beside it. The sustained GPU clock of the fanless "
        "Mac varies about 20% from run to run, and at ρ 0.95 that moves the tail more than "
        "most settings do.",
        "",
    ]
    suite = r.suite(WAAS_TUNING)
    if suite is None or not suite.points:
        return [*lines, r.missing(WAAS_TUNING), ""]
    requests = matrix_requests(suite)
    ttft = class_ttft(requests)
    lines += _policy_table(policy_summary(suite), ttft)
    r.cite("table: WAAS tuning", "WAAS tuning", [suite])
    baseline = next((p for p in requests["policy"].unique() if split_policy(p)[0] == "fifo"), None)
    if baseline:
        lines += _paired_table(paired(suite, baseline, "interactive"), baseline)
    title = "TTFT P95 per class and WAAS setting (waas-paired)"
    figure = plots.policy_ttft_bars(ttft, title=r.title(title))
    return [*lines, r.save(figure, "ttft_waas-paired", [suite], title), ""]


def _paired_table(runs: pd.DataFrame, baseline: str) -> list[str]:
    if runs.empty:
        return []
    lines = [
        f"Interactive TTFT P95 per run, and its difference from `{baseline}` at the same ρ and "
        f"seed. † marks a pair whose GPU clocks differ by more than {MATCHED_MHZ:.0f} MHz, "
        "where the clock may explain the difference:",
        "",
        f"| ρ | Seed | Policy | GPU MHz | Δ MHz | P95 (s) | Δ vs `{baseline}` (s) |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in runs.itertuples():
        mark = " †" if abs(row.mhz_gap) > MATCHED_MHZ else ""
        lines.append(
            f"| {row.rho:g} | {row.seed} | {row.policy} | {_num(row.gpu_mhz, '.0f')} "
            f"| {_num(row.mhz_gap, '+.0f')}{mark} | {row.ttft:.1f} | {_num(row.diff, '+.1f')} |"
        )
    return [*lines, ""]


def _threshold(policy: str) -> str:
    _, _, threshold = policy.partition(THRESHOLD_TAG)
    return threshold or "unset"


def _interference_table(frame: pd.DataFrame) -> list[str]:
    lines = [
        "Interactive server TTFT (dispatch to first token, all policies pooled) by the "
        "long-context prompt tokens still prefilling at dispatch:",
        "",
        "| ρ | Long-context tokens ahead | Requests | Share | Server TTFT P50 (s) | P95 (s) |",
        "|---|---|---|---|---|---|",
    ]
    for row in frame.itertuples():
        lines.append(
            f"| {row.rho:g} | {row.bucket} | {row.n} | {row.share:.0%} "
            f"| {row.p50:.1f} | {row.p95:.1f} |"
        )
    return [*lines, ""]


def _output_prior_section(r: _Report) -> list[str]:
    lines = ["## Output-length prior", ""]
    suite = r.suite(PRIOR_SUITE)
    prior = output_prior(suite) if suite is not None else {}
    if suite is None or not prior:
        return [*lines, r.missing(PRIOR_SUITE), ""]
    (r.out_dir / "output_prior.json").write_text(json.dumps(prior, indent=2, sort_keys=True) + "\n")
    r.cite("table: output-length prior", "Output-length prior", [suite])
    return [
        *lines,
        f"Median output tokens per class over every ok request of `{suite.suite}`, the history "
        "the `class_prior` estimator reads:",
        "",
        "| Class | Median output tokens |",
        "|---|---|",
        *(f"| {cls} | {tokens} |" for cls, tokens in prior.items()),
        "",
        "Written to `output_prior.json`.",
        "",
    ]


def _xcheck_section(r: _Report) -> list[str]:
    """Gateway Priority (matrix-mixed) against vLLM's native priority (xcheck-vllm-priority)
    at the ρ values and seeds both ran."""
    lines = ["### vLLM native priority (cross-check)", ""]
    xcheck, mixed = r.suite(XCHECK), r.suite(("matrix-mixed",))
    if xcheck is None or not xcheck.points:
        return [*lines, r.missing(XCHECK), ""]
    native = matrix_requests(xcheck)
    gateway = matrix_requests(mixed) if mixed is not None else pd.DataFrame()
    if not gateway.empty:
        gateway = gateway[gateway["policy"] == "priority"]
        pairs = set(zip(native["rho"], native["seed"], strict=True))
        gateway = gateway[
            [(a, b) in pairs for a, b in zip(gateway["rho"], gateway["seed"], strict=True)]
        ]
    ttft = class_ttft(pd.concat([gateway, native], ignore_index=True))
    classes = sorted(ttft["workload_class"].unique())
    lines += [
        "| ρ | Policy | " + " | ".join(f"{c} TTFT P50 / P95 / P99 (s)" for c in classes) + " |",
        "|---|---|" + "---|" * len(classes),
    ]
    by_cell = {(row.rho, row.policy, row.workload_class): row for row in ttft.itertuples()}
    for rho, policy in dict.fromkeys(zip(ttft["rho"], ttft["policy"], strict=True)):
        cells = []
        for c in classes:
            t = by_cell.get((rho, policy, c))
            cells.append("—" if t is None else f"{t.p50:.1f} / {t.p95:.1f} / {t.p99:.1f}")
        lines.append(f"| {rho:g} | {policy} | " + " | ".join(cells) + " |")
    r.cite(
        "table: vLLM priority cross-check",
        "Gateway vs vLLM priority",
        [xcheck, *([mixed] if mixed else [])],
    )
    return [*lines, ""]


def _decode_fit(suite: SuiteRuns | None) -> DecodeFit | None:
    if suite is None:
        return None
    xs: list[float] = []
    ys: list[float] = []
    for point in suite.points:
        if point.value is None:
            continue
        values = point.run.rep_metric("latency.tpot_s.p50")
        xs += [point.value] * len(values)
        ys += values
    if len(set(xs)) < 2:
        return None
    return fit_decode(xs, ys)


def _excluded_section(r: _Report) -> list[str]:
    lines = ["## Excluded runs", ""]
    if r.dev:
        return [*lines, "None: development mode includes every run (see banner).", ""]
    if not r.excluded:
        return [*lines, "None.", ""]
    lines += ["| Suite | Point | Run | Reasons |", "|---|---|---|---|"]
    for e in sorted(r.excluded, key=lambda e: (e.suite, e.label, e.run_id)):
        lines.append(f"| {e.suite} | {e.label} | `{e.run_id}` | {'; '.join(e.reasons)} |")
    return [*lines, ""]


def _provenance_section(r: _Report) -> list[str]:
    lines = ["## Provenance", ""]
    if not r.exhibits:
        return [*lines, "No figures or tables.", ""]
    for fig in r.exhibits:
        lines += [
            f"**{fig.ref}** ({fig.title}). Suite files: "
            + ", ".join(f"`{f}`" for f in fig.suite_files),
            "",
            "| Point | Run | Config hash | Git SHA | Server (version) | Hardware | Thermal drift |",
            "|---|---|---|---|---|---|---|",
        ]
        for label, run in fig.runs:
            md = run.metadata
            version = (md.get("backend_version") or {}).get("value")
            gpu = (md.get("gpu") or {}).get("name")
            lines.append(
                f"| {label} | `{run.run_id}` | `{str(md.get('config_hash'))[:12]}` "
                f"| `{md.get('git_sha')}`{' (dirty)' if md.get('git_dirty') else ''} "
                f"| {run.config.server.kind} ({version}) | {gpu or md.get('platform')} "
                f"| {_drift(run.thermal_drift)} |"
            )
        lines.append("")
    return lines


def _sweep_markdown(table: pd.DataFrame, axis: str) -> list[str]:
    cols = (
        ("throughput.gen_toks_s", "gen tok/s", 1.0, ".1f"),
        ("latency.ttft_s.p50", "TTFT P50 (ms)", 1e3, ".1f"),
        ("latency.ttft_s.p99", "TTFT P99 (ms)", 1e3, ".1f"),
        ("latency.tpot_s.p50", "TPOT P50 (ms)", 1e3, ".2f"),
        ("latency.tpot_s.p99", "TPOT P99 (ms)", 1e3, ".2f"),
    )
    lines = [
        f"| {axis} | " + " | ".join(c[1] for c in cols) + " | reps |",
        "|---|" + "---|" * (len(cols) + 1),
    ]
    for value, rows in table.groupby("value", sort=True):
        by_metric = {row.metric: row for row in rows.itertuples()}
        cells = []
        for metric, _, scale, fmt in cols:
            row = by_metric.get(metric)
            est = Estimate(row.mean, row.lo, row.hi, row.n) if row is not None else None
            cells.append(_est(est, scale, fmt))
        n = max((int(row.n) for row in by_metric.values()), default=0)
        lines.append(f"| {value:g} | " + " | ".join(cells) + f" | {n} |")
    lines.append("")
    lines.append("Cells: across-rep mean [t-based 95% CI].")
    return [*lines, ""]


def _est(est: Estimate | None, scale: float, fmt: str) -> str:
    if est is None or not math.isfinite(est.mean):
        return "—"
    text = format(est.mean * scale, fmt)
    if math.isfinite(est.lo) and math.isfinite(est.hi):
        text += f" [{format(est.lo * scale, fmt)}, {format(est.hi * scale, fmt)}]"
    return text


def _drift(drift: float | None) -> str:
    return "—" if drift is None else f"{drift:+.1%}"


def _poly(a: float, b: float, c: float) -> str:
    return f"{a:.4g} {b:+.4g}·p {c:+.4g}·p²"


def _num(value: Any, fmt: str = "g") -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    if isinstance(value, float) and math.isinf(value):
        return "∞"
    return format(value, fmt)


# --- one run, for `llmserve analyze` ---


def describe_run(run: Run) -> str:
    """Multi-line human summary of one run: counts, validity, reportability, latencies with
    across-rep 95% CIs, and throughput."""
    md, summary = run.metadata, run.summary
    per_rep = summary["per_rep"]
    total = sum(s["n_requests"] for s in per_rep)
    ok = sum(s["n_ok"] for s in per_rep)
    measured = sum(s["n_measured"] for s in per_rep)
    failures: dict[str, int] = {}
    for s in per_rep:
        for status, count in s["failures_by_status"].items():
            failures[status] = failures.get(status, 0) + count
    version = (md.get("backend_version") or {}).get("value")
    reasons = run.unreportable_reasons
    failed = ", ".join(f"{k} {v}" for k, v in sorted(failures.items())) or "none"
    lines = [
        f"run {run.run_id}  (experiment {run.experiment})",
        f"  server: {run.config.server.kind} {version or ''}".rstrip()
        + f", model {run.config.server.model}",
        f"  config {str(md.get('config_hash'))[:12]}, git {md.get('git_sha')}"
        + (" (dirty)" if md.get("git_dirty") else ""),
        f"  reps {len(per_rep)}; requests {total}, ok {ok}, failed {total - ok} ({failed}); "
        f"measured {measured}",
        "  valid: "
        + (
            "no (reps " + ", ".join(map(str, summary.get("invalid_reps", []))) + ")"
            if summary["invalid"]
            else "yes"
        ),
        "  reportable: " + ("yes" if not reasons else "no (" + "; ".join(reasons) + ")"),
        f"  thermal drift (probe after vs before, TPOT P50): {_drift(run.thermal_drift)}",
        "  latency (across-rep mean [95% CI], ms):",
    ]
    for metric, name in (("ttft_s", "TTFT"), ("tpot_s", "TPOT"), ("e2e_s", "E2E")):
        cells = [
            f"{stat.upper()} "
            + _est(mean_ci(run.rep_metric(f"latency.{metric}.{stat}")), 1e3, ".1f")
            for stat in ("p50", "p95", "p99")
        ]
        lines.append(f"    {name:<5}" + "  ".join(cells))
    tput = [
        f"{label} {_est(mean_ci(run.rep_metric(f'throughput.{key}')), 1.0, '.2f')}"
        for key, label in (
            ("req_s", "req/s"),
            ("gen_toks_s", "gen tok/s"),
            ("total_toks_s", "total tok/s"),
        )
    ]
    lines.append("  throughput: " + "; ".join(tput))
    goodput = run.rep_metric("goodput_s")
    if goodput:
        lines.append(f"  goodput: {_est(mean_ci(goodput), 1.0, '.2f')} req/s meeting both SLOs")
    return "\n".join(lines)

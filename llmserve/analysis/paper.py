"""The paper's figures, as `paper/figures.yaml` lists them (plan Phase 7 exit check).

Each entry names a suite, a metric and a plot type; `build_figures` draws every entry the
report can and says why it skipped the rest. `paper-01` packs four workloads into one suite and
its mixed-bursty points have no ρ in their arrival config, so its cells come from the point
labels `scripts/matrix_suites.py` writes: `s<k>-<workload>-rho<NNN>-<setup>` for the matrix and
`<window>-<setup>` for the trace replay.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import yaml
from matplotlib.figure import Figure
from pydantic import BaseModel, ConfigDict, Field

from llmserve.analysis import plots
from llmserve.analysis.hypotheses import H2_MIN_SAMPLES, h6_samples
from llmserve.analysis.policies import MATCHED_MHZ, class_ttft, gpu_mhz, measured
from llmserve.analysis.runs import Run
from llmserve.analysis.stats import bootstrap_percentile_diff
from llmserve.analysis.suites import SuiteRuns

FIGURES_FILE = Path("paper/figures.yaml")
MATRIX_LABEL = re.compile(
    r"^s(?P<seed>\d+)-(?P<workload>[a-z]+)-rho(?P<rho>\d{3})-(?P<setup>[a-z]+)$"
)
TRACE_LABEL = re.compile(r"^(?P<window>[a-z]+)-(?P<setup>[a-z]+)$")
TRACE_WORKLOAD = "trace"


class FigureSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    suite: str
    plot: Literal["headline", "gain_heatmap", "class_ttft"]
    metric: Literal["ttft_p50", "ttft_p95", "ttft_p99"] = "ttft_p95"
    cls: str = Field("interactive", alias="class")
    workload: str | None = None
    title: str

    @property
    def quantile(self) -> int:
        return int(self.metric.removeprefix("ttft_p"))


def load_figures(path: Path = FIGURES_FILE) -> dict[str, FigureSpec]:
    raw = yaml.safe_load(path.read_text()) or {}
    return {name: FigureSpec.model_validate(spec) for name, spec in raw["figures"].items()}


@dataclass(frozen=True)
class PaperCell:
    """One `paper-01` or `paper-01-trace` point. `panel` is ρ for the matrix and the replay
    window for the trace; `setup` is `fifo`, `waas` or `none` (no gateway)."""

    workload: str
    panel: float | str
    seed: int
    setup: str
    run: Run


def paper_cells(suite: SuiteRuns) -> list[PaperCell]:
    out = []
    for point in suite.points:
        if m := MATRIX_LABEL.match(point.label):
            panel: float | str = int(m["rho"]) / 100
            workload = m["workload"]
        elif m := TRACE_LABEL.match(point.label):
            panel, workload = m["window"], TRACE_WORKLOAD
        else:
            raise ValueError(f"{suite.suite}: point label {point.label!r} is not a paper label")
        out.append(PaperCell(workload, panel, point.run.config.seed, m["setup"], point.run))
    return out


def cell_requests(cells: list[PaperCell]) -> pd.DataFrame:
    """Every measured request, with `workload`, `panel`, `policy` (the setup) and `seed`."""
    frames = [
        frame.assign(workload=c.workload, panel=c.panel, policy=c.setup, seed=c.seed)
        for c in cells
        if not (frame := measured(c.run)).empty
    ]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def headline_table(cells: list[PaperCell], cls: str, q: float) -> pd.DataFrame:
    """Per (workload, panel) with WAAS and FIFO: `cls` TTFT P`q` of each, pooled over the seeds
    that have both runs, the bootstrap CI of WAAS minus FIFO, WAAS's generated tok/s over
    FIFO's, and the largest GPU clock gap between a seed's WAAS and FIFO runs (`matched` when no
    gap exceeds `MATCHED_MHZ`; the fanless Mac's clock moves a tail more than the scheduler
    does). Cells with fewer than `H2_MIN_SAMPLES` requests per setup are left out."""
    setups: dict[tuple[str, float | str, int], set[str]] = {}
    for c in cells:
        setups.setdefault((c.workload, c.panel, c.seed), set()).add(c.setup)
    cells = [c for c in cells if {"waas", "fifo"} <= setups[(c.workload, c.panel, c.seed)]]
    requests = cell_requests(cells)
    if requests.empty:
        return pd.DataFrame()
    requests = requests[requests["workload_class"] == cls]
    toks: dict[tuple[str, float | str, str], list[float]] = {}
    clocks: dict[tuple[str, float | str, int], dict[str, float]] = {}
    for c in cells:
        toks.setdefault((c.workload, c.panel, c.setup), []).extend(
            c.run.rep_metric("throughput.gen_toks_s")
        )
        clocks.setdefault((c.workload, c.panel, c.seed), {})[c.setup] = gpu_mhz(c.run)
    gaps: dict[tuple[str, float | str], float] = {}
    for (workload, panel, _), mhz in clocks.items():
        if "waas" in mhz and "fifo" in mhz:
            gap = abs(mhz["waas"] - mhz["fifo"])
            gaps[(workload, panel)] = max(gaps.get((workload, panel), 0.0), gap)
    rows = []
    for (workload, panel), group in requests.groupby(["workload", "panel"], sort=True):
        waas = group.loc[group["policy"] == "waas", "ttft_s"].dropna().to_numpy(np.float64)
        fifo = group.loc[group["policy"] == "fifo", "ttft_s"].dropna().to_numpy(np.float64)
        if min(len(waas), len(fifo)) < H2_MIN_SAMPLES:
            continue
        ci = bootstrap_percentile_diff(waas, fifo, q)
        gap = gaps.get((workload, panel), np.nan)
        tw, tf = toks.get((workload, panel, "waas")), toks.get((workload, panel, "fifo"))
        rows.append(
            {
                "workload": workload,
                "panel": panel,
                "waas_s": ci.a,
                "fifo_s": ci.b,
                "diff_s": ci.diff,
                "ci_lo_s": ci.lo,
                "ci_hi_s": ci.hi,
                "n_waas": ci.n_a,
                "n_fifo": ci.n_b,
                "throughput_ratio": float(np.mean(tw) / np.mean(tf)) if tw and tf else np.nan,
                "mhz_gap": gap,
                "matched": bool(gap <= MATCHED_MHZ),
            }
        )
    return pd.DataFrame(rows)


def gain_table(suite: SuiteRuns, cls: str, q: float) -> pd.DataFrame:
    """Per (KV pool, long-context share) of the H6 suite: WAAS minus FIFO `cls` TTFT P`q` over
    FIFO's, with enough requests on both sides."""
    rows = []
    for (pool, share), (waas, fifo) in sorted(h6_samples(suite, cls).items()):
        if min(len(waas), len(fifo)) < H2_MIN_SAMPLES:
            continue
        ci = bootstrap_percentile_diff(waas, fifo, q)
        rows.append({"pool": pool, "share": share, "gain": ci.diff / ci.b, "fifo_s": ci.b})
    return pd.DataFrame(rows)


Builder = Callable[[SuiteRuns, FigureSpec, str], Figure | None]


def _headline(suite: SuiteRuns, spec: FigureSpec, title: str) -> Figure | None:
    table = headline_table(paper_cells(suite), spec.cls, spec.quantile)
    if spec.workload is not None and not table.empty:
        table = table[table["workload"] == spec.workload]
    return None if table.empty else plots.headline(table, metric=spec.metric, title=title)


def _gain_heatmap(suite: SuiteRuns, spec: FigureSpec, title: str) -> Figure | None:
    table = gain_table(suite, spec.cls, spec.quantile)
    return None if table.empty else plots.gain_heatmap(table, metric=spec.metric, title=title)


def _class_ttft(suite: SuiteRuns, spec: FigureSpec, title: str) -> Figure | None:
    cells = [c for c in paper_cells(suite) if spec.workload in (None, c.workload)]
    requests = cell_requests(cells)
    if requests.empty:
        return None
    table = class_ttft(requests, by="panel")
    stat = spec.metric.removeprefix("ttft_")
    return plots.policy_ttft_bars(table, title=title, by="panel", stat=stat)


BUILDERS: dict[str, Builder] = {
    "headline": _headline,
    "gain_heatmap": _gain_heatmap,
    "class_ttft": _class_ttft,
}

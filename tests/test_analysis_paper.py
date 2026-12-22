"""The paper's figures: `paper/figures.yaml` is buildable, cells come from paper labels, and the
headline compares WAAS with FIFO per workload and load."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from test_suite import committed_suites

from llmserve.analysis import paper, plots
from llmserve.analysis.report import build_report
from llmserve.analysis.runs import Run
from llmserve.analysis.suites import SuitePoint, SuiteRuns
from llmserve.runner.suite import load_suite

REPO = Path(__file__).resolve().parent.parent


@dataclass
class FakeRun:
    seed: int
    ttft: dict[str, float]  # class → TTFT of each of its requests
    toks: float
    n: int = 40
    mhz: float = 1000.0

    @property
    def config(self) -> Any:
        return SimpleNamespace(seed=self.seed)

    def requests(self) -> pd.DataFrame:
        rows = [
            {"workload_class": cls, "ttft_s": t * (1 + i / self.n), "ok": True, "in_window": True}
            for cls, t in self.ttft.items()
            for i in range(self.n)
        ]
        return pd.DataFrame(rows)

    def rep_metric(self, dotted: str) -> list[float]:
        assert dotted == "throughput.gen_toks_s"
        return [self.toks]


@pytest.fixture(autouse=True)
def clock_from_fake_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paper, "gpu_mhz", lambda run: run.mhz)


def suite_of(name: str, runs: dict[str, FakeRun]) -> SuiteRuns:
    points = tuple(SuitePoint(label, None, cast(Run, run)) for label, run in runs.items())
    return SuiteRuns(suite=name, suite_file=f"{name}.yaml", axis="points", points=points)


def matrix() -> SuiteRuns:
    runs = {}
    for k in (0, 1):
        for rho, slow in (("050", 1.0), ("120", 4.0)):
            runs[f"s{k}-gh-rho{rho}-fifo"] = FakeRun(2000 + k, {"interactive": slow}, 100.0)
            runs[f"s{k}-gh-rho{rho}-waas"] = FakeRun(2000 + k, {"interactive": slow / 2}, 98.0)
            runs[f"s{k}-gh-rho{rho}-none"] = FakeRun(2000 + k, {"interactive": slow * 2}, 101.0)
    return suite_of("paper-01", runs)


def test_every_figure_names_a_builder_and_a_committed_suite() -> None:
    specs = paper.load_figures(REPO / paper.FIGURES_FILE)
    suites = {load_suite(p).name for p in committed_suites()}
    assert specs, "figures.yaml lists figures"
    for name, spec in specs.items():
        assert spec.plot in paper.BUILDERS, name
        assert spec.suite in suites, f"{name}: no committed suite {spec.suite}"


def test_a_figure_spec_rejects_unknown_fields_and_metrics() -> None:
    base = {"suite": "paper-01", "plot": "headline", "title": "t"}
    assert paper.FigureSpec.model_validate({**base, "metric": "ttft_p99"}).quantile == 99
    with pytest.raises(ValueError):
        paper.FigureSpec.model_validate({**base, "metric": "tpot_p95"})
    with pytest.raises(ValueError):
        paper.FigureSpec.model_validate({**base, "colour": "red"})


def test_cells_come_from_matrix_and_trace_labels() -> None:
    run = FakeRun(2001, {"interactive": 1.0}, 1.0)
    cells = paper.paper_cells(suite_of("x", {"s1-mixb-rho085-waas": run, "bursty-none": run}))
    assert [(c.workload, c.panel, c.seed, c.setup) for c in cells] == [
        ("mixb", 0.85, 2001, "waas"),
        (paper.TRACE_WORKLOAD, "bursty", 2001, "none"),
    ]
    with pytest.raises(ValueError, match="not a paper label"):
        paper.paper_cells(suite_of("x", {"c8": run}))


def test_headline_pools_seeds_and_compares_waas_with_fifo() -> None:
    table = paper.headline_table(paper.paper_cells(matrix()), "interactive", 95)
    assert list(zip(table["workload"], table["panel"], strict=True)) == [
        ("gh", 0.5),
        ("gh", 1.2),
    ]
    assert (table["n_waas"] == 80).all() and (table["n_fifo"] == 80).all()
    np.testing.assert_allclose(table["diff_s"] / table["fifo_s"], -0.5)
    assert (table["ci_hi_s"] < 0).all()
    np.testing.assert_allclose(table["throughput_ratio"], 0.98)


def test_headline_drops_a_seed_whose_partner_run_is_missing() -> None:
    runs = {
        "s0-gh-rho050-fifo": FakeRun(2000, {"interactive": 1.0}, 100.0),
        "s0-gh-rho050-waas": FakeRun(2000, {"interactive": 1.0}, 100.0),
        "s1-gh-rho050-waas": FakeRun(2001, {"interactive": 9.0}, 10.0),
    }
    table = paper.headline_table(paper.paper_cells(suite_of("x", runs)), "interactive", 95)
    assert table["n_waas"].tolist() == table["n_fifo"].tolist() == [40]
    np.testing.assert_allclose(table["diff_s"], 0.0)
    np.testing.assert_allclose(table["throughput_ratio"], 1.0)


def test_headline_marks_cells_whose_clocks_differ_as_unmatched() -> None:
    runs = {}
    for rho, waas_mhz in (("050", 1010.0), ("120", 1080.0)):
        runs[f"s0-gh-rho{rho}-fifo"] = FakeRun(2000, {"interactive": 1.0}, 1.0)
        runs[f"s0-gh-rho{rho}-waas"] = FakeRun(2000, {"interactive": 1.0}, 1.0, mhz=waas_mhz)
    table = paper.headline_table(paper.paper_cells(suite_of("x", runs)), "interactive", 95)
    assert table["mhz_gap"].tolist() == [10.0, 80.0]
    assert table["matched"].tolist() == [True, False]


def test_headline_drops_cells_with_too_few_requests() -> None:
    runs = {
        "s0-gh-rho050-fifo": FakeRun(2000, {"interactive": 1.0}, 1.0, n=5),
        "s0-gh-rho050-waas": FakeRun(2000, {"interactive": 1.0}, 1.0, n=5),
    }
    assert paper.headline_table(paper.paper_cells(suite_of("x", runs)), "interactive", 95).empty


def test_builders_draw_one_panel_per_workload_or_load() -> None:
    suite = matrix()
    spec = paper.FigureSpec.model_validate({"suite": "paper-01", "plot": "headline", "title": "t"})
    headline = paper.BUILDERS["headline"](suite, spec, "t")
    assert isinstance(headline, Figure) and [ax.get_title() for ax in headline.axes] == ["gh"]
    bars = paper.BUILDERS["class_ttft"](suite, spec.model_copy(update={"plot": "class_ttft"}), "t")
    assert isinstance(bars, Figure)
    assert [ax.get_title() for ax in bars.axes] == ["ρ = 0.5", "ρ = 1.2"]
    assert bars.axes[0].get_ylabel() == "TTFT P95 (s)"


def test_gain_heatmap_labels_each_cell() -> None:
    table = pd.DataFrame(
        [
            {"pool": p, "share": s, "gain": g, "fifo_s": 1.0}
            for p, s, g in (
                (0.3, 0.25, -0.4),
                (0.5, 0.25, -0.1),
                (0.3, 0.5, -0.6),
                (0.5, 0.5, 0.05),
            )
        ]
    )
    fig = plots.gain_heatmap(table, metric="ttft_p95", title="t")
    texts = sorted(t.get_text() for t in fig.axes[0].texts)
    assert texts == ["+5%", "-10%", "-40%", "-60%"]


def test_report_lists_every_paper_figure_and_says_what_is_missing(tmp_path: Path) -> None:
    (tmp_path / "results" / "_suites").mkdir(parents=True)
    md = build_report(
        tmp_path / "results", tmp_path / "out", figures=REPO / paper.FIGURES_FILE
    ).read_text()
    section = md[md.index("## Paper figures") :]
    for name in paper.load_figures(REPO / paper.FIGURES_FILE):
        assert f"### {name}" in section
    assert "Not yet run" in section

"""A machine check can reject one run of a (WAAS, FIFO) pair. Its partner must not be pooled
against the other seeds: that is how one H6 cell read +268% when its matched seed read -5%."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pandas as pd

from llmserve.analysis.hypotheses import h4, h5, h6_samples
from llmserve.analysis.policies import cells, complete_pairs
from llmserve.analysis.runs import Run
from llmserve.analysis.suites import SuitePoint, SuiteRuns

N = 40


@dataclass
class FakeRun:
    policy: str
    seed: int
    ttft: float
    toks: float = 100.0
    pool: float = 0.4
    lpt: int = 256

    @property
    def path(self) -> Path:
        return Path(f"{self.policy}-{self.seed}-{self.pool}")

    @property
    def config(self) -> Any:
        return SimpleNamespace(
            seed=self.seed,
            load=SimpleNamespace(arrival=SimpleNamespace(rho=0.95)),
            gateway=SimpleNamespace(
                enabled=True, scheduler=SimpleNamespace(name=self.policy, params={})
            ),
            server=SimpleNamespace(
                long_prefill_token_threshold=self.lpt, gpu_memory_utilization=self.pool
            ),
            workload=SimpleNamespace(classes=[SimpleNamespace(name="long_context", weight=1.0)]),
        )

    def requests(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "workload_class": "interactive",
                "ttft_s": [self.ttft] * N,
                "ok": True,
                "in_window": True,
            }
        )

    def rep_metric(self, dotted: str) -> list[float]:
        return [self.toks]


def suite_of(*runs: FakeRun) -> SuiteRuns:
    points = tuple(SuitePoint(r.path.name, None, cast(Run, r)) for r in runs)
    return SuiteRuns(suite="x", suite_file="x.yaml", axis="points", points=points)


def test_complete_pairs_drops_only_the_run_whose_partner_is_missing() -> None:
    suite = suite_of(
        FakeRun("fifo", 0, 1.0),
        FakeRun("waas", 0, 1.0),
        FakeRun("waas", 1, 9.0),
        FakeRun("spf", 1, 2.0),
    )
    kept = [
        (c.policy.split("@")[0], c.seed) for c in cells(complete_pairs(suite, ("waas", "fifo")))
    ]
    assert sorted(kept) == [("fifo", 0), ("spf", 1), ("waas", 0)]


def test_h5_pairs_ttft_and_throughput_by_seed() -> None:
    v = h5(
        suite_of(
            FakeRun("fifo", 0, 1.0), FakeRun("waas", 0, 1.0), FakeRun("waas", 1, 9.0, toks=10.0)
        )
    )
    at = v.evidence["per_rho"][0.95]
    assert (at["n_waas"], at["n_fifo"], at["diff_s"]) == (N, N, 0.0)
    assert at["throughput_ratio"] == 1.0


def test_h6_pairs_by_seed_within_each_pool() -> None:
    samples = h6_samples(
        suite_of(
            FakeRun("fifo", 0, 1.0),
            FakeRun("waas", 0, 1.0),
            FakeRun("waas", 1, 9.0),
            FakeRun("fifo", 1, 5.0, pool=0.5),
            FakeRun("waas", 1, 5.0, pool=0.5),
        ),
        "interactive",
    )
    assert {key: (len(w), len(f)) for key, (w, f) in samples.items()} == {
        (0.4, 1.0): (N, N),
        (0.5, 1.0): (N, N),
    }
    assert samples[(0.4, 1.0)][0].max() == 1.0


def test_h4_needs_both_policies_at_a_seed() -> None:
    suite = suite_of(FakeRun("spf", 0, 1.0, lpt=0), FakeRun("fifo", 1, 1.0, lpt=0))
    assert h4(suite).status == "not-run"

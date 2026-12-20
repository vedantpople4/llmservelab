from __future__ import annotations

import importlib.util
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from llmserve.config.schema import Bursty, Poisson, Replay
from llmserve.runner.suite import SuitePoint, load_suite, plan_suite
from llmserve.workload.arrivals import generate_arrivals, replay_rate

REPO = Path(__file__).resolve().parent.parent
SETUPS = ("fifo", "waas", "none")


def _load_generator() -> Any:
    path = REPO / "scripts" / "matrix_suites.py"
    module_spec = importlib.util.spec_from_file_location("llmserve_matrix_suites", path)
    assert module_spec is not None and module_spec.loader is not None
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = module  # dataclasses resolve their module through sys.modules
    module_spec.loader.exec_module(module)
    return module


def points(name: str) -> list[SuitePoint]:
    return plan_suite(load_suite(REPO / "experiments" / f"{name}.yaml"))


def blocks(pts: list[SuitePoint]) -> dict[str, list[SuitePoint]]:
    out: dict[str, list[SuitePoint]] = defaultdict(list)
    for p in pts:
        out[p.label.rsplit("-", 1)[0]].append(p)
    return out


def without_setup(p: SuitePoint) -> dict[str, Any]:
    raw = p.config.canonical()
    for key in ("experiment", "gateway"):
        raw.pop(key)
    return raw


def test_committed_files_match_the_generator() -> None:
    files = _load_generator().paper_suite_files()
    assert {path.relative_to(REPO).as_posix() for path, _ in files} == {
        "experiments/paper_01.yaml",
        "experiments/paper_01_trace.yaml",
        "experiments/mock/paper_01.yaml",
        "experiments/mock/paper_01_trace.yaml",
    }
    for path, body in files:
        assert yaml.safe_load(path.read_text()) == body, path


@pytest.mark.parametrize("name", ["paper_01", "paper_01_trace"])
def test_mock_suites_are_small_copies_on_the_mock_server(name: str) -> None:
    mock = plan_suite(load_suite(REPO / "experiments" / "mock" / f"{name}.yaml"))
    full = {p.label: p for p in points(name)}
    assert (
        load_suite(REPO / "experiments" / "mock" / f"{name}.yaml").name
        == load_suite(REPO / "experiments" / f"{name}.yaml").name
    )
    assert {p.label for p in mock} <= set(full), "mock labels are paper labels"
    for p in mock:
        assert p.config.server.kind == "mock"
        assert p.config.server.endpoint == "http://127.0.0.1:8001/v1"
        assert p.config.load.duration_s is not None and p.config.load.duration_s <= 60
        assert p.config.gateway == full[p.label].config.gateway
        assert p.config.workload.classes == full[p.label].config.workload.classes
    assert len(mock) == (12 if name == "paper_01" else 6)


def test_mock_bursty_phases_fill_the_shorter_window() -> None:
    mock = plan_suite(load_suite(REPO / "experiments" / "mock" / "paper_01.yaml"))
    for p in mock:
        arrival = p.config.load.arrival
        if isinstance(arrival, Bursty):
            assert sum(ph.duration_s for ph in arrival.phases) == p.config.load.duration_s


def test_paper_01_is_72_points_of_whole_paired_blocks() -> None:
    pts = points("paper_01")
    assert len(pts) == 72
    assert len({p.label for p in pts}) == 72
    grouped = blocks(pts)
    assert len(grouped) == 2 * 4 * 3
    orders = []
    for block in grouped.values():
        setups = [p.label.rsplit("-", 1)[1] for p in block]
        assert sorted(setups) == sorted(SETUPS)
        assert all(without_setup(p) == without_setup(block[0]) for p in block)
        orders.append(tuple(setups))
    assert orders[0] == SETUPS and orders[1] == SETUPS[::-1]
    assert [p.label.split("-")[0] for p in pts[:36]] == ["s0"] * 36


def test_paper_01_setups_differ_only_in_the_gateway() -> None:
    block = next(iter(blocks(points("paper_01")).values()))
    by = {p.label.rsplit("-", 1)[1]: p.config.gateway for p in block}
    assert by["fifo"].enabled and by["fifo"].max_in_flight == 32
    assert by["fifo"].scheduler.name == "fifo"
    assert by["waas"].scheduler.name == "waas"
    assert by["waas"].scheduler.params == {"cost_weight": 2.0, "max_bypass": 32}
    assert not by["none"].enabled
    for p in block:
        assert p.config.server.long_prefill_token_threshold == 256
        assert p.config.server.gpu_memory_utilization == 0.5


@pytest.mark.parametrize(
    ("workload", "capacity"), [("interactive", 0.4), ("lch", 0.1), ("gh", 0.1), ("mixb", 0.15)]
)
@pytest.mark.parametrize("rho", [0.5, 0.85, 1.2])
def test_paper_01_mean_rate_is_rho_times_capacity(
    workload: str, rho: float, capacity: float
) -> None:
    label = f"s0-{workload}-rho{round(rho * 100):03d}-fifo"
    (p,) = [p for p in points("paper_01") if p.label == label]
    load, arrival = p.config.load, p.config.load.arrival
    assert load.duration_s is not None
    if workload == "mixb":
        assert isinstance(arrival, Bursty)
        phases = arrival.phases
        mean = sum(ph.rate * ph.duration_s for ph in phases) / load.duration_s
        assert sum(ph.duration_s for ph in phases) == load.duration_s
        assert max(ph.rate for ph in phases) > 2.5 * rho * capacity
    else:
        assert isinstance(arrival, Poisson)
        assert arrival.rho is not None and load.capacity_rps is not None
        mean = arrival.rho * load.capacity_rps
    assert mean == pytest.approx(rho * capacity, rel=1e-4)


def test_trace_points_replay_each_window_at_rho_085() -> None:
    pts = points("paper_01_trace")
    assert sorted(p.label for p in pts) == sorted(
        f"{w}-{s}" for w in ("steady", "bursty") for s in SETUPS
    )
    for p in pts:
        c = p.config
        assert isinstance(c.load.arrival, Replay)
        assert c.workload.trace == c.load.arrival.trace
        assert replay_rate(c.load.arrival) == pytest.approx(0.085, rel=1e-4)
        assert len(generate_arrivals(c.load, np.random.default_rng(0))) == 150
        assert c.gateway.output_prior == "configs/output_priors/azure-conv.json"

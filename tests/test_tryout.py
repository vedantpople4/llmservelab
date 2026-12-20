"""`llmserve try`: the configs it builds are valid for every local server and compare the three
setups on identical requests."""

from __future__ import annotations

import pytest

from llmserve import tryout
from llmserve.workload.generator import materialize

KINDS = ("ollama", "lmstudio", "llamacpp", "mlx", "vllm", "vllm-metal")


@pytest.mark.parametrize("kind", KINDS)
def test_probe_and_comparison_configs_validate_for_every_server(kind: str) -> None:
    base = tryout.base_config(kind, "http://localhost:8080/v1", "some-model", seed=7)
    probe = tryout.probe_config(base, slots=4)
    assert (probe.load.mode, probe.load.concurrency, probe.load.requests) == ("closed", 4, 24)
    for setup, gateway in tryout.SETUPS:
        cfg = tryout.compare_config(base, setup, gateway, capacity=0.5, rho=0.9, minutes=3, slots=4)
        assert cfg.load.mode == "open" and cfg.load.duration_s == 180
        assert cfg.gateway.enabled == (setup != "none")
        if cfg.gateway.enabled:
            assert cfg.gateway.max_in_flight == 4
            assert cfg.gateway.scheduler.name == setup


def test_every_setup_sees_the_same_requests() -> None:
    base = tryout.base_config("ollama", "http://localhost:11434/v1", "m", seed=7)
    workloads = [
        materialize(
            tryout.compare_config(base, s, g, capacity=0.5, rho=0.9, minutes=3, slots=4), rep=0
        )
        for s, g in tryout.SETUPS
    ]
    first = [(r.arrival_offset_s, r.prompt_tokens, r.output_tokens) for r in workloads[0]]
    assert first, "the comparison sends requests"
    for other in workloads[1:]:
        assert [(r.arrival_offset_s, r.prompt_tokens, r.output_tokens) for r in other] == first


def test_the_laptop_mix_fits_a_4096_token_context() -> None:
    base = tryout.base_config("ollama", "http://localhost:11434/v1", "m", seed=7)
    cfg = tryout.compare_config(
        base, "fifo", tryout.SETUPS[0][1], capacity=2.0, rho=1.0, minutes=5, slots=4
    )
    assert max(r.prompt_tokens + r.output_tokens for r in materialize(cfg, rep=0)) <= 4096


def test_table_lists_each_setup_with_its_tail() -> None:
    row = {
        "n": 50,
        "interactive": 1.234,
        "long_context": 9.5,
        "generation_heavy": 3.0,
        "gen_toks_s": 21.5,
    }
    text = tryout.table({"fifo": row, "none": {**row, "interactive": 0.5}})
    lines = text.splitlines()
    assert lines[2].startswith("fifo") and "1.23s" in lines[2]
    assert lines[3].startswith("none") and "0.50s" in lines[3]

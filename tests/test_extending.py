"""docs/extending.md's example scheduler runs as written and plugs into config validation."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from llmserve.config.schema import SchedulerSpec
from llmserve.scheduler import registry
from llmserve.scheduler.base import Request, SystemState

DOC = Path(__file__).resolve().parent.parent / "docs" / "extending.md"


def example() -> Any:
    block = re.search(r"```python\n(.*?)```", DOC.read_text(), re.S)
    assert block is not None, "extending.md has a python block"
    namespace: dict[str, Any] = {}
    exec(compile(block.group(1), str(DOC), "exec"), namespace)
    return namespace["EarliestDeadlineFirst"]


def test_the_example_is_about_twenty_lines() -> None:
    block = re.search(r"```python\n(.*?)```", DOC.read_text(), re.S)
    assert block is not None
    assert len([line for line in block.group(1).splitlines() if line.strip()]) <= 20


def test_the_example_admits_the_earliest_deadline() -> None:
    scheduler = example()(default_slo_ms=3000)
    waiting = [
        Request(
            request_id="late",
            arrival_time=0.0,
            prompt_tokens=1,
            max_output_tokens=1,
            slo_ttft_ms=9000,
        ),
        Request(
            request_id="soon",
            arrival_time=1.0,
            prompt_tokens=1,
            max_output_tokens=1,
            slo_ttft_ms=1500,
        ),
        Request(request_id="default", arrival_time=0.5, prompt_tokens=1, max_output_tokens=1),
    ]
    state = SystemState(now=1.0, queue_depth=3, in_flight=0)
    assert scheduler.select_next(waiting, state).request_id == "soon"
    assert scheduler.select_next(list(reversed(waiting)), state).request_id == "soon"


def test_registering_the_example_makes_configs_accept_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    edf = example()
    with pytest.raises(ValueError, match="unknown scheduler"):
        SchedulerSpec(name="edf")
    monkeypatch.setitem(registry.SCHEDULERS, "edf", edf)
    assert SchedulerSpec(name="edf", params={"default_slo_ms": 3000}).name == "edf"
    with pytest.raises(ValueError):
        SchedulerSpec(name="edf", params={"deadline": 1})

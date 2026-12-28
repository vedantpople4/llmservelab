"""`gpu_info` against a fake NVML: a swallowed error would leave every field null."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from llmserve.runner.metadata import gpu_info


@pytest.mark.parametrize("as_bytes", [False, True])
def test_gpu_info_reads_str_and_bytes_bindings(
    monkeypatch: pytest.MonkeyPatch, as_bytes: bool
) -> None:
    def text(value: str) -> str | bytes:
        return value.encode() if as_bytes else value

    fake = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda _i: object(),
        nvmlDeviceGetName=lambda _h: text("Tesla T4"),
        nvmlDeviceGetUUID=lambda _h: text("GPU-123"),
        nvmlSystemGetDriverVersion=lambda: text("550.54.15"),
        nvmlSystemGetCudaDriverVersion_v2=lambda: 12040,
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    assert gpu_info() == {
        "name": "Tesla T4",
        "uuid": "GPU-123",
        "driver": "550.54.15",
        "cuda": "12.4",
    }

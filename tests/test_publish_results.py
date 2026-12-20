"""scripts/publish_results.py: what leaves the machine carries no host name or home path."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent


def _load() -> Any:
    spec = importlib.util.spec_from_file_location(
        "llmserve_publish_results", REPO / "scripts" / "publish_results.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_redact_drops_the_host_and_home_directories_at_any_depth() -> None:
    metadata = {
        "hostname": "Someones-MacBook-Air.local",
        "server": {"endpoint": "http://localhost:8000/v1"},
        "vllm_launch_args": ["/Users/someone/.venv/bin/vllm", "serve", "Qwen/Qwen2.5-7B"],
        "python": {"executable": "/home/someone/.venv/bin/python", "version": "3.14.0"},
        "seed": 2000,
    }
    assert _load().redact(metadata) == {
        "hostname": "redacted",
        "server": {"endpoint": "http://localhost:8000/v1"},
        "vllm_launch_args": ["~/.venv/bin/vllm", "serve", "Qwen/Qwen2.5-7B"],
        "python": {"executable": "~/.venv/bin/python", "version": "3.14.0"},
        "seed": 2000,
    }


def test_committed_summaries_carry_no_host_name() -> None:
    summaries = REPO / "results" / "summaries"
    files = list(summaries.rglob("metadata.json"))
    assert files, "results/summaries is committed"
    for path in files:
        text = path.read_text()
        assert '"hostname": "redacted"' in text, path
        assert "/Users/" not in text and "/home/" not in text, path

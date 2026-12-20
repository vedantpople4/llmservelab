"""Reproduce the paper's results: server check, suites, report and figures, in one command.

    uv run python reproduce.py           # the Mac run, about 54 hours (make reproduce)
    uv run python reproduce.py --mock    # CPU rehearsal, about 15 minutes (make reproduce-mock)

The Mac run needs vLLM already serving as docs/runbooks/mac.md describes, with the flags
`scripts/run_paper01.sh` starts it with; that script also waits out power loss and other GPU
apps, so prefer it for an unattended run, then run this to build the report. Suites resume, so
rerunning skips finished points. The H6 heatmap needs `configs/suites/kv_pressure.yaml`, which
restarts the server per KV pool and is not run here.

`--mock` starts the in-package mock server on port 8001 and runs `experiments/mock/`, small
copies of the paper suites with the same names and labels. Its report carries the
development-results banner: it checks the pipeline end to end, and its numbers say nothing
about vLLM.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from llmserve.cli import main as llmserve

ROOT = Path(__file__).resolve().parent
SUITES = ("experiments/paper_01.yaml", "experiments/paper_01_trace.yaml")
MOCK_SUITES = ("experiments/mock/paper_01.yaml", "experiments/mock/paper_01_trace.yaml")
FIGURES = "paper/figures.yaml"
VLLM_URL = "http://localhost:8000/v1/models"
MOCK_PORT = 8001
MOCK_URL = f"http://127.0.0.1:{MOCK_PORT}/v1/models"
# Step costs a tenth of the default engine's, so the mock serves 30x the Mac's rates without a
# queue that outlasts each window.
MOCK_PARAMS = "configs/mock/reproduce.json"


def up(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=5):
            return True
    except (urllib.error.URLError, OSError):
        return False


def run(argv: list[str]) -> None:
    print(f"\n$ llmserve {' '.join(argv)}", flush=True)
    try:
        llmserve(argv)
    except SystemExit as e:
        if e.code not in (0, None):
            raise SystemExit(f"reproduce: llmserve {argv[0]} exited {e.code}") from None


def start_mock() -> subprocess.Popen[bytes]:
    if up(MOCK_URL):
        raise SystemExit(f"reproduce: port {MOCK_PORT} is taken; stop what is serving there")
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "llmserve.mock",
            "--engine",
            "cb",
            "--params",
            MOCK_PARAMS,
            "--port",
            str(MOCK_PORT),
        ]
    )
    for _ in range(60):
        if up(MOCK_URL):
            return server
        time.sleep(0.5)
    server.terminate()
    raise SystemExit("reproduce: the mock server did not start")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--mock", action="store_true", help="CPU rehearsal on the mock server")
    parser.add_argument("--out", help="results root (default results, or results/mock)")
    parser.add_argument("--report", help="report directory (default docs/reports, or <out>/report)")
    args = parser.parse_args()
    out = args.out or ("results/mock" if args.mock else "results")
    report = args.report or (f"{out}/report" if args.mock else "docs/reports")

    server = None
    if args.mock:
        server = start_mock()
    elif not up(VLLM_URL):
        raise SystemExit(
            f"reproduce: nothing answers {VLLM_URL}. Start vLLM as docs/runbooks/mac.md says, "
            "or run scripts/run_paper01.sh."
        )
    try:
        for suite in MOCK_SUITES if args.mock else SUITES:
            run(["suite", suite, "--out", out, *(["--allow-dirty"] if args.mock else [])])
    finally:
        if server is not None:
            server.terminate()
            server.wait()
    run(["report", out, "-o", report, "--figures", FIGURES, *(["--dev"] if args.mock else [])])
    print(f"\nreproduce: report in {report}/baseline.md, figures in {report}/figures/")


if __name__ == "__main__":
    main()

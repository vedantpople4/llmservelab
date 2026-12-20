"""Publish the reportable runs: summaries committed under `results/summaries/`, raw runs as one
archive for a GitHub release (plan Phase 8 item 4).

    uv run python scripts/publish_results.py                      # summaries only
    uv run python scripts/publish_results.py --archive runs.tar.gz

A run is published when a suite manifest lists it and it passes `Run.reportable`: exactly the
runs `llmserve report` may use. Each gets its `summary.json`, `config.resolved.yaml` and
`metadata.json` under `results/summaries/<experiment>/<run_id>/`, and `index.csv` lists every
(suite, point, run). The archive holds the whole run directories and the suites' manifests
under `results/`, so `llmserve report` builds from it directly; a manifest's points whose runs
are not published read as missing.

Metadata is redacted on the way out, in both: the host name becomes `redacted`, and home
directories in recorded paths become `~`. The local runs are not touched. Output is
deterministic, so rerunning on the same runs changes nothing.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import shutil
import tarfile
from pathlib import Path
from typing import Any

from llmserve.analysis.report import BASELINE, DEV_SUITES
from llmserve.analysis.runs import latest_run
from llmserve.analysis.suites import load_suite_runs

ROOT = Path(__file__).resolve().parent.parent
HOME = re.compile(r"/(?:Users|home)/[^/\s\"']+")
SUMMARY_FILES = ("summary.json", "config.resolved.yaml")
BASELINE_SUITE = "baseline"  # E01 to E07 run alone, not from a suite


def redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: "redacted" if k == "hostname" else redact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, str):
        return HOME.sub("~", value)
    return value


def redacted_metadata(run_dir: Path) -> bytes:
    metadata = json.loads((run_dir / "metadata.json").read_text())
    return (json.dumps(redact(metadata), indent=2, sort_keys=True) + "\n").encode()


def reportable_runs(results: Path) -> list[tuple[str, str, Path]]:
    """(suite, point label, run dir) for every reportable run a suite manifest lists, plus the
    E01 to E07 runs the report's baseline section shows, under the suite name `baseline`."""
    rows = []
    for manifest in sorted((results / "_suites").glob("*.json")):
        if manifest.stem in DEV_SUITES:
            continue
        suite = load_suite_runs(results, manifest.stem)
        if suite is None:
            continue
        rows += [(suite.suite, p.label, p.run.path) for p in suite.points if p.run.reportable]
    for experiment in BASELINE:
        run = latest_run(results, experiment)
        if run is not None and run.reportable:
            rows.append((BASELINE_SUITE, experiment, run.path))
    return sorted(rows, key=lambda r: (r[0], r[1]))


def write_summaries(rows: list[tuple[str, str, Path]], results: Path, out: Path) -> int:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    runs = sorted({run for _, _, run in rows})
    for run in runs:
        dest = out / run.relative_to(results)
        dest.mkdir(parents=True)
        for name in SUMMARY_FILES:
            shutil.copyfile(run / name, dest / name)
        (dest / "metadata.json").write_bytes(redacted_metadata(run))
    with (out / "index.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["suite", "point", "run"])
        for suite, label, run in rows:
            writer.writerow([suite, label, run.relative_to(results).as_posix()])
    return len(runs)


def write_archive(rows: list[tuple[str, str, Path]], results: Path, path: Path) -> int:
    runs = sorted({run for _, _, run in rows})
    with tarfile.open(path, "w:gz") as tar:
        for run in runs:
            for f in sorted(p for p in run.rglob("*") if p.is_file()):
                name = f"results/{f.relative_to(results).as_posix()}"
                if f.name == "metadata.json" and f.parent == run:
                    data = redacted_metadata(run)
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    info.mtime = int(f.stat().st_mtime)
                    tar.addfile(info, io.BytesIO(data))
                else:
                    tar.add(f, arcname=name)
        for suite in sorted({s for s, _, _ in rows} - {BASELINE_SUITE}):
            manifest = results / "_suites" / f"{suite}.json"
            tar.add(manifest, arcname=f"results/_suites/{manifest.name}")
        index = io.StringIO()
        csv.writer(index, lineterminator="\n").writerows(
            [["suite", "point", "run"]]
            + [[s, label, r.relative_to(results).as_posix()] for s, label, r in rows]
        )
        data = index.getvalue().encode()
        info = tarfile.TarInfo("results/index.csv")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    return len(runs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", default=str(ROOT / "results"))
    parser.add_argument("--out", default=str(ROOT / "results" / "summaries"))
    parser.add_argument("--archive", help="also write the raw runs to this .tar.gz")
    args = parser.parse_args()
    results = Path(args.results)
    rows = reportable_runs(results)
    n = write_summaries(rows, results, Path(args.out))
    print(f"wrote {n} run summaries and {len(rows)} index rows to {args.out}")
    if args.archive:
        n = write_archive(rows, results, Path(args.archive))
        print(f"wrote {n} runs to {args.archive}")


if __name__ == "__main__":
    main()

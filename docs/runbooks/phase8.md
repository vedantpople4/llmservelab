# Phase 8: report and release

The plan's Phase 8, resized for the Mac platform (ADR-0013). Each PR ends in a check.

## PR 1. One-command reproduce

- [x] `reproduce.py` and `make reproduce`: server check, `paper_01` and its trace replay, then
  `llmserve report` with every figure in `paper/figures.yaml`.
- [x] `make reproduce-mock`: the same pipeline on the in-package mock server, from small copies
  of the paper suites in `experiments/mock/` that `scripts/matrix_suites.py` writes with the
  paper suites. One seed at ρ 0.85, rates 30× the Mac's, 40 s windows (60 s for the trace),
  and a mock engine with a tenth of the default step costs (`configs/mock/reproduce.json`)
  so no queue outlasts a window. The thermal probe skips its 30 s settle on the mock server.
- [x] Evidence: `make reproduce-mock` finished in 883 s on the M5 and drew six of the seven
  figures. The H6 heatmap names the suite that draws it, since `kv-pressure` restarts the
  server per KV pool.

## PR 2. Documentation

- [x] `docs/architecture.md`: components and the interfaces between them.
- [x] `docs/benchmarking.md`: methodology and the repeatability assumptions, including the
  GPU clock confound and the machine checks a run must pass.
- [x] `docs/extending.md`: add a scheduler in about 20 lines.

## PR 3. Published results

- [x] `results/summaries/`, committed: each reportable run's `summary.json`, config and
  metadata, plus `index.csv` mapping every (suite, point) to its run. 375 runs (368 from
  suites, plus the E01 to E07 baselines), 7 MB.
  `scripts/publish_results.py` writes them and redacts the host name and home paths.
- [x] Raw runs as a GitHub release asset: `results-2026-12-20`, a 385 MB archive from
  `publish_results.py --archive`. No Zenodo DOI, by decision.

## PR 4. The paper

- [x] 8 to 12 pages in PRD §35's structure. The limitations section covers one machine, one
  model, synthetic workloads plus one trace, the output-length estimator, the GPU clock
  confound, and the fact that only admission order is controlled, not batch composition.
  `paper/main.tex`, 10 pages. Its figures are the seven `paper/figures.yaml` entries, copied
  into `paper/figures/` by `make paper-figures`, and `make paper` builds `paper/main.pdf`.

## Not done, and why

- **`docker compose up` with dcgm-exporter, and the Kaggle route.** Both serve the superseded
  NVIDIA T4 platform (ADR-0011). Nothing here is measured on NVIDIA hardware, so
  `docker/compose.yml` stays as an untested starting point for anyone porting the study.
- **The exit check.** The plan's check is that a fresh clone on a new GPU VM reproduces the
  headline figure within its CI. On this platform it becomes: a fresh clone passes
  `make reproduce-mock`, and `make reproduce` on an M5 Air reproduces the headline within its
  CI. The second takes about 54 hours and has been run once, as the run the paper reports.

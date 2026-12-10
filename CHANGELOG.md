# Changelog

All notable changes to subq-bench are recorded here. Dates use ISO 8601 and versions follow Semantic Versioning.

## [Unreleased]

### Added

- MIT `LICENSE`, `CITATION.cff`, `llms.txt`, `CONTRIBUTING.md`, `SECURITY.md`, and this changelog
- Pull request and issue templates under `.github/`

### Removed

- GitHub Actions CI workflow and Dependabot configuration, at the maintainer request, to stop automated workflow and update notification email. Offline tests still run locally with `uv run pytest -v`
- PyPI metadata in `pyproject.toml`: license, authors, keywords, classifiers, and project URLs

### Changed

- Redacted the internal Docker host name and local absolute paths from the archived reports and result files, and rewrote commit author emails to the GitHub noreply address
- Moved `FINAL_REPORT.md` and `INVESTIGATIVE_REPORT.md` into `docs/reports/` and updated every relative link
- Rewrote `README.md` with answer-first headings, a claim-versus-measured table, a frequently asked questions section, reproduction steps, and citation instructions

## [0.1.0] - 2026-12-11

### Added

- Independent benchmark suite for SubQ Savant (`subq-savant-1.4`): API conformance, throughput and scaling, RULER, long-context reasoning, software engineering tasks, sparse-attention stress tests, reasoning-effort frontier, agent loop, concurrency, LongBench-v2, and AA-LCR
- Archived results for 1,083 API calls and five PNG and SVG charts under `charts/`
- Offline unit tests under `tests/` with mocked transports and zero API spend

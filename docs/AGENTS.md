# Reports and changelog

## Purpose

Human-readable benchmark reports, the changelog, and archival documents that sit outside the executable package.

## Ownership

- `reports/FINAL_REPORT.md`: Narrative benchmark report for SubQ Savant (`subq-savant-1.4`), with claim-versus-measured tables and spend accounting
- `reports/INVESTIGATIVE_REPORT.md`: Detailed audit with methodology traps, per-suite tables, and scope limits

## Local Contracts

- Relative links in `docs/reports/` resolve from `docs/reports/`, so chart and result links start with `../../`
- Published numbers in `docs/reports/` must match `results/*.json` and `results/ledger.jsonl`

## Work Guidance

- Keep raw machine output in `results/` and generated charts in `charts/`; link to both files instead of copying numbers without a source

## Verification

- `uv run pytest -v`

## Child DOX Index

None.

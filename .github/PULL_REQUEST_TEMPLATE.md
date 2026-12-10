## What changed

Describe the claim, bug, or feature this pull request addresses.

## Verification

Paste the commands you ran and their output, for example:

```bash
uv run pytest -v
uv run subq-bench run-all --profile cheap --dry-run
```

## Checklist

- [ ] Tests run offline and require no API key
- [ ] Live runs stay inside a `--max-budget-usd` cap
- [ ] `README.md`, `CHANGELOG.md`, and the nearest `AGENTS.md` reflect any contract change
- [ ] No secrets, including `SUBQ_API_KEY`, appear in the diff

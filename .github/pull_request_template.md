<!-- Thanks for contributing! Keep PRs focused. See CONTRIBUTING.md. -->

## What & why

<!-- What does this change and why? Link any issue. -->

## Checklist

- [ ] `ruff check src tests` and `ruff format --check src tests` pass
- [ ] `mypy src` is clean (strict)
- [ ] `pytest -m "not slow and not gpu"` passes; coverage did not drop
- [ ] `CHANGELOG.md` updated under `[Unreleased]`
- [ ] If the JSON contract changed: `SCHEMA_VERSION` bumped and the
      `tests/fixtures/*.json` snapshots regenerated
- [ ] No new scientific overclaiming; the "Not a brain scan" framing is intact
- [ ] No fabricated benchmark/cost numbers (figures come from a real run)

## Notes for the reviewer

<!-- Anything non-obvious: trade-offs, follow-ups, things you're unsure about. -->

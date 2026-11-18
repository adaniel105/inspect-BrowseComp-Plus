# Automated Checks

`make check` runs every gate CI runs:

```bash
uv run ruff check
uv run ruff format --check
uv run basedpyright src tests
uv run inspect-evals-lint --all
uv run inspect-evals-readmes generate --check
uv run pre-commit run --all-files
```

The last step runs zizmor, actionlint, mdformat, `uv-lock` and the standard pre-commit hooks. `make test` runs pytest; slow tests need `uv run pytest --runslow`.

CI uses the shared Python workflow in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) and the eval-specific checks in [`.github/workflows/eval-checks.yml`](.github/workflows/eval-checks.yml). The register-style lint, which treats this as a single-eval repository, is:

```bash
uv run inspect-evals-lint --root . --preset single-eval --all
```

Rule documentation is in [inspect-evals-lint](https://github.com/Generality-Labs/inspect-evals-lint/tree/main/docs/rules) and `uv run inspect-evals-lint --explain <code>`.

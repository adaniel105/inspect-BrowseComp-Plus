# Validating BrowseComp-Plus locally

This walks through checking the package, running the eval, and adding a local entry to the inspect_evals register.

## 1. Install and check the package

```bash
cd /path/to/BrowseComp-Plus
uv sync
```

`uv sync` creates the virtual environment and installs the package in editable mode, including the `[project.entry-points.inspect_ai]` registration.

Run the checks:

```bash
make test          # unit + mock end-to-end tests, no Hugging Face download
make check         # ruff, basedpyright, lint, README generation, pre-commit
```

`make check` runs `pre-commit`, which needs a Git repository. If this checkout is not one:

```bash
git init
git add -A
git commit -m "BrowseComp-Plus eval"
```

The register-style lint is also useful:

```bash
uv run inspect-evals-lint --root . --preset single-eval --all
```

## 2. Confirm the task is registered

Check the entry point directly:

```bash
uv run python - <<'PY'
from importlib.metadata import entry_points

for ep in entry_points(group="inspect_ai"):
    if "browsecomp" in ep.name:
        print(ep.name, "->", ep.load())
PY
```

Check that Inspect discovers the task without constructing it:

```bash
uv run inspect list tasks src
```

Expected:

```text
src/browsecomp_plus/browsecomp_plus.py@browsecomp_plus
```

## 3. Run the eval

The first run downloads the query file (2.8 GB), the corpus (1.76 GB), and builds a SQLite index (roughly 4–6 GB). Both are cached; later runs are offline. Point the cache at a disk with space if needed:

```bash
export INSPECT_EVALS_CACHE_DIR=/path/to/big-disk/inspect-evals-cache
```

A smoke run with the mock model. It still builds the real corpus index, so it is not free:

```bash
uv run inspect eval browsecomp_plus/browsecomp_plus \
  --model mockllm/model \
  --limit 1
```

A real run:

```bash
export OPENAI_API_KEY=...
uv run inspect eval browsecomp_plus/browsecomp_plus \
  --model openai/gpt-5-nano \
  --limit 5
```

The oracle ablation:

```bash
uv run inspect eval browsecomp_plus/browsecomp_plus \
  -T mode=oracle \
  --model openai/gpt-5-nano \
  --limit 5
```

A separate judge for paper parity (the paper uses Qwen3-32B):

```bash
uv run inspect eval browsecomp_plus/browsecomp_plus \
  -T scorer_model=qwen/qwen3-32b \
  --model openai/gpt-5-nano \
  --limit 5
```

Tune retrieval:

```bash
uv run inspect eval browsecomp_plus/browsecomp_plus \
  -T k=10 \
  -T include_get_document=true \
  -T snippet_max_chars=4096 \
  --limit 5
```

Inspect the run:

```bash
uv run inspect view
```

The full 830-query run is the same command without `--limit`.

## 4. Add a local inspect_evals register entry

The register is metadata in the `UKGovernmentBEIS/inspect_evals` repository. It does not host the eval; users clone this repository at the pinned commit and run the task file.

First, make this repository public on GitHub and record the commit SHA:

```bash
git rev-parse HEAD
# e.g. 0123456789abcdef0123456789abcdef01234567
```

Then clone inspect_evals and add `register/browsecomp_plus/eval.yaml`:

```bash
git clone https://github.com/UKGovernmentBEIS/inspect_evals
cd inspect_evals
mkdir -p register/browsecomp_plus
```

```yaml
full_title: "BrowseComp-Plus: A More Fair and Transparent Evaluation Benchmark of Deep-Research Agent"
common_title: "BrowseComp-Plus"
description: |
  A benchmark for deep-research agents that replaces BrowseComp's live web search with a fixed, curated corpus of ~100K human-verified documents. Each of its 830 queries carries human-verified evidence and gold documents and mined hard negatives, so retrieval and reasoning can be measured separately.
arxiv: "https://arxiv.org/abs/2508.06600"
contributors:
  - adaniel105
tags:
  - Agent
metadata:
  requires:
    internet: true
tasks:
  - name: browsecomp_plus
    task_path: src/browsecomp_plus/browsecomp_plus.py
source:
  repository_url: https://github.com/adaniel105/browsecomp-plus
  repository_commit: 0123456789abcdef0123456789abcdef01234567
  maintainers:
    - adaniel105
```

Generate the register documentation and validate the entry:

```bash
uv sync
uv run python tools/generate_readmes.py --create-missing-readmes
uv run inspect-evals-lint --root /path/to/BrowseComp-Plus --preset single-eval --all
```

`tools/generate_readmes.py` should create the BrowseComp-Plus documentation entry. `inspect-evals-lint` should report all required checks passed; warnings count as passing.

The register points at `repository_commit`, so commit and push before submitting. For a fully local check, the lint uses `--root` and does not need the public URL; the automated PR checks do.

## 5. Run the eval the way a register user would

A register user clones this repository at the pinned commit and runs the task file directly:

```bash
git clone https://github.com/adaniel105/browsecomp-plus
cd browsecomp-plus
uv sync
uv run inspect eval src/browsecomp_plus/browsecomp_plus.py \
  --model openai/gpt-5-nano \
  --limit 1
```

That path does not depend on the entry point or on the inspect_evals checkout.

## 6. Full validation for a submission

1. Run the full 830-query eval with two small models, or with one model and one oracle run, writing logs under `logs/`.

2. Check `make test` and `make check` are green.

3. Confirm the run has the expected metrics:

   ```bash
   uv run inspect view
   ```

   The scorer should report `browsecomp_plus_accuracy`, `calibration_error`, `rms_calibration_error`, `retrieval_recall`, `search_calls`, `citation_coverage`, `citation_precision` and `citation_recall`.

4. Upload the two log files as described in `inspect_evals/register/README.md` and open the Register Eval Submission issue.

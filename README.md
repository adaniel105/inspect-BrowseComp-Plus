# BrowseComp-Plus for Inspect

An [Inspect AI](https://inspect.aisi.org.uk/) implementation of
[BrowseComp-Plus](https://arxiv.org/abs/2508.06600) (Chen et al., 2025):
deep-research evaluation against a fixed, curated corpus of ~100K
human-verified documents. Each of the 830 queries carries human-verified
evidence and gold documents, so retrieval, citations and answer accuracy are
scored separately. BrowseComp-Plus extends OpenAI's
[BrowseComp](https://arxiv.org/abs/2504.12516) by replacing live web search
with the fixed corpus.

See [src/browsecomp_plus/README.md](src/browsecomp_plus/README.md) for the
task, dataset, scoring, differences from the paper and results.

## Getting started

```bash
uv sync
uv run pre-commit install
uv run inspect eval browsecomp_plus/browsecomp_plus --model anthropic/claude-sonnet-5-5
uv run inspect view
```

Put `INSPECT_EVAL_MODEL` and your API keys in a `.env` file (it is git-ignored) to avoid passing `--model` each time.

The dev dependencies include the `anthropic` and `openai` SDKs. Inspect needs one package per model provider, so add the package for any other provider with `uv add --dev <package>`; Inspect's error message names the package when it is missing.

## Running on Colab with a local model

[`notebooks/browsecomp_plus_colab.ipynb`](notebooks/browsecomp_plus_colab.ipynb) pulls this
repository, downloads the fixed corpus, downloads a Hugging Face model, serves it locally with
vLLM, and runs the eval against `http://127.0.0.1:8000`. The agent and judge are local; no
OpenRouter or other hosted model API is used. It needs a Colab **GPU** runtime (A100 or L4
recommended; a T4 can run a <=4B model). A full 830-query run is a long job, so the notebook
defaults to a reproducible 50-query subset and explains what to record when publishing logs.
If this repository is private, add a read-only GitHub token as the Colab secret
`GITHUB_TOKEN` before running the clone cell.

## Checks and tests

```bash
make check   # ruff, basedpyright, inspect-evals-lint, generated README sections, pre-commit
make test    # pytest
```

Slow tests run with `uv run pytest --runslow`. See [CONTRIBUTING.md](CONTRIBUTING.md) for the other gates and markers.

## Layout

```text
src/browsecomp_plus/        task, prompts, utils, searcher, eval.yaml, README.md
tests/browsecomp_plus/      its tests
src/examples/            gpqa, agentic, llm_judge: worked examples, see Examples below
tests/examples/          their tests
notebooks/               Colab notebook for a local-model run (vLLM, no hosted API)
agent_artefacts/trajectory_analysis/inspect_scout/   Scout scanners for the transcript audit
NOTICE, third-party-licenses/   attribution and license texts for adapted code and data
```

## Examples

`src/examples/` holds worked examples that are separate from your eval. They are not registered as a package, so run them by file path:

```bash
uv run inspect eval src/examples/gpqa/gpqa.py --limit 5
uv run inspect eval src/examples/agentic/agentic.py                        # ReAct agent, needs Docker
uv run inspect eval src/examples/agentic/agentic.py -T agent=claude_code   # Claude Code through inspect_swe
uv run inspect eval src/examples/llm_judge/llm_judge.py
```

When your eval works, commit your changes and remove the examples with `uvx copier update --defaults --data include_examples=false`, then run `uv sync`. The update deletes `src/examples/` and `tests/examples/`, drops the `inspect-swe` dev dependency and the examples line in `AGENTS.md`, and applies any newer template release. An update never changes `README.md`, so delete this section and the two examples lines under Layout by hand.

## Skills

The `inspect-evals` skills (create-eval, investigate-dataset, ensure-test-coverage, read-eval-logs, check-trajectories-workflow, eval-validity-review, eval-report-workflow) come from [Generality-Labs/agent-skills](https://github.com/Generality-Labs/agent-skills).

- Claude Code: open this folder and trust it. The plugin loads from `.claude/settings.json`; skills appear as `/inspect-evals:<name>`.
- Codex: `codex plugin marketplace add Generality-Labs/agent-skills` then `codex plugin add inspect-evals@generality`, once per machine.
- Other agents: `npx skills add Generality-Labs/agent-skills --agent <agent>`.

## Keeping up with the template

A weekly workflow runs `copier update` and opens a pull request when the template changed.
`README.md`, `src/browsecomp_plus/` and `tests/browsecomp_plus/` are never overwritten by an update.

## Eval documentation

See [src/browsecomp_plus/README.md](src/browsecomp_plus/README.md).

## License and attribution

MIT, Copyright (c) 2026 adaniel105. This eval adapts code, prompts and
metric definitions from MIT-licensed projects. The per-file mapping and full
license texts are in [NOTICE](NOTICE) and
[third-party-licenses/](third-party-licenses/). The BrowseComp-Plus datasets
are downloaded at runtime and are not redistributed in this repository; see
the [eval README](src/browsecomp_plus/README.md#attribution-and-third-party-licenses)
for dataset revisions and citations.

# browsecomp-plus

Extending the original BrowseComp benchmark by evaluating LLM responses against a fixed, curated corpus of ~100K human-verified documents

<!-- Contributors: Automatically Generated -->
Contributed by [@adaniel105](https://github.com/adaniel105)
<!-- /Contributors: Automatically Generated -->

<!-- Usage: Automatically Generated -->
## Usage

First, install dependencies:

```bash
uv sync
```

Then run evaluations:

```bash
uv run inspect eval browsecomp_plus/browsecomp_plus --model openai/gpt-5-nano
```

You can also import tasks as Python objects:

```python
from inspect_ai import eval
from browsecomp_plus import browsecomp_plus
eval(browsecomp_plus)
```

If your directory name doesn't match your package name but you have registered your eval task, you can also run:

```bash
uv run inspect eval browsecomp_plus --model openai/gpt-5-nano
```

After running evaluations, view logs with:

```bash
uv run inspect view
```

If you don't want to specify `--model` each time, create a `.env` file:

```bash
INSPECT_EVAL_MODEL=anthropic/claude-opus-4-1-20250805
ANTHROPIC_API_KEY=<anthropic-api-key>
```
<!-- /Usage: Automatically Generated -->

<!-- Options: Automatically Generated -->
## Options

You can control a variety of options from the command line. For example:

```bash
uv run inspect eval browsecomp_plus/browsecomp_plus --limit 10
uv run inspect eval browsecomp_plus/browsecomp_plus --max-connections 10
uv run inspect eval browsecomp_plus/browsecomp_plus --temperature 0.5
```

See `uv run inspect eval --help` for all available options.
<!-- /Options: Automatically Generated -->

<!-- Parameters: Automatically Generated -->
## Parameters

### `browsecomp_plus`

- `mode` (Literal['search', 'oracle']): `search` runs the retrieval agent; `oracle` puts every evidence document in the prompt and generates one answer. (default: `'search'`)
- `num_samples` (int | None): Maximum number of queries to load. The full set has 830. (default: `None`)
- `scorer_model` (str | Model | None): Model used to grade answers. Defaults to the evaluated model, as in the inspect BrowseComp eval. (default: `None`)
- `solver` (Solver | None): Custom solver. Overrides `mode`, `searcher` and the retrieval settings. Retrieval and citation metrics will be zero unless the solver uses the `search` and `get_document` tools. (default: `None`)
- `searcher` (browsecomp_plus.searcher.BaseSearcher | None): Custom retriever. Defaults to BM25 over the fixed corpus. (default: `None`)
- `k` (int): Number of search results returned per query. (default: `5`)
- `snippet_max_chars` (int | None): Maximum characters of each search result snippet. The paper truncates to 512 tokens; 2,048 characters is a close dependency-free approximation. (default: `2048`)
- `include_get_document` (bool): Add the get_document tool in search mode. (default: `False`)
- `corpus_db` (str | pathlib.Path | None): Path to a prebuilt SQLite corpus index. The default is a cached index under the Inspect evals cache directory. (default: `None`)
- `sandbox` (str | tuple[str, str] | SandboxEnvironmentSpec | None): Optional sandbox for a custom solver that requires one. (default: `None`)
<!-- /Parameters: Automatically Generated -->

## Dataset

BrowseComp-Plus has two pinned Hugging Face datasets:

| Dataset | Revision | Size | Contents |
| --- | --- | --- | --- |
| [`Tevatron/browsecomp-plus`](https://huggingface.co/datasets/Tevatron/browsecomp-plus) | `144cff8e35b5eaef7e526346aa60774a9deb941f` | 830 queries, 2.8 GB | `query_id`, encrypted `query` and `answer`, `evidence_docs`, `gold_docs`, `negative_docs` |
| [`Tevatron/browsecomp-plus-corpus`](https://huggingface.co/datasets/Tevatron/browsecomp-plus-corpus) | `b27b02bc3e45511b8b82a13e6f90ce761df726f6` | 100,195 documents, 1.76 GB | `docid`, `text`, `url` |

The query file is 2.8 GB because it embeds the encrypted text of every
evidence, gold and negative document. The eval downloads it as pinned parquet
shards, reads one row at a time, and keeps only the query, answer and docids;
document text is read from the corpus. A small `num_samples` run only
downloads the shards it needs. Both fields and docids are obfuscated with the
same XOR scheme as BrowseComp, using the public `DEFAULT_CANARY` from the
upstream `decrypt_dataset.py`:

```python
Sample(
    id="browsecomp_plus_769",
    input=decrypt(record["query"], DEFAULT_CANARY),
    target=decrypt(record["answer"], DEFAULT_CANARY),
    metadata={
        "query_id": "769",
        "evidence_docids": ["5412", "82002", ...],
        "gold_docids": ["5412", "82002", ...],
    },
)
```

`query_id` is plaintext and is used as-is.

**First run.** The query file is 2.8 GB, the corpus is 1.76 GB, and the local
SQLite index is roughly 4–6 GB. Downloads and index construction happen once;
the index is cached under `$INSPECT_EVALS_CACHE_DIR/browsecomp_plus/` (or the
platform cache directory). Point `INSPECT_EVALS_CACHE_DIR` at a disk with
space, or pass `corpus_db=` a prebuilt index. After the index exists, the
eval makes no network requests.

The corpus is downloaded as a pinned parquet snapshot and read from local
files, rather than streamed row by row, so a slow link cannot time out
mid-build. On a slow connection set a longer read timeout:

```bash
export HF_HUB_DOWNLOAD_TIMEOUT=600
```

### Retrieval

The agent sees two tools:

- `search(query)` returns the top `k=5` documents as `{docid, score, snippet}`.
- `get_document(docid)` returns one document's full text. It is off by default,
  matching the paper's main configuration.

The default retriever is `BM25Searcher` in `searcher.py`: SQLite FTS5 over the
corpus with Porter stemming. The corpus is stored contentlessly in FTS5 plus
zlib-compressed text, so the cache does not hold two copies of every document.
To evaluate a different retriever, subclass `BaseSearcher`:

```python
from browsecomp_plus import browsecomp_plus
from browsecomp_plus.searcher import BaseSearcher


class MySearcher(BaseSearcher):
    def search(self, query: str, k: int = 5) -> list[dict]:
        ...

    def get_document(self, docid: str) -> dict | None:
        ...


eval(browsecomp_plus(searcher=MySearcher()))
```

`mode="oracle"` puts every human-verified evidence document in the prompt and
generates one answer, as the paper's oracle upper bound.

## Scoring

Answers are graded by an LLM with the BrowseComp-Plus / BrowseComp grader
prompt (`GRADER_TEMPLATE`, Appendix F of the paper). By default the grader is
the model under evaluation, matching the inspect BrowseComp eval; pass
`scorer_model="qwen/qwen3-32b"` (or another judge) for paper parity. The paper
uses Qwen3-32B.

The task reports:

| Metric | Definition |
| --- | --- |
| `browsecomp_plus_accuracy` | Mean of the judge's CORRECT/INCORRECT verdict |
| `calibration_error` | Expected calibration error (10 bins) over the model's confidence, identical to the inspect BrowseComp metric |
| `rms_calibration_error` | Root-mean-square calibration error with 100-sample bins, the HLE variant the BrowseComp-Plus paper reports |
| `retrieval_recall` | Mean fraction of a query's `evidence_docids` returned by `search` (and `get_document`, when enabled) during the run |
| `search_calls` | Mean number of `search` tool invocations per query |
| `citation_coverage` | Fraction of scored responses citing at least one document |
| `citation_precision` | Over responses with citations: cited docids that are evidence docids / cited docids |
| `citation_recall` | Over responses with citations: cited docids that are evidence docids / evidence docids |

The query prompt asks the model to cite evidence docids inline in its
explanation, for example `[20]`; both `[docid]` and `【docid】` forms are read.
A grader reply without a readable `correct: yes|no` line is left unscored
rather than counted as incorrect.

`rms_calibration_error` includes the final partial bin. The upstream
`calib_err` loop stops one bin early, so its last 100-sample bin is omitted;
the two values can differ slightly on a full run.

## Deviations from the original implementation

| What changed | Why | Expected effect on scores |
| --- | --- | --- |
| SQLite FTS5 Porter BM25 (`k1=1.2`, `b=0.75`) instead of Pyserini/Anserini BM25 (`k1=0.9`, `b=0.4`) or the Qwen3/ReasonIR dense retrievers | No Java, retrieval server or extra dependency; the index is local and cacheable | Retrieval recall, and therefore accuracy, differ from the paper's BM25 row. The searcher is pluggable for exact comparisons |
| Search snippets truncated to 2,048 characters rather than 512 Qwen3-0.6B tokens | Avoids a tokenizer download and keeps the eval offline after setup | Slightly different context per search; 2,048 characters is a close approximation |
| `react` agent instead of the upstream per-provider clients | Native Inspect tool calling | Model-specific tool-call and turn-taking behavior |
| Grader defaults to the model under evaluation rather than Qwen3-32B | Matches the inspect BrowseComp eval and runs without a local vLLM | Judge-dependent accuracy and calibration; set `scorer_model` for paper parity |
| Reports ECE (`calibration_error`) as well as the paper's RMS calibration error | ECE keeps the metric comparable with the inspect BrowseComp eval | Compare RMS to the paper and ECE to BrowseComp |
| Retrieval recall counts `get_document` docids as retrieved | Closer to "documents retrieved during the interaction"; upstream counts search hits only | Only affects `include_get_document=True` |
| Oracle mode does not ask for confidence or citations | Follows the upstream oracle prompt | Calibration and citation metrics are not meaningful in oracle mode |

## Attribution and third-party licenses

This eval adapts code, prompts and metric definitions from MIT-licensed
projects. The full license texts and the per-file mapping are in
[`NOTICE`](../../NOTICE) and [`third-party-licenses/`](../../third-party-licenses/).

| Source | License | Used for |
| --- | --- | --- |
| [inspect_evals BrowseComp](https://github.com/UKGovernmentBEIS/inspect_evals/tree/a243875e33bcfdf40487a6722c74d6d6f76cf358/src/inspect_evals/browse_comp) | MIT | Grader field parsing, `read_verdict`, calibration metric, task/solver/scorer structure, and test cases |
| [openai/simple-evals](https://github.com/openai/simple-evals/blob/652c89d0ca9df547706735883097e9537d40dc47/browsecomp_eval.py) | MIT | `derive_key` and `decrypt`, plus the query/grader template lineage |
| [centerforaisafety/hle](https://github.com/centerforaisafety/hle/tree/7b6be5aad6f9b43af3857de7867f3b52f6e4acb3) | MIT | The `Explanation` / `Exact Answer` / `Confidence` format and grader field layout |
| [texttron/BrowseComp-Plus](https://github.com/texttron/BrowseComp-Plus/tree/046949032b0328319cc9a02663a759ec601d9402) | MIT (code and data) | Query/oracle prompts, canary, searcher interface, citation and RMS calibration metrics, and the datasets |
| [inspect-evals-template](https://github.com/Generality-Labs/inspect-evals-template/tree/v2.0.0) | MIT | Repository scaffolding, checks, examples and agent artefacts |

The SQLite FTS5 `BM25Searcher` (including the parquet snapshot loader) is this
repository's implementation; it does not copy the upstream Pyserini searcher.

### Data

The 830 queries and 100,195-document corpus are downloaded at runtime and are
not redistributed in this repository:

- [`Tevatron/browsecomp-plus`](https://huggingface.co/datasets/Tevatron/browsecomp-plus), revision `144cff8e35b5eaef7e526346aa60774a9deb941f`
- [`Tevatron/browsecomp-plus-corpus`](https://huggingface.co/datasets/Tevatron/browsecomp-plus-corpus), revision `b27b02bc3e45511b8b82a13e6f90ce761df726f6`

The dataset cards declare MIT. The queries are derived from OpenAI's
BrowseComp; cite both papers below.

### Citation

```bibtex
@article{chen2025BrowseCompPlus,
  title={BrowseComp-Plus: A More Fair and Transparent Evaluation Benchmark of Deep-Research Agent},
  author={Chen, Zijian and Ma, Xueguang and Zhuang, Shengyao and Nie, Ping and Zou, Kai and Liu, Andrew and Green, Joshua and Patel, Kshama and Meng, Ruoxi and Su, Mingyi and Sharifymoghaddam, Sahel and Li, Yanxi and Hong, Haoran and Shi, Xinyu and Liu, Xuye and Thakur, Nandan and Zhang, Crystina and Gao, Luyu and Chen, Wenhu and Lin, Jimmy},
  year={2025},
  journal={arXiv preprint arXiv:2508.06600}
}

@misc{wei2025browsecomp,
  title={BrowseComp: A Simple Yet Challenging Benchmark for Browsing Agents},
  author={Wei, Jason and Sun, Zhiqing and Papay, Spencer and McKinney, Scott and Han, Jeffrey and Fulford, Isa and Chung, Hyung Won and Passos, Alex Tachard and Fedus, William and Glaese, Mia},
  year={2025},
  eprint={2504.12516},
  archivePrefix={arXiv},
  primaryClass={cs.CL}
}
```

## Architecture

```mermaid
flowchart LR
    A["Tevatron/browsecomp-plus<br/>830 queries, encrypted"] --> B["decrypt query, answer, docids"]
    B --> C["Sample: input, target,<br/>evidence_docids, gold_docids"]
    D["Tevatron/browsecomp-plus-corpus<br/>100,195 documents"] --> E["SQLite FTS5 corpus index<br/>(cached)"]
    E --> F["search / get_document tools"]
    C --> G["react deep-research agent"]
    F --> G
    C --> H["oracle solver<br/>(evidence documents in prompt)"]
    G --> I["LLM judge"]
    H --> I
    I --> J["accuracy · ECE · RMS<br/>retrieval recall · citations · search calls"]
```

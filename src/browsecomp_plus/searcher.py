"""Fixed-corpus retrieval for BrowseComp-Plus.

The benchmark replaces BrowseComp's live web search with a fixed corpus of
100,195 documents. `BM25Searcher` builds or opens a local SQLite FTS5 index
over that corpus and exposes the two operations the agent needs:

* `search(query, k)` ranks documents with BM25 and returns snippets.
* `get_document(docid)` returns the full text of one document.

The `search` and `get_document` functions at the bottom of the module adapt a
searcher to Inspect tools. `BaseSearcher` is the seam for substituting a dense
retriever without touching the task, prompt or scorer.
"""

import asyncio
import json
import logging
import os
import re
import sqlite3
import zlib
from abc import ABC, abstractmethod
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
from typing import Any

from inspect_ai.tool import Tool, tool

from browsecomp_plus.utils import (
    BROWSECOMP_PLUS_CACHE_DIR,
    BROWSECOMP_PLUS_CORPUS_REVISION,
    BROWSECOMP_PLUS_EXPECTED_DOCS,
    load_corpus_records,
)

logger = logging.getLogger(__name__)

CORPUS_DB_SCHEMA_VERSION = "1"
DEFAULT_K = 5
DEFAULT_SNIPPET_MAX_CHARS = 2048

# The corpus is tokenised with Porter stemming, which is the closest
# dependency-free match to Anserini's English analyzer. FTS5's bm25() uses
# k1=1.2 and b=0.75 rather than Anserini's k1=0.9 and b=0.4, so retrieval
# scores, and therefore fetched documents, differ from the paper's BM25 row.
_TERM_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)


def corpus_db_path() -> Path:
    """Location of the cached SQLite corpus index."""
    return BROWSECOMP_PLUS_CACHE_DIR / f"corpus-{BROWSECOMP_PLUS_CORPUS_REVISION[:12]}.sqlite3"


def _fts_query(query: str, max_terms: int = 64) -> str:
    """Turn a natural-language query into a safe FTS5 OR query.

    FTS5 treats quotes, `AND`, `OR`, `*` and parentheses as operators. Quoting
    every extracted term means a reasoning question cannot raise a syntax
    error, and `OR` matches the default Lucene behaviour upstream.
    """
    terms = _TERM_PATTERN.findall(query)[:max_terms]
    return " OR ".join(f'"{term}"' for term in terms)


def _truncate(text: str, max_chars: int | None) -> str:
    if max_chars is None or max_chars <= 0:
        return text
    return text[:max_chars]


def _decompress(blob: bytes) -> str:
    return zlib.decompress(blob).decode("utf-8", errors="replace")


class BaseSearcher(ABC):
    """The retrieval interface a BrowseComp-Plus agent needs."""

    @abstractmethod
    def search(self, query: str, k: int = DEFAULT_K) -> list[dict[str, Any]]:
        """Return up to `k` results as `{docid, score, snippet}` dictionaries."""

    @abstractmethod
    def get_document(self, docid: str) -> dict[str, Any] | None:
        """Return `{docid, text}` for a document, or None when it is unknown."""

    def search_description(self, k: int = DEFAULT_K) -> str:
        """Description of the search tool passed to the model."""
        return (
            f"Perform a search on a knowledge source. Returns top-{k} hits with "
            "docid, score, and snippet. The snippet contains the document's "
            "contents (may be truncated based on token limits)."
        )

    def get_document_description(self) -> str:
        """Description of the get_document tool passed to the model."""
        return "Retrieve a full document by its docid."


class BM25Searcher(BaseSearcher):
    """BM25 retrieval over the fixed BrowseComp-Plus corpus.

    The index is a contentless SQLite FTS5 table for the inverted index plus a
    table of zlib-compressed document text. That keeps the cache smaller than
    storing the text twice, and decompression of five documents per search is
    cheap.
    """

    def __init__(
        self,
        db_path: str | Path,
        snippet_max_chars: int | None = DEFAULT_SNIPPET_MAX_CHARS,
    ) -> None:
        self.db_path = Path(db_path)
        self.snippet_max_chars = snippet_max_chars

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def search(self, query: str, k: int = DEFAULT_K) -> list[dict[str, Any]]:
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")

        match = _fts_query(query)
        if not match:
            return []

        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT m.docid, bm25(docs) AS rank, m.text "
                "FROM docs JOIN doc_meta m ON m.rowid = docs.rowid "
                "WHERE docs MATCH ? ORDER BY rank LIMIT ?",
                (match, k),
            ).fetchall()

        results: list[dict[str, Any]] = []
        for docid, rank, text_blob in rows:
            text = _decompress(text_blob)
            results.append(
                {
                    "docid": str(docid),
                    "score": round(-float(rank), 6),
                    "snippet": _truncate(text, self.snippet_max_chars),
                }
            )
        return results

    def get_document(self, docid: str) -> dict[str, Any] | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT m.text FROM doc_meta m WHERE m.docid = ?",
                (str(docid),),
            ).fetchone()
        if row is None:
            return None
        return {"docid": str(docid), "text": _decompress(row[0])}


def _flush_batch(
    connection: sqlite3.Connection,
    text_batch: list[tuple[int, str]],
    meta_batch: list[tuple[int, str, str, bytes]],
) -> None:
    connection.executemany(
        "INSERT INTO docs(rowid, text) VALUES (?, ?)",
        text_batch,
    )
    connection.executemany(
        "INSERT INTO doc_meta(rowid, docid, url, text) VALUES (?, ?, ?, ?)",
        meta_batch,
    )


def build_corpus_db(
    db_path: str | Path,
    records: Iterable[dict[str, Any]],
    doc_count: int = BROWSECOMP_PLUS_EXPECTED_DOCS,
) -> None:
    """Build the SQLite FTS5 corpus index atomically from corpus records.

    Args:
        db_path: Destination of the index. Existing files are replaced.
        records: Iterable of `{docid, text, url}` records.
        doc_count: Expected number of documents. A mismatch raises, because a
            short read would silently change retrieval results.
    """
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    building = path.with_name(f"{path.name}.{os.getpid()}.building")
    building.unlink(missing_ok=True)

    connection = sqlite3.connect(building)
    try:
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute(
            "CREATE VIRTUAL TABLE docs USING fts5(text, content='', tokenize='porter unicode61')"
        )
        connection.execute(
            "CREATE TABLE doc_meta("
            "rowid INTEGER PRIMARY KEY, docid TEXT UNIQUE NOT NULL, "
            "url TEXT NOT NULL, text BLOB NOT NULL)"
        )
        connection.execute("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)")

        text_batch: list[tuple[int, str]] = []
        meta_batch: list[tuple[int, str, str, bytes]] = []
        count = 0
        for record in records:
            count += 1
            text = str(record.get("text") or "")
            text_batch.append((count, text))
            meta_batch.append(
                (
                    count,
                    str(record["docid"]),
                    str(record.get("url") or ""),
                    zlib.compress(text.encode("utf-8"), level=6),
                )
            )
            if len(text_batch) >= 1000:
                _flush_batch(connection, text_batch, meta_batch)
                text_batch.clear()
                meta_batch.clear()
                if count % 10_000 == 0:
                    logger.info("Indexed %d corpus documents", count)

        if text_batch:
            _flush_batch(connection, text_batch, meta_batch)

        if count != doc_count:
            raise ValueError(
                f"Expected {doc_count} corpus documents, indexed {count}. "
                f"Check the pinned revision {BROWSECOMP_PLUS_CORPUS_REVISION}."
            )

        connection.executemany(
            "INSERT INTO meta(key, value) VALUES (?, ?)",
            [
                ("schema_version", CORPUS_DB_SCHEMA_VERSION),
                ("corpus_revision", BROWSECOMP_PLUS_CORPUS_REVISION),
                ("doc_count", str(count)),
            ],
        )
        connection.commit()
        connection.execute("PRAGMA optimize")
    except BaseException:
        connection.close()
        building.unlink(missing_ok=True)
        raise

    connection.close()
    os.replace(building, path)


def _is_valid_corpus_db(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with closing(sqlite3.connect(path)) as connection:
            meta = dict(connection.execute("SELECT key, value FROM meta").fetchall())
            count = connection.execute("SELECT count(*) FROM doc_meta").fetchone()[0]
    except sqlite3.Error:
        return False

    return (
        meta.get("schema_version") == CORPUS_DB_SCHEMA_VERSION
        and meta.get("corpus_revision") == BROWSECOMP_PLUS_CORPUS_REVISION
        and count == BROWSECOMP_PLUS_EXPECTED_DOCS
    )


def ensure_corpus_db(db_path: str | Path | None = None) -> Path:
    """Return a valid corpus index, building it from Hugging Face if needed."""
    path = Path(db_path) if db_path is not None else corpus_db_path()
    if _is_valid_corpus_db(path):
        return path

    logger.info("Building BrowseComp-Plus corpus index at %s", path)
    build_corpus_db(path, load_corpus_records(), doc_count=BROWSECOMP_PLUS_EXPECTED_DOCS)
    return path


@tool(max_output=0)
def search(searcher: BaseSearcher, k: int = DEFAULT_K) -> Tool:
    """Search the fixed BrowseComp-Plus corpus."""

    async def execute(query: str) -> str:
        """Perform a search on the fixed BrowseComp-Plus corpus.

        Returns the top-k hits with docid, score, and snippet. The snippet
        contains the document's contents, truncated to the configured limit.

        Args:
            query: The search query.
        """
        results = await asyncio.to_thread(searcher.search, query, k)
        return json.dumps(results, indent=2)

    return execute


@tool(max_output=0)
def get_document(searcher: BaseSearcher) -> Tool:
    """Retrieve a full document by its docid."""

    async def execute(docid: str) -> str:
        """Retrieve the full text of a document.

        Args:
            docid: Document ID to retrieve.
        """
        document = await asyncio.to_thread(searcher.get_document, docid)
        if document is None:
            return json.dumps({"error": f"Document with docid '{docid}' not found"})
        return json.dumps(document, indent=2)

    return execute

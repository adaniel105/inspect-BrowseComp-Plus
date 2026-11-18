import json
from typing import cast

import pytest

from browsecomp_plus.searcher import (
    BaseSearcher,
    BM25Searcher,
    build_corpus_db,
    get_document,
    search,
)


def build_test_db(tmp_path):
    db_path = tmp_path / "corpus.sqlite3"
    build_corpus_db(
        db_path,
        [
            {
                "docid": "1",
                "text": "Queen Arwa University held a graduation ceremony in 2003.",
                "url": "https://example.com/1",
            },
            {
                "docid": "2",
                "text": "The largest planet in the solar system is Jupiter.",
                "url": "https://example.com/2",
            },
            {
                "docid": "3",
                "text": "Arwa University cultural activities took place in Yemen.",
                "url": "https://example.com/3",
            },
        ],
        doc_count=3,
    )
    return db_path


def test_search_returns_ranked_results(tmp_path) -> None:
    searcher = BM25Searcher(build_test_db(tmp_path), snippet_max_chars=None)

    results = searcher.search("Arwa University", k=2)

    assert results
    assert {result["docid"] for result in results} <= {"1", "3"}
    assert all(result["score"] > 0 for result in results)
    assert all("snippet" in result for result in results)


def test_search_truncates_snippets(tmp_path) -> None:
    searcher = BM25Searcher(build_test_db(tmp_path), snippet_max_chars=10)

    results = searcher.search("Arwa", k=1)

    assert len(results[0]["snippet"]) == 10


def test_get_document(tmp_path) -> None:
    searcher = BM25Searcher(build_test_db(tmp_path))

    document = searcher.get_document("2")

    assert document is not None
    assert document["docid"] == "2"
    assert "Jupiter" in document["text"]
    assert searcher.get_document("missing") is None


def test_empty_and_operator_queries_are_safe(tmp_path) -> None:
    searcher = BM25Searcher(build_test_db(tmp_path))

    assert searcher.search("   !!!   ") == []
    assert searcher.search('"Arwa" AND (University OR *planets*)') != []


def test_build_rejects_wrong_document_count(tmp_path) -> None:
    with pytest.raises(ValueError, match="Expected 10 corpus documents"):
        build_corpus_db(
            tmp_path / "corpus.sqlite3",
            [{"docid": "1", "text": "one", "url": ""}],
            doc_count=10,
        )


def test_ensure_corpus_db_builds_once(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    import browsecomp_plus.searcher as searcher_module

    records = [
        {"docid": "1", "text": "Arwa University", "url": ""},
        {"docid": "2", "text": "Jupiter", "url": ""},
        {"docid": "3", "text": "Yemen", "url": ""},
    ]
    monkeypatch.setattr(searcher_module, "BROWSECOMP_PLUS_EXPECTED_DOCS", 3)
    monkeypatch.setattr(searcher_module, "load_corpus_records", lambda: iter(records))

    path = searcher_module.ensure_corpus_db(tmp_path / "corpus.sqlite3")

    assert path.is_file()

    def fail_if_rebuilt():
        raise AssertionError("a valid corpus index should not be rebuilt")

    monkeypatch.setattr(searcher_module, "load_corpus_records", fail_if_rebuilt)
    assert searcher_module.ensure_corpus_db(path) == path


class FakeSearcher(BaseSearcher):
    def search(self, query: str, k: int = 5) -> list[dict]:
        return [{"docid": "1", "score": 1.0, "snippet": query}]

    def get_document(self, docid: str) -> dict | None:
        return {"docid": docid, "text": "text"} if docid == "1" else None


@pytest.mark.asyncio
async def test_search_tool_returns_json() -> None:
    tool = search(FakeSearcher(), k=1)

    result = json.loads(cast(str, await tool("question")))

    assert result == [{"docid": "1", "score": 1.0, "snippet": "question"}]


@pytest.mark.asyncio
async def test_get_document_tool_returns_json() -> None:
    tool = get_document(FakeSearcher())

    assert json.loads(cast(str, await tool("1"))) == {"docid": "1", "text": "text"}
    assert "error" in json.loads(cast(str, await tool("missing")))

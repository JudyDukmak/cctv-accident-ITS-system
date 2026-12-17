"""procedure_chunks tests (Week 12 P8/P9). Every test runs inside ONE outer transaction that is rolled back, so the
loaded library is never changed; the events tables are counted before and after the module and must be unchanged.
The embedding model and the reranker are replaced by fakes (monkeypatch), so the tests need no model download.

Run: .venv-event-service\\Scripts\\python.exe -m pytest tests -v
"""
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, insert, inspect, select, text
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

import event_service.procedures as P
from event_service.api import app, get_session
from event_service.database import event_status_changes, events, get_engine

WORD = "zxqvplorbtestword"  # a token that does not occur in the corpus


def unit(i):
    v = np.zeros(P.EMBED_DIM, dtype=np.float32)
    v[i] = 1.0
    return v


TEST_ROWS = [
    {"chunk_id": "TEST-DOC#p001#c00", "doc_id": "TEST-DOC", "section_path": "1 > 1.1", "page_start": 1, "page_end": 1,
     "timeline_stage": "T1", "n_tokens": 12, "text": f"Verify the {WORD} incident on the CCTV feed before dispatch.",
     "sha256": "0" * 64, "corpus_version": "test", "embedding": unit(0).tolist()},
    {"chunk_id": "TEST-DOC#p002#c00", "doc_id": "TEST-DOC", "section_path": "2", "page_start": 2, "page_end": 3,
     "timeline_stage": "T4", "n_tokens": 9, "text": "Set up advance warning signs and a taper upstream.",
     "sha256": "1" * 64, "corpus_version": "test", "embedding": unit(1).tolist()},
]


def ev_counts():
    with get_engine().connect() as c:
        return (c.execute(select(func.count()).select_from(events)).scalar_one(),
                c.execute(select(func.count()).select_from(event_status_changes)).scalar_one(),
                c.execute(select(func.count()).select_from(events).where(events.c.status == "unverified")).scalar_one(),
                c.execute(select(func.count()).select_from(P.procedure_chunks)).scalar_one())


@pytest.fixture(scope="module", autouse=True)
def nothing_changes():
    try:
        with get_engine().connect() as c:
            if not inspect(c).has_table("procedure_chunks"):
                pytest.skip("procedure_chunks missing: run scripts/load_procedure_chunks.py first")
    except OperationalError as e:
        pytest.skip(f"database not reachable: {e.orig}")
    before = ev_counts()
    yield
    assert ev_counts() == before, f"a test changed stored data: {before} -> {ev_counts()}"


@pytest.fixture
def conn():
    c = get_engine().connect()
    tx = c.begin()
    try:
        c.execute(insert(P.procedure_chunks), TEST_ROWS)
        yield c
    finally:
        tx.rollback()
        c.close()


@pytest.fixture
def fake_models(monkeypatch):
    monkeypatch.setattr(P, "embed_query", lambda q: unit(0) if WORD in q else unit(1))

    class FakeReranker:
        def predict(self, pairs, show_progress_bar=False):
            return [float(WORD in t) + 0.001 * len(t) / 1000 for _, t in pairs]

    monkeypatch.setattr(P, "reranker", lambda: FakeReranker())


def test_table_definition():
    with get_engine().connect() as c:
        cols = {r[0]: r[1] for r in c.execute(text(
            "SELECT column_name, data_type FROM information_schema.columns WHERE table_name = 'procedure_chunks'"))}
        idx = dict(c.execute(text("SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'procedure_chunks'")).all())
    assert {"chunk_id", "doc_id", "section_path", "page_start", "page_end", "timeline_stage", "n_tokens", "text",
            "tsv", "embedding", "corpus_version", "sha256"} <= set(cols)
    assert cols["tsv"] == "tsvector"
    assert "USING gin (tsv)" in idx["ix_procedure_chunks_tsv"]
    assert "USING hnsw (embedding vector_cosine_ops)" in idx["ix_procedure_chunks_embedding_hnsw"]


def test_generated_tsv_and_duplicate_id(conn):
    tsv = conn.execute(text("SELECT tsv::text FROM procedure_chunks WHERE chunk_id = :c"),
                       {"c": TEST_ROWS[0]["chunk_id"]}).scalar_one()
    assert WORD in tsv and "'verifi'" in tsv  # english stemming
    sp = conn.begin_nested()
    with pytest.raises(IntegrityError):
        conn.execute(insert(P.procedure_chunks), TEST_ROWS[:1])
    sp.rollback()


def test_hybrid_search_finds_test_chunk(conn, fake_models):
    out = P.search_procedures(conn, f"{WORD} verify", k=5)
    assert out[0]["chunk_id"] == TEST_ROWS[0]["chunk_id"]
    assert out[0]["fts_rank"] == 1 and out[0]["vec_rank"] == 1
    assert out[0]["rrf_score"] == pytest.approx(2 / 61)
    assert len(out) <= 5 and set(out[0]) >= {"chunk_id", "doc_id", "page_start", "page_end", "text", "score"}


def test_search_without_rerank_orders_by_rrf(conn, fake_models):
    out = P.search_procedures(conn, f"{WORD}", k=3, rerank=False)
    assert out[0]["chunk_id"] == TEST_ROWS[0]["chunk_id"]
    assert [o["score"] for o in out] == sorted([o["score"] for o in out], reverse=True)


def test_empty_query_and_ids(conn):
    assert P.search_procedures(conn, "   ") == []
    assert P.chunk_ids_exist(conn, [TEST_ROWS[1]["chunk_id"], "NOPE#p001#c00"]) == {
        TEST_ROWS[1]["chunk_id"]: True, "NOPE#p001#c00": False}


# ---- API
@pytest.fixture
def client(conn):
    s = Session(bind=conn, join_transaction_mode="create_savepoint")
    app.dependency_overrides[get_session] = lambda: s
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.pop(get_session, None)
        s.close()


def test_api_chunk_by_id(client):
    r = client.get("/procedures/chunks/TEST-DOC%23p002%23c00")
    assert r.status_code == 200
    j = r.json()
    assert (j["chunk_id"], j["page_start"], j["page_end"], j["corpus_version"]) == ("TEST-DOC#p002#c00", 2, 3, "test")
    assert client.get("/procedures/chunks/NOPE%23p001%23c00").status_code == 404


def test_api_search(client, fake_models):
    r = client.get("/procedures/search", params={"q": f"{WORD} incident", "k": 2})
    assert r.status_code == 200
    j = r.json()
    assert j["k"] == 2 and len(j["results"]) <= 2 and j["results"][0]["chunk_id"] == "TEST-DOC#p001#c00"
    assert client.get("/procedures/search", params={"q": "", "k": 2}).status_code == 422
    assert client.get("/procedures/search", params={"q": "x", "k": 0}).status_code == 422
    assert client.get("/procedures/search", params={"q": "x", "k": 21}).status_code == 422

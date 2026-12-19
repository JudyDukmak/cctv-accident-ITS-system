"""Arms v1 Arm 3 search tests (results/assistant/arms_rule_v1_arm3.txt): search_procedures(mode="fts") and
GET /procedures/search?mode=fts, and the default (hybrid) search unchanged.

READ ONLY: every test runs on the loaded procedure library inside a transaction set READ ONLY that is rolled back (no
test rows are inserted). The default-search test uses the real embedding model and reranker from the local Hugging Face
cache (offline) and compares with results/assistant/arms_v1_arm3_default_search_before.json (recorded from the API
before the Arm 3 code edit) and with the archived procedures.py (results/assistant/archive_arms_v1_arm3_code).

Run: .venv-event-service\\Scripts\\python.exe -m pytest tests -q
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import inspect, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

import event_service.procedures as P
from event_service.api import app, get_session
from event_service.database import get_engine

REPO = Path(__file__).resolve().parents[1]
A = REPO / "results" / "assistant"
BEFORE = A / "arms_v1_arm3_default_search_before.json"
ARCHIVE = A / "archive_arms_v1_arm3_code" / "procedures.py"
ARCHIVE_SHA = "ff77f90f51ffb5d64af8810eed0aff06af18ceb2eca95a1aa14e067c17d8861a"
FTS_QUERIES = ["secondary crash", "advance warning signs and taper", "incident clearance time"]
FIELDS = {"chunk_id", "doc_id", "section_path", "page_start", "page_end", "timeline_stage", "score", "rrf_score",
          "fts_rank", "vec_rank", "text"}


@pytest.fixture(scope="module", autouse=True)
def library_present():
    try:
        with get_engine().connect() as c:
            if not inspect(c).has_table("procedure_chunks"):
                pytest.skip("procedure_chunks missing")
    except OperationalError as e:
        pytest.skip(f"database not reachable: {e.orig}")


@pytest.fixture
def ro():
    """A connection in a READ ONLY transaction, rolled back at the end."""
    c = get_engine().connect()
    tx = c.begin()
    c.execute(text("SET TRANSACTION READ ONLY"))
    try:
        yield c
    finally:
        tx.rollback()
        c.close()


@pytest.fixture
def no_models(monkeypatch):
    """fts mode must not embed or rerank."""
    def boom(*a, **k):
        raise AssertionError("fts mode used a model")
    monkeypatch.setattr(P, "embed_query", boom)
    monkeypatch.setattr(P, "reranker", boom)


@pytest.fixture
def client(ro):
    s = Session(bind=ro, join_transaction_mode="create_savepoint")
    app.dependency_overrides[get_session] = lambda: s
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.pop(get_session, None)
        s.close()


def _fts_list(conn, q, n):
    """The full-text list of the hybrid search (the same SQL as in search_procedures), top n."""
    return conn.execute(text(
        "SELECT chunk_id FROM procedure_chunks, websearch_to_tsquery('english', :q) AS query "
        "WHERE tsv @@ query ORDER BY ts_rank_cd(tsv, query) DESC, chunk_id LIMIT :n"), {"q": q, "n": n}).scalars().all()


@pytest.mark.parametrize("q", FTS_QUERIES)
@pytest.mark.parametrize("k", [3, 5])
def test_fts_mode_is_the_top_k_of_the_full_text_list(ro, no_models, q, k):
    out = P.search_procedures(ro, q, k=k, mode="fts")
    assert out, q  # these queries match the corpus
    assert [o["chunk_id"] for o in out] == _fts_list(ro, q, P.FTS_K)[:k]
    assert all(set(o) == FIELDS for o in out)
    assert [o["fts_rank"] for o in out] == list(range(1, len(out) + 1))
    assert all(o["vec_rank"] is None and o["rrf_score"] == 0.0 for o in out)
    assert [o["score"] for o in out] == sorted((o["score"] for o in out), reverse=True)


def test_fts_mode_empty_and_no_match_and_bad_mode(ro, no_models):
    assert P.search_procedures(ro, "   ", mode="fts") == []
    assert P.search_procedures(ro, "zxqvplorbtestword", k=5, mode="fts") == []
    with pytest.raises(ValueError):
        P.search_procedures(ro, "x", mode="vector")


def test_api_mode_fts_same_shape_and_422_for_other_modes(client, no_models):
    r = client.get("/procedures/search", params={"q": "secondary crash", "k": 3, "mode": "fts"})
    assert r.status_code == 200
    j = r.json()
    assert set(j) == {"query", "k", "results"} and j["k"] == 3 and len(j["results"]) == 3
    assert all(set(x) == FIELDS for x in j["results"])
    for bad in ("vector", "hybrid_norerank", ""):
        assert client.get("/procedures/search", params={"q": "x", "k": 3, "mode": bad}).status_code == 422


def _archived_procedures():
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == ARCHIVE_SHA
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("procedures_arm3_archive", ARCHIVE)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.dont_write_bytecode = old


def test_default_search_returns_the_same_chunk_ids_and_order_as_before(ro, client):
    """Real models (local cache, offline): the default search, the explicit mode=hybrid and the archived module give
    exactly the chunk ids and order recorded from the API before the Arm 3 edit, on the 3 fixed queries."""
    P.offline_hf()
    ref = json.loads(BEFORE.read_text(encoding="utf-8"))
    old = _archived_procedures()
    old.embedder, old.reranker = P.embedder, P.reranker  # the same loaded models (the module code is the archive's)
    old.MODELS_CONFIG = P.MODELS_CONFIG  # the archive copy would look for configs/ next to results/
    assert len(ref["queries"]) == 3
    for r in ref["queries"]:
        want = r["chunk_ids"]
        assert [o["chunk_id"] for o in P.search_procedures(ro, r["query"], k=r["k"])] == want
        assert [o["chunk_id"] for o in P.search_procedures(ro, r["query"], k=r["k"], mode="hybrid")] == want
        assert [o["chunk_id"] for o in old.search_procedures(ro, r["query"], k=r["k"])] == want
        j = client.get("/procedures/search", params={"q": r["query"], "k": r["k"]}).json()
        assert [x["chunk_id"] for x in j["results"]] == want

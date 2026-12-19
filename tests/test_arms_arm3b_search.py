"""Arms v1b Arm 3b search tests (results/assistant/arms_rule_v1_arm3b.txt, run_log_rules_v1_12.txt J5):
search_procedures(mode="fts_or") and GET /procedures/search?mode=fts_or; the fts mode unchanged.

fts_or = keyword search in OR mode: the lexemes of plainto_tsquery('english', q) joined with | , ranked by ts_rank_cd
DESC, chunk_id, top k; the same fields as fts (score = ts_rank_cd, rrf_score = 0.0, vec_rank = None). No embedding model,
no reranker.

READ ONLY: every test runs on the loaded procedure library inside a transaction set READ ONLY that is rolled back.

Run: .venv-event-service\\Scripts\\python.exe -m pytest tests -q
"""
import hashlib
import importlib.util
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
ARCHIVE = REPO / "results" / "assistant" / "archive_v1_12_code" / "procedures.py"
ARCHIVE_SHA = "86e1ea2de242895c8aece26e9be6bef93ea8421476eff9a8cb8bba8bcfb63085"
FIELDS = {"chunk_id", "doc_id", "section_path", "page_start", "page_end", "timeline_stage", "score", "rrf_score",
          "fts_rank", "vec_rank", "text"}
SHORT = ["secondary crash", "advance warning signs and taper", "incident clearance time"]
LONG = ["What should the operator do first to protect the scene after a crash on the motorway?",
        "How should responders position their vehicles and warn approaching traffic at a rear-end collision?",
        "Which steps does the procedure give for clearing the lanes after a confirmed incident?"]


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
    """fts / fts_or must not embed or rerank."""
    def boom(*a, **k):
        raise AssertionError("keyword mode used a model")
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


def _or_list(conn, q, k):
    """J5 written out independently: the lexemes of plainto_tsquery joined with | in Python, the same ranking, top k
    (chunk_id, rank)."""
    lexemes = conn.execute(text("SELECT plainto_tsquery('english', :q)::text"), {"q": q}).scalar().split(" & ")
    orq = " | ".join(lexemes)
    return [tuple(r) for r in conn.execute(text(
        "SELECT chunk_id, ts_rank_cd(tsv, CAST(:t AS tsquery)) AS r FROM procedure_chunks "
        "WHERE tsv @@ CAST(:t AS tsquery) ORDER BY r DESC, chunk_id LIMIT :k"), {"t": orq, "k": k}).all()]


@pytest.mark.parametrize("q", SHORT + LONG)
@pytest.mark.parametrize("k", [3, 5])
def test_fts_or_is_the_or_query_ranked_by_ts_rank_cd(ro, no_models, q, k):
    out = P.search_procedures(ro, q, k=k, mode="fts_or")
    assert len(out) == k, q  # every query matches the corpus in OR mode
    assert [(o["chunk_id"], o["score"]) for o in out] == [(c, float(r)) for c, r in _or_list(ro, q, k)]
    assert all(set(o) == FIELDS for o in out)
    assert [o["fts_rank"] for o in out] == list(range(1, len(out) + 1))
    assert all(o["vec_rank"] is None and o["rrf_score"] == 0.0 for o in out)
    tsq = ro.execute(text("SELECT replace(plainto_tsquery('english', :q)::text, ' & ', ' | ')"), {"q": q}).scalar()
    assert "&" not in tsq and "|" in tsq  # the lexemes joined with OR only


@pytest.mark.parametrize("q", LONG)
def test_fts_or_finds_results_where_the_and_search_finds_none(ro, no_models, q):
    assert P.search_procedures(ro, q, k=5, mode="fts") == []  # Arm 3 (AND semantics): empty for these questions
    assert len(P.search_procedures(ro, q, k=5, mode="fts_or")) == 5


@pytest.mark.parametrize("q", SHORT)
def test_fts_or_contains_every_and_match_of_a_short_query_at_the_top(ro, no_models, q):
    """A chunk with all the words also has some of them, so the OR list is a superset of the AND list."""
    and_ids = {o["chunk_id"] for o in P.search_procedures(ro, q, k=200, mode="fts")}
    or_ids = {o["chunk_id"] for o in P.search_procedures(ro, q, k=2000, mode="fts_or")}
    assert and_ids and and_ids <= or_ids


def test_fts_or_empty_no_match_and_stop_words_only(ro, no_models):
    assert P.search_procedures(ro, "   ", mode="fts_or") == []
    assert P.search_procedures(ro, "zxqvplorbtestword", k=5, mode="fts_or") == []
    assert P.search_procedures(ro, "the and of", k=5, mode="fts_or") == []  # only stop words: an empty query


def test_api_mode_fts_or_same_shape_and_422_for_other_modes(client, no_models):
    r = client.get("/procedures/search", params={"q": LONG[0], "k": 3, "mode": "fts_or"})
    assert r.status_code == 200
    j = r.json()
    assert set(j) == {"query", "k", "results"} and j["k"] == 3 and len(j["results"]) == 3
    assert all(set(x) == FIELDS for x in j["results"])
    for bad in ("vector", "fts_and", "or", ""):
        assert client.get("/procedures/search", params={"q": "x", "k": 3, "mode": bad}).status_code == 422


def _archived_procedures():
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == ARCHIVE_SHA
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("procedures_v112_archive", ARCHIVE)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.dont_write_bytecode = old


@pytest.mark.parametrize("q", SHORT + LONG)
def test_fts_mode_is_unchanged_from_the_v112_archive(ro, no_models, q):
    old = _archived_procedures()
    assert old.SEARCH_MODES == ("hybrid", "fts") and P.SEARCH_MODES == ("hybrid", "fts", "fts_or")
    assert P.search_procedures(ro, q, k=5, mode="fts") == old.search_procedures(ro, q, k=5, mode="fts")

"""Procedure library (Week 12 P8/P9): the TIM procedure chunks in PostgreSQL and the hybrid search over them.

Table procedure_chunks (its OWN MetaData, so creating it never touches events / event_status_changes):
  chunk_id PK, doc_id, section_path, page_start, page_end, timeline_stage, n_tokens, text,
  tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED  (GIN index),
  embedding vector(384) (HNSW index, cosine), corpus_version, sha256
Search (search_procedures): full-text top 20 (ts_rank_cd with websearch_to_tsquery('english', q)) and vector top 20
(cosine distance to the bge-small query embedding) -> Reciprocal Rank Fusion (k = 60) -> the fused top 20 reranked
with BAAI/bge-reranker-base -> top k (default 5).
Models: BAAI/bge-small-en-v1.5 (MIT) for embeddings, BAAI/bge-reranker-base (MIT) for reranking; both on CPU, loaded
once (lazily) from the local Hugging Face cache at the pinned revisions in configs/procedure_models.json.
"""
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import Column, Computed, Index, Integer, MetaData, Table, Text, text
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.engine import Connection

REPO = Path(__file__).resolve().parents[2]
MODELS_CONFIG = REPO / "configs" / "procedure_models.json"
EMBED_DIM = 384
FTS_K, VEC_K, RRF_K, RERANK_K = 20, 20, 60, 20

procedures_metadata = MetaData()

procedure_chunks = Table(
    "procedure_chunks", procedures_metadata,
    Column("chunk_id", Text, primary_key=True),
    Column("doc_id", Text, nullable=False),
    Column("section_path", Text, nullable=True),
    Column("page_start", Integer, nullable=False),
    Column("page_end", Integer, nullable=False),
    Column("timeline_stage", Text, nullable=True),
    Column("n_tokens", Integer, nullable=False),
    Column("text", Text, nullable=False),
    Column("tsv", TSVECTOR, Computed("to_tsvector('english', text)", persisted=True)),
    Column("embedding", Vector(EMBED_DIM), nullable=False),
    Column("corpus_version", Text, nullable=False),
    Column("sha256", Text, nullable=False),
    Index("ix_procedure_chunks_tsv", "tsv", postgresql_using="gin"),
    Index("ix_procedure_chunks_embedding_hnsw", "embedding", postgresql_using="hnsw",
          postgresql_ops={"embedding": "vector_cosine_ops"}),
    Index("ix_procedure_chunks_doc_id", "doc_id"),
)


def model_config() -> dict:
    return json.loads(MODELS_CONFIG.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def embedder():
    from sentence_transformers import SentenceTransformer
    c = model_config()["embedding"]
    return SentenceTransformer(c["model_id"], revision=c["revision"], device="cpu")


@lru_cache(maxsize=1)
def reranker():
    from sentence_transformers import CrossEncoder
    c = model_config()["reranker"]
    return CrossEncoder(c["model_id"], revision=c["revision"], device="cpu")


def embed_passages(texts: list[str]):
    return embedder().encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)


def embed_query(q: str):
    prefix = model_config()["embedding"].get("query_instruction", "")
    return embedder().encode([prefix + q], normalize_embeddings=True, show_progress_bar=False)[0]


def search_procedures(conn: Connection, query: str, k: int = 5, rerank: bool = True) -> list[dict[str, Any]]:
    """Hybrid search (read-only). Returns up to k dicts: chunk_id, doc_id, section_path, page_start, page_end,
    timeline_stage, score (reranker score; the RRF score when rerank=False), rrf_score, fts_rank, vec_rank, text."""
    q = (query or "").strip()
    if not q:
        return []
    fts = conn.execute(text(
        "SELECT chunk_id FROM procedure_chunks, websearch_to_tsquery('english', :q) AS query "
        "WHERE tsv @@ query ORDER BY ts_rank_cd(tsv, query) DESC, chunk_id LIMIT :n"), {"q": q, "n": FTS_K}).scalars().all()
    qv = embed_query(q)
    vec = conn.execute(text(
        "SELECT chunk_id FROM procedure_chunks ORDER BY embedding <=> CAST(:v AS vector) LIMIT :n"),
        {"v": "[" + ",".join(f"{x:.7f}" for x in qv) + "]", "n": VEC_K}).scalars().all()
    fused: dict[str, float] = {}
    ranks: dict[str, dict] = {}
    for name, lst in (("fts_rank", fts), ("vec_rank", vec)):
        for r, cid in enumerate(lst, start=1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + r)
            ranks.setdefault(cid, {"fts_rank": None, "vec_rank": None})[name] = r
    top = sorted(fused, key=lambda c: (-fused[c], c))[:RERANK_K]
    if not top:
        return []
    rows = {r.chunk_id: r for r in conn.execute(text(
        "SELECT chunk_id, doc_id, section_path, page_start, page_end, timeline_stage, text FROM procedure_chunks "
        "WHERE chunk_id = ANY(:ids)"), {"ids": top}).all()}
    if rerank:
        scores = reranker().predict([(q, rows[c].text) for c in top], show_progress_bar=False)
        order = sorted(zip(top, (float(s) for s in scores)), key=lambda t: (-t[1], t[0]))
    else:
        order = [(c, fused[c]) for c in top]
    out = []
    for cid, sc in order[:k]:
        r = rows[cid]
        out.append({"chunk_id": cid, "doc_id": r.doc_id, "section_path": r.section_path, "page_start": r.page_start,
                    "page_end": r.page_end, "timeline_stage": r.timeline_stage, "score": sc,
                    "rrf_score": fused[cid], **ranks[cid], "text": r.text})
    return out


def chunk_ids_exist(conn: Connection, ids: list[str]) -> dict[str, bool]:
    if not ids:
        return {}
    found = set(conn.execute(text("SELECT chunk_id FROM procedure_chunks WHERE chunk_id = ANY(:ids)"),
                             {"ids": list(ids)}).scalars().all())
    return {i: i in found for i in ids}


def offline_hf() -> None:
    """After the models are cached, run without network access to the Hub."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

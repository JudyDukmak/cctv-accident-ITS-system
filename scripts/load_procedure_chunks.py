"""Week 12 / corpus v0.2: create procedure_chunks if missing and FULLY RELOAD it from corpus/chunks/library_v0.2.jsonl.

- The table is created from event_service.procedures.procedures_metadata (its own MetaData): create_all with
  checkfirst never drops or alters a table, and never touches events / event_status_changes.
- Full reload in ONE transaction: delete every row of procedure_chunks, insert every chunk of the library with
  corpus_version 'v0.2'. The events / event_status_changes counts are read inside the transaction before and after;
  any mismatch (or any error) rolls the whole transaction back. The table, its GIN (tsv) and HNSW (embedding) indexes
  are kept (DELETE, not DROP/TRUNCATE of the definition).
- Passages are embedded BEFORE the transaction with BAAI/bge-small-en-v1.5 on CPU (normalised, no instruction for
  passages, as the model card says) at the revision pinned in configs/procedure_models.json; the reranker is
  downloaded/cached too, so the API can run offline.
Output: results/corpus/v02/index_report_v02.txt (refuses to overwrite; --report to change).

  .venv-event-service\\Scripts\\python.exe scripts\\load_procedure_chunks.py
"""
import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import func, insert, inspect, select, text

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from create_event_tables import describe  # noqa: E402
from event_service.database import event_status_changes, events, get_engine  # noqa: E402
from event_service.procedures import (EMBED_DIM, embed_passages, model_config, procedure_chunks,  # noqa: E402
                                      procedures_metadata, reranker)

LIBRARY = REPO / "corpus" / "chunks" / "library_v0.2.jsonl"
CORPUS_VERSION = "v0.2"
REPORT = REPO / "results" / "corpus" / "v02" / "index_report_v02.txt"


def event_counts(conn):
    return (conn.execute(select(func.count()).select_from(events)).scalar_one(),
            conn.execute(select(func.count()).select_from(event_status_changes)).scalar_one(),
            conn.execute(select(func.count()).select_from(events).where(events.c.status == "unverified")).scalar_one())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=str(REPORT))
    report = Path(ap.parse_args().report).resolve()
    if report.exists():
        sys.exit(f"ERROR: {report} exists; refusing to overwrite")
    chunks = [json.loads(x) for x in LIBRARY.read_text(encoding="utf-8").splitlines() if x.strip()]
    lib_sha = hashlib.sha256(LIBRARY.read_bytes()).hexdigest()
    ids = [c["chunk_id"] for c in chunks]
    if len(set(ids)) != len(ids):
        sys.exit("ERROR: duplicate chunk_id in the library")
    eng = get_engine()
    with eng.begin() as conn:
        existed = inspect(conn).has_table("procedure_chunks")
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        procedures_metadata.create_all(conn, checkfirst=True)
    cfg = model_config()
    t0 = time.perf_counter()
    emb = embed_passages([c["text"] for c in chunks])
    t_embed = time.perf_counter() - t0
    assert emb.shape == (len(chunks), EMBED_DIM), emb.shape
    reranker()  # cache the reranker now (the API then needs no download)
    rows = [{k: c[k] for k in ("chunk_id", "doc_id", "section_path", "page_start", "page_end", "timeline_stage",
                               "n_tokens", "text", "sha256")} | {"embedding": emb[i].tolist(),
                                                                  "corpus_version": CORPUS_VERSION}
            for i, c in enumerate(chunks)]
    t0 = time.perf_counter()
    with eng.begin() as conn:  # ONE transaction: any exception below rolls everything back
        before = conn.execute(text("SELECT corpus_version, doc_id, count(*) FROM procedure_chunks "
                                   "GROUP BY 1, 2 ORDER BY 1, 2")).all()
        n0 = sum(r[2] for r in before)
        ev_before = event_counts(conn)
        n_deleted = conn.execute(procedure_chunks.delete()).rowcount
        conn.execute(insert(procedure_chunks), rows)
        n1 = conn.execute(select(func.count()).select_from(procedure_chunks)).scalar_one()
        ev_after = event_counts(conn)
        if ev_before != ev_after:
            raise SystemExit(f"ERROR: events tables changed {ev_before} -> {ev_after}; rolled back")
        if n_deleted != n0 or n1 != len(chunks):
            raise SystemExit(f"ERROR: deleted {n_deleted} (expected {n0}), now {n1} (expected {len(chunks)}); rolled back")
    t_load = time.perf_counter() - t0
    with eng.connect() as conn:
        per_doc = conn.execute(text("SELECT doc_id, count(*) FROM procedure_chunks GROUP BY doc_id ORDER BY doc_id")).all()
        versions = conn.execute(text("SELECT corpus_version, count(*) FROM procedure_chunks GROUP BY 1")).all()
        empty_tsv = conn.execute(text("SELECT count(*) FROM procedure_chunks WHERE tsv = ''::tsvector")).scalar_one()
        definition = describe(conn, "procedure_chunks")
    L = [f"PROCEDURE INDEX REPORT (corpus v0.2 full reload) - {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
         f"table procedure_chunks: {'already existed' if existed else 'created'}; one transaction ({t_load:.1f} s): "
         f"deleted {n_deleted} rows, inserted {n1}; corpus_version now {versions}",
         f"input {LIBRARY.relative_to(REPO)} sha256 {lib_sha} ({len(chunks)} chunks)",
         f"embedding {cfg['embedding']['model_id']} rev {cfg['embedding']['revision']} (CPU, normalised, passages "
         f"without instruction; query instruction {cfg['embedding']['query_instruction']!r}); {t_embed:.1f} s",
         f"reranker {cfg['reranker']['model_id']} rev {cfg['reranker']['revision']} (cached)",
         f"chunks with an empty tsvector: {empty_tsv}",
         f"events tables before/after (events, status changes, unverified): {ev_before} / {ev_after} (unchanged)",
         "", "rows before the reload (corpus_version, doc_id, n):"] + [f"  {v} {d:<18} {n}" for v, d, n in before] + \
        ["", "rows per document after:"] + [f"  {d:<18} {n}" for d, n in per_doc] + [""] + definition
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()

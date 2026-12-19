"""Arms v1 Arm 3, Phase 2: retrieval check WITHOUT the model (results/assistant/arms_rule_v1_arm3.txt).

Four search modes on the loaded procedure library (in process, one READ ONLY transaction that is rolled back):
  hybrid           event_service.procedures.search_procedures(q, k)            (the default; the API default)
  fts              search_procedures(q, k, mode="fts")                          (Arm 3: the full-text search alone)
  vector           bge-small query embedding, top k by cosine distance          (THIS SCRIPT ONLY: the same SQL as the
                                                                                 vector list of the hybrid search)
  hybrid_norerank  search_procedures(q, k, rerank=False): FTS top 20 + vector top 20 -> RRF k=60 -> top k, no reranker
                                                                                (an existing option; THIS SCRIPT ONLY)
vector and hybrid_norerank are not API modes and not runner entries.

Query sets (k = 5; hit@1 / hit@3 / hit@5 use the top 1 / 3 / 5 of the same k=5 list; hit@3 = what the model sees with
k = 3, the minimum search k):
  dev      results/assistant/dev_retrieval_queries.json (8 queries; sha256 checked against
           dev_retrieval_queries_sha256.txt); hit = the file's hit_rule (doc_id in relevant_doc_ids AND text matches
           must_match).
  arms     the arms questions (arms_questions_v1.json) whose question has a non-empty expected_doc_ids (h8, d1, d2, d3,
           d4, d6); query = the question text; hit = a chunk whose doc_id is in expected_doc_ids.
first_hit_rank = the rank (1..5) of the first hit, None if no hit. Latency: each query x mode is timed REPEATS times
after one warm-up call per mode (models loaded); the mean of all timed calls is reported; the result lists of the
repeats must be identical.

Output results/assistant/arms_retrieval_check_v1.json and .md (refuses to overwrite).

  .venv-event-service\\Scripts\\python.exe scripts\\run_arms_retrieval_check_v1.py
"""
import hashlib
import json
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from sqlalchemy import text  # noqa: E402

import event_service.procedures as P  # noqa: E402
from event_service.database import get_engine  # noqa: E402

A = REPO / "results" / "assistant"
OUT_JSON, OUT_MD = A / "arms_retrieval_check_v1.json", A / "arms_retrieval_check_v1.md"
MODES = ["hybrid", "fts", "vector", "hybrid_norerank"]
K, REPEATS = 5, 3
ARMS_EXPECTED = ["h8", "d1", "d2", "d3", "d4", "d6"]
SOURCES = {"dev": "dev_questions_assistant_v2.json", "scenario_v2": "scenario_questions_w13_v2.json"}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def vector_search(conn, q: str, k: int):
    """THIS SCRIPT ONLY: the vector list of the hybrid search (same SQL), top k."""
    qv = P.embed_query(q)
    rows = conn.execute(text(
        "SELECT chunk_id, doc_id, text, embedding <=> CAST(:v AS vector) AS dist FROM procedure_chunks "
        "ORDER BY embedding <=> CAST(:v AS vector) LIMIT :n"),
        {"v": "[" + ",".join(f"{x:.7f}" for x in qv) + "]", "n": k}).all()
    return [{"chunk_id": r.chunk_id, "doc_id": r.doc_id, "text": r.text, "score": 1.0 - float(r.dist)} for r in rows]


def search(conn, mode: str, q: str, k: int):
    if mode == "hybrid":
        return P.search_procedures(conn, q, k=k)
    if mode == "fts":
        return P.search_procedures(conn, q, k=k, mode="fts")
    if mode == "vector":
        return vector_search(conn, q, k)
    if mode == "hybrid_norerank":
        return P.search_procedures(conn, q, k=k, rerank=False)
    raise ValueError(mode)


def queries():
    qf, hf = A / "dev_retrieval_queries.json", A / "dev_retrieval_queries_sha256.txt"
    frozen = hf.read_text(encoding="utf-8-sig").split()[1]
    if sha(qf) != frozen:
        sys.exit(f"ERROR: dev_retrieval_queries.json changed: {sha(qf)} != {frozen}")
    out = []
    for q in json.loads(qf.read_text(encoding="utf-8"))["queries"]:
        pat = re.compile(q["must_match"], re.I)
        out.append({"set": "dev", "id": q["id"], "query": q["query"], "relevant_doc_ids": q["relevant_doc_ids"],
                    "must_match": q["must_match"],
                    "is_hit": (lambda r, docs=set(q["relevant_doc_ids"]), pat=pat:
                               r["doc_id"] in docs and bool(pat.search(r["text"])))})
    arms_file = A / "arms_questions_v1.json"
    arms = json.loads(arms_file.read_text(encoding="utf-8"))
    for f, h in arms["sources"].items():
        if sha(A / f) != h:
            sys.exit(f"ERROR: {f} differs from the sha256 in arms_questions_v1.json")
    full = {s: {q["id"]: q for q in json.loads((A / f).read_text(encoding="utf-8"))["questions"]}
            for s, f in SOURCES.items()}
    sel = []
    for a in arms["questions"]:
        q = full[a["set"]][a["id"]]
        if q.get("expected_doc_ids"):
            sel.append(q)
    if [q["id"] for q in sel] != ARMS_EXPECTED:
        sys.exit(f"ERROR: arms questions with expected_doc_ids are {[q['id'] for q in sel]}, not {ARMS_EXPECTED}")
    for q in sel:
        out.append({"set": "arms", "id": q["id"], "query": q["question"], "relevant_doc_ids": q["expected_doc_ids"],
                    "is_hit": (lambda r, docs=set(q["expected_doc_ids"]): r["doc_id"] in docs)})
    return out, {"dev_retrieval_queries.json": sha(qf), "arms_questions_v1.json": sha(arms_file),
                 **{f: sha(A / f) for f in SOURCES.values()}}


def summary(rows, mode, qset):
    rs = [r for r in rows if r["mode"] == mode and (qset == "all" or r["set"] == qset)]
    ranks = [r["first_hit_rank"] for r in rs if r["first_hit_rank"] is not None]
    lat = [x for r in rs for x in r["latencies_s"]]
    return {"n": len(rs), "hit@1": sum(r["first_hit_rank"] == 1 for r in rs),
            "hit@3": sum(r["first_hit_rank"] is not None and r["first_hit_rank"] <= 3 for r in rs),
            "hit@5": sum(r["first_hit_rank"] is not None for r in rs),
            "mean_first_hit_rank_of_hits": statistics.mean(ranks) if ranks else None,
            "queries_with_fewer_than_5_results": sum(len(r["top5"]) < K for r in rs),
            "queries_with_no_result": sum(len(r["top5"]) == 0 for r in rs),
            "mean_latency_s": statistics.mean(lat), "max_latency_s": max(lat)}


def main():
    for p in (OUT_JSON, OUT_MD):
        if p.exists():
            sys.exit(f"ERROR: {p} exists; refusing to overwrite")
    P.offline_hf()
    qs, inputs = queries()
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    conn = get_engine().connect()
    tx = conn.begin()
    try:
        conn.execute(text("SET TRANSACTION READ ONLY"))
        n_chunks = conn.execute(text("SELECT count(*) FROM procedure_chunks")).scalar_one()
        for m in MODES:  # warm-up: loads the models (unscored, untimed)
            search(conn, m, "warm-up", 1)
        rows = []
        for q in qs:
            for m in MODES:
                lat, lists = [], []
                for _ in range(REPEATS):
                    t0 = time.perf_counter()
                    res = search(conn, m, q["query"], K)
                    lat.append(time.perf_counter() - t0)
                    lists.append([r["chunk_id"] for r in res])
                if any(x != lists[0] for x in lists):
                    sys.exit(f"ERROR: {q['id']} {m}: the repeats returned different lists: {lists}")
                marks = [q["is_hit"](r) for r in res]
                first = next((i + 1 for i, h in enumerate(marks) if h), None)
                rows.append({"set": q["set"], "id": q["id"], "mode": m, "query": q["query"],
                             "top5": [{"rank": i + 1, "chunk_id": r["chunk_id"], "doc_id": r["doc_id"],
                                       "score": r["score"], "hit": h} for i, (r, h) in enumerate(zip(res, marks))],
                             "hit_at_5": first is not None, "first_hit_rank": first, "latencies_s": lat})
                print(f"{q['set']:4} {q['id']:3} {m:15} hit@5 {str(first is not None):5} first {first} "
                      f"n {len(res)} {statistics.mean(lat):.3f} s", flush=True)
        read_only = conn.execute(text("SHOW transaction_read_only")).scalar_one()
    finally:
        tx.rollback()
        conn.close()
    summ = {qset: {m: summary(rows, m, qset) for m in MODES} for qset in ("dev", "arms", "all")}
    doc = {"purpose": "arms v1 Arm 3 Phase 2: retrieval check without the model (arms_rule_v1_arm3.txt)",
           "started": started, "ended": datetime.now().astimezone().isoformat(timespec="seconds"),
           "k": K, "repeats": REPEATS, "modes": MODES, "procedure_chunks_rows": n_chunks,
           "transaction_read_only": read_only, "inputs_sha256": inputs,
           "code_sha256": {"scripts/run_arms_retrieval_check_v1.py": sha(Path(__file__)),
                           "src/event_service/procedures.py": sha(REPO / "src/event_service/procedures.py"),
                           "configs/procedure_models.json": sha(P.MODELS_CONFIG)},
           "models": P.model_config(), "summary": summ,
           "queries": [{k: v for k, v in q.items() if k != "is_hit"} for q in qs], "results": rows}
    OUT_JSON.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    OUT_MD.write_text(markdown(doc), encoding="utf-8")
    print(f"wrote {OUT_JSON.name} and {OUT_MD.name}")


def fmt(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def markdown(d):
    L = ["# Arms v1 Arm 3: retrieval check without the model", "",
         f"Run {d['started']} to {d['ended']}; script `scripts/run_arms_retrieval_check_v1.py`; "
         f"{d['procedure_chunks_rows']} procedure chunks; one READ ONLY transaction (rolled back); k = {d['k']}; "
         f"each query x mode timed {d['repeats']} times after a warm-up (identical lists in every repeat).", "",
         "Modes: **hybrid** = FTS top 20 + vector top 20 -> RRF k=60 -> bge-reranker-base -> top k (the default); "
         "**fts** = full-text search alone (Arm 3); **vector** = bge-small cosine top k (this script only); "
         "**hybrid_norerank** = FTS + vector + RRF k=60, no reranker (this script only).", "",
         "Hit rules: dev = doc_id in relevant_doc_ids AND text matches must_match (the file's hit_rule); arms = doc_id "
         "in the question's expected_doc_ids, with the question text as the query. hit@3 is what the model sees with "
         "k = 3. first-hit rank = rank of the first relevant chunk in the top 5.", ""]
    for qset, title in (("dev", "dev_retrieval_queries.json (8 queries)"),
                        ("arms", "arms questions with expected_doc_ids (h8, d1, d2, d3, d4, d6)"),
                        ("all", "both sets (14 queries)")):
        L += [f"## Summary: {title}", "",
              "| mode | hit@1 | hit@3 | hit@5 | mean first-hit rank (hits) | < 5 results | no result | mean latency s | max latency s |",
              "|---|---|---|---|---|---|---|---|---|"]
        for m in d["modes"]:
            s = d["summary"][qset][m]
            L.append(f"| {m} | {s['hit@1']}/{s['n']} | {s['hit@3']}/{s['n']} | {s['hit@5']}/{s['n']} | "
                     f"{fmt(s['mean_first_hit_rank_of_hits'])} | {s['queries_with_fewer_than_5_results']} | "
                     f"{s['queries_with_no_result']} | {fmt(s['mean_latency_s'], 3)} | {fmt(s['max_latency_s'], 3)} |")
        L.append("")
    L += ["## First-hit rank per query (- = no hit in the top 5; n = results returned)", "",
          "| set | id | " + " | ".join(d["modes"]) + " | query |", "|---|---|" + "---|" * len(d["modes"]) + "---|"]
    by = {(r["id"], r["mode"]): r for r in d["results"]}
    for q in d["queries"]:
        cells = [f"{fmt(by[(q['id'], m)]['first_hit_rank'])} (n {len(by[(q['id'], m)]['top5'])})" for m in d["modes"]]
        L.append(f"| {q['set']} | {q['id']} | " + " | ".join(cells) + f" | {q['query']} |")
    L += ["", "## Top 5 per query and mode (chunk_id, * = hit)", ""]
    for q in d["queries"]:
        L += [f"### {q['set']} {q['id']}: {q['query']}", "",
              f"Relevant documents: {', '.join(q['relevant_doc_ids'])}" +
              (f"; must_match `{q['must_match']}`" if q.get("must_match") else ""), ""]
        for m in d["modes"]:
            r = by[(q["id"], m)]
            items = ", ".join(f"{t['chunk_id']}{'*' if t['hit'] else ''}" for t in r["top5"]) or "(no result)"
            L.append(f"- **{m}** (first hit {fmt(r['first_hit_rank'])}, {statistics.mean(r['latencies_s']):.3f} s): "
                     f"{items}")
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()

"""Arms v1b Arm 3b, Phase 4: retrieval check of mode fts_or WITHOUT the model (results/assistant/arms_rule_v1_arm3b.txt:
"Also add mode fts_or to the retrieval check (same 14 queries as arms_retrieval_check_v1)").

fts_or = search_procedures(q, k, mode="fts_or"): the lexemes of plainto_tsquery('english', q) joined with | (OR),
ranked by ts_rank_cd, top k (run_log_rules_v1_12.txt J5). It is run here on the loaded procedure library (in process,
one READ ONLY transaction that is rolled back; no embedding model, no reranker). The four earlier modes (hybrid, fts,
vector, hybrid_norerank) are NOT rerun: their results are copied from results/assistant/arms_retrieval_check_v1.json
(sha256 checked) and shown next to fts_or.

The queries, hit rules, k = 5, the 3 timed repeats after one warm-up call and the summary are those of
scripts/run_arms_retrieval_check_v1.py (imported: queries(), summary(); its sha256 must equal the one recorded in
arms_retrieval_check_v1.json), and the query list must equal the one stored there.

Output results/assistant/arms_retrieval_check_v1b.json and .md (refuses to overwrite).

  .venv-event-service\\Scripts\\python.exe scripts\\run_arms_retrieval_check_v1b.py
"""
import hashlib
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from sqlalchemy import text  # noqa: E402

import event_service.procedures as P  # noqa: E402
import run_arms_retrieval_check_v1 as R1  # noqa: E402
from event_service.database import get_engine  # noqa: E402

A = REPO / "results" / "assistant"
V1_JSON = A / "arms_retrieval_check_v1.json"
V1_SHA = "1d70d6301a255d3f2273e76d2ad925ba0d91ca698e0f000ae51dcf5d2c96b82d"
OUT_JSON, OUT_MD = A / "arms_retrieval_check_v1b.json", A / "arms_retrieval_check_v1b.md"
NEW = "fts_or"
K, REPEATS = R1.K, R1.REPEATS


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    for p in (OUT_JSON, OUT_MD):
        if p.exists():
            sys.exit(f"ERROR: {p} exists; refusing to overwrite")
    if sha(V1_JSON) != V1_SHA:
        sys.exit(f"ERROR: {V1_JSON.name} changed")
    v1 = json.loads(V1_JSON.read_text(encoding="utf-8"))
    r1_file = REPO / "scripts" / "run_arms_retrieval_check_v1.py"
    if sha(r1_file) != v1["code_sha256"]["scripts/run_arms_retrieval_check_v1.py"]:
        sys.exit("ERROR: run_arms_retrieval_check_v1.py differs from the version that wrote arms_retrieval_check_v1.json")
    qs, inputs = R1.queries()
    if [{k: v for k, v in q.items() if k != "is_hit"} for q in qs] != v1["queries"]:
        sys.exit("ERROR: the queries differ from arms_retrieval_check_v1.json")
    if inputs != v1["inputs_sha256"]:
        sys.exit("ERROR: the query inputs differ from arms_retrieval_check_v1.json")
    started = datetime.now().astimezone().isoformat(timespec="seconds")

    def no_model(*a, **k):
        raise AssertionError("fts_or used a model")
    P.embed_query, P.reranker = no_model, no_model  # fts_or must not embed or rerank (this process only)
    conn = get_engine().connect()
    tx = conn.begin()
    try:
        conn.execute(text("SET TRANSACTION READ ONLY"))
        n_chunks = conn.execute(text("SELECT count(*) FROM procedure_chunks")).scalar_one()
        if n_chunks != v1["procedure_chunks_rows"]:
            sys.exit(f"ERROR: {n_chunks} procedure chunks, v1 had {v1['procedure_chunks_rows']}")
        P.search_procedures(conn, "warm-up", k=1, mode=NEW)  # warm-up (unscored, untimed)
        rows = []
        for q in qs:
            lat, lists = [], []
            for _ in range(REPEATS):
                t0 = time.perf_counter()
                res = P.search_procedures(conn, q["query"], k=K, mode=NEW)
                lat.append(time.perf_counter() - t0)
                lists.append([r["chunk_id"] for r in res])
            if any(x != lists[0] for x in lists):
                sys.exit(f"ERROR: {q['id']} {NEW}: the repeats returned different lists: {lists}")
            marks = [q["is_hit"](r) for r in res]
            first = next((i + 1 for i, h in enumerate(marks) if h), None)
            tsq = conn.execute(text("SELECT replace(plainto_tsquery('english', :q)::text, ' & ', ' | ')"),
                               {"q": q["query"]}).scalar_one()
            rows.append({"set": q["set"], "id": q["id"], "mode": NEW, "query": q["query"], "tsquery": tsq,
                         "top5": [{"rank": i + 1, "chunk_id": r["chunk_id"], "doc_id": r["doc_id"],
                                   "score": r["score"], "hit": h} for i, (r, h) in enumerate(zip(res, marks))],
                         "hit_at_5": first is not None, "first_hit_rank": first, "latencies_s": lat})
            print(f"{q['set']:4} {q['id']:3} {NEW:7} hit@5 {str(first is not None):5} first {first} n {len(res)} "
                  f"{statistics.mean(lat):.4f} s", flush=True)
        read_only = conn.execute(text("SHOW transaction_read_only")).scalar_one()
    finally:
        tx.rollback()
        conn.close()
    modes = v1["modes"] + [NEW]
    all_rows = v1["results"] + rows
    summ = {qset: {**v1["summary"][qset], NEW: R1.summary(rows, NEW, qset)} for qset in ("dev", "arms", "all")}
    doc = {"purpose": "arms v1b Arm 3b Phase 4: retrieval check of fts_or without the model (arms_rule_v1_arm3b.txt); "
                      "the other four modes copied from arms_retrieval_check_v1.json",
           "started": started, "ended": datetime.now().astimezone().isoformat(timespec="seconds"),
           "k": K, "repeats": REPEATS, "modes": modes, "new_mode": NEW,
           "copied_modes": {"from": V1_JSON.name, "sha256": V1_SHA, "modes": v1["modes"], "run": [v1["started"], v1["ended"]]},
           "procedure_chunks_rows": n_chunks, "transaction_read_only": read_only, "inputs_sha256": inputs,
           "code_sha256": {"scripts/run_arms_retrieval_check_v1b.py": sha(Path(__file__)),
                           "scripts/run_arms_retrieval_check_v1.py": sha(r1_file),
                           "src/event_service/procedures.py": sha(REPO / "src/event_service/procedures.py")},
           "summary": summ, "queries": v1["queries"], "results": all_rows}
    OUT_JSON.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    OUT_MD.write_text(markdown(doc), encoding="utf-8")
    print(f"wrote {OUT_JSON.name} and {OUT_MD.name}")


def markdown(d):
    fmt = R1.fmt
    L = ["# Arms v1b Arm 3b: retrieval check with fts_or (without the model)", "",
         f"fts_or run {d['started']} to {d['ended']}; script `scripts/run_arms_retrieval_check_v1b.py`; "
         f"{d['procedure_chunks_rows']} procedure chunks; one READ ONLY transaction (rolled back); k = {d['k']}; "
         f"each query timed {d['repeats']} times after a warm-up (identical lists in every repeat). The modes "
         f"{', '.join(d['copied_modes']['modes'])} are copied from `{d['copied_modes']['from']}` (sha256 "
         f"{d['copied_modes']['sha256'][:12]}..., run {d['copied_modes']['run'][0]} to {d['copied_modes']['run'][1]}), "
         "not rerun; same 14 queries, same hit rules.", "",
         "Modes: **hybrid** = FTS top 20 + vector top 20 -> RRF k=60 -> bge-reranker-base -> top k (the default); "
         "**fts** = full-text search alone, websearch_to_tsquery (AND) (Arm 3); **vector** = bge-small cosine top k "
         "(v1 script only); **hybrid_norerank** = FTS + vector + RRF k=60, no reranker (v1 script only); **fts_or** = "
         "the lexemes of plainto_tsquery('english', q) joined with | (OR), ranked by ts_rank_cd, top k (Arm 3b).", "",
         "Hit rules: dev = doc_id in relevant_doc_ids AND text matches must_match (the file's hit_rule); arms = doc_id "
         "in the question's expected_doc_ids, with the question text as the query. hit@3 is what the model sees with "
         "k = 3. first-hit rank = rank of the first relevant chunk in the top 5. Latencies of the copied modes are "
         "from the v1 run (hybrid includes the models in process); fts_or latency is from this run.", ""]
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
                     f"{s['queries_with_no_result']} | {fmt(s['mean_latency_s'], 4)} | {fmt(s['max_latency_s'], 4)} |")
        L.append("")
    L += ["## First-hit rank per query (- = no hit in the top 5; n = results returned)", "",
          "| set | id | " + " | ".join(d["modes"]) + " | query |", "|---|---|" + "---|" * len(d["modes"]) + "---|"]
    by = {(r["id"], r["mode"]): r for r in d["results"]}
    for q in d["queries"]:
        cells = [f"{fmt(by[(q['id'], m)]['first_hit_rank'])} (n {len(by[(q['id'], m)]['top5'])})" for m in d["modes"]]
        L.append(f"| {q['set']} | {q['id']} | " + " | ".join(cells) + f" | {q['query']} |")
    L += ["", "## fts_or: OR query and top 5 per query (chunk_id, * = hit)", ""]
    for q in d["queries"]:
        r = by[(q["id"], d["new_mode"])]
        items = ", ".join(f"{t['chunk_id']}{'*' if t['hit'] else ''}" for t in r["top5"]) or "(no result)"
        L += [f"### {q['set']} {q['id']}: {q['query']}", "",
              f"Relevant documents: {', '.join(q['relevant_doc_ids'])}"
              + (f"; must_match `{q['must_match']}`" if q.get("must_match") else ""), "",
              f"- tsquery: `{r['tsquery']}`",
              f"- **fts_or** (first hit {fmt(r['first_hit_rank'])}, {statistics.mean(r['latencies_s']):.4f} s): {items}",
              ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()

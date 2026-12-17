"""Week 12 P9: development retrieval check (hit@5) of GET /procedures/search on the 8 frozen development queries.

Input  results/assistant/dev_retrieval_queries.json (written and hashed before any search; the hash is checked
       against dev_retrieval_queries_sha256.txt). The live API must be running on :8000 with the procedure library.
Score  hit@5 per the file's hit_rule; no tuning.
Output results/assistant/retrieval_dev_report.txt and retrieval_dev_results.json (refuses to overwrite; --report /
       --results to write elsewhere, e.g. for a corpus re-run).

  .venv-event-service\\Scripts\\python.exe scripts\\run_retrieval_dev.py
"""
import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[1]
A = REPO / "results" / "assistant"
QUERIES, QHASH = A / "dev_retrieval_queries.json", A / "dev_retrieval_queries_sha256.txt"
REPORT, RESULTS = A / "retrieval_dev_report.txt", A / "retrieval_dev_results.json"
API = "http://localhost:8000"


def main():
    global REPORT, RESULTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=str(REPORT))
    ap.add_argument("--results", default=str(RESULTS))
    a = ap.parse_args()
    REPORT, RESULTS = Path(a.report).resolve(), Path(a.results).resolve()
    for p in (REPORT, RESULTS):
        if p.exists():
            sys.exit(f"ERROR: {p} exists; refusing to overwrite")
    sha = hashlib.sha256(QUERIES.read_bytes()).hexdigest()
    frozen = QHASH.read_text(encoding="utf-8-sig").split()[1]
    if sha != frozen:
        sys.exit(f"ERROR: dev_retrieval_queries.json changed: {sha} != {frozen}")
    spec = json.loads(QUERIES.read_text(encoding="utf-8"))
    c = httpx.Client(timeout=300)
    c.get(f"{API}/procedures/search", params={"q": "warm-up", "k": 1}).raise_for_status()  # loads the models
    out, L = [], []
    for q in spec["queries"]:
        t0 = time.perf_counter()
        r = c.get(f"{API}/procedures/search", params={"q": q["query"], "k": 5})
        dt = time.perf_counter() - t0
        r.raise_for_status()
        res = r.json()["results"]
        pat = re.compile(q["must_match"], re.I)
        marks = [(x["doc_id"] in q["relevant_doc_ids"], bool(pat.search(x["text"]))) for x in res]
        hit = any(a and b for a, b in marks)
        first = next((i + 1 for i, (a, b) in enumerate(marks) if a and b), None)
        out.append({"id": q["id"], "query": q["query"], "hit_at_5": hit, "first_hit_rank": first, "latency_s": dt,
                    "results": [{**{k: x[k] for k in ("chunk_id", "doc_id", "section_path", "page_start", "page_end",
                                                      "score", "rrf_score", "fts_rank", "vec_rank")},
                                 "relevant_doc": a, "matches": b, "text_start": x["text"][:200]}
                                for x, (a, b) in zip(res, marks)]})
    n_hit = sum(o["hit_at_5"] for o in out)
    RESULTS.write_text(json.dumps({"queries_sha256": sha, "api": API, "results": out}, indent=1, ensure_ascii=False)
                       + "\n", encoding="utf-8")
    L += [f"RETRIEVAL DEVELOPMENT CHECK (Week 12 P9) - {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
          f"queries results/assistant/dev_retrieval_queries.json sha256 {sha} (matches the hash written before any search)",
          "search: FTS top 20 (ts_rank_cd, websearch_to_tsquery english) + vector top 20 (bge-small-en-v1.5, cosine) -> "
          "RRF k=60 -> bge-reranker-base on the fused top 20 -> top 5",
          f"hit@5 = {n_hit}/{len(out)}  (hit = a top-5 chunk from a relevant document whose text matches must_match)",
          f"latency per query (warm): mean {sum(o['latency_s'] for o in out) / len(out):.2f} s, max "
          f"{max(o['latency_s'] for o in out):.2f} s", ""]
    for o in out:
        L.append(f"{o['id']} {'HIT ' if o['hit_at_5'] else 'MISS'} (first hit rank {o['first_hit_rank']}) "
                 f"{o['latency_s']:.2f} s | {o['query']}")
        for i, x in enumerate(o["results"], 1):
            L.append(f"   {i}. {x['chunk_id']:<28} score {x['score']:+.3f} fts {x['fts_rank']} vec {x['vec_rank']} "
                     f"relevant_doc {x['relevant_doc']} match {x['matches']} | {x['section_path'] or ''}"[:220])
        L.append("")
    L.append("Development only: 8 queries written by the builder; no tuning was done on them.")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()

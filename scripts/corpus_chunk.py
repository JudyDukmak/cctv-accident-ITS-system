"""Week 12 P7: structure-aware chunking of the extracted corpus text (corpus v0.2).

Input  corpus/text/v0.2/<doc_id>.jsonl for every include row of corpus/corpus_manifest_v0.2.csv (tier, year,
       timeline_stages).
Tokenizer  the Qwen/Qwen3-4B tokenizer only (tokenizer.json downloaded with huggingface_hub at a recorded revision; no
       model weights); counts are without special tokens.
Units  every page's lines are grouped into units (a unit may continue on the next page):
         heading     a markdown heading from HTML ("# ..."), or a PDF line that looks like a section heading
                     (numbered "3.2 Title" of <= 60 characters / "Section 6O.01 ..." / "CHAPTER 6O ..." / a short
                     ALL-CAPS line); a longer numbered line is a numbered paragraph
         step        a numbered step or bullet ("1. ", "2) ", "a. ", "- ", "• ") plus its continuation lines
         table row   a line with " | " (HTML data tables) - one row, one unit
         paragraph   other lines joined until the next unit starts
       Steps and table rows are never split - unless one is longer than MAX_TOK: such a unit is not a real step (a
       bullet that swallowed the text after it in a PDF, or a layout row) and is split like a paragraph (FIX-8b).
       Paragraphs longer than MAX_TOK are split at sentence ends; a sentence run still over MAX_TOK is split at line
       breaks, then words.
Chunks 300-500 tokens (MIN_TOK, MAX_TOK): units are added in order while the chunk stays <= MAX_TOK; a heading closes
       the chunk when it already has >= MIN_TOK tokens; chunks never cross documents. A chunk below MIN_TOK is merged
       into the next chunk (else the previous one) of the same document when the result stays <= MAX_TOK (FIX-8d).
       Overlap 0.
       section_path = the headings in force at the chunk start (" > "), timeline_stage = the document's
       timeline_stages from the manifest (document level, not per chunk).
       chunk_id = <doc_id>#p<3-digit page_start>#c<2-digit index of the chunk among chunks starting on that page>.
Dedup  exact: same sha256 of the text -> keep one. Near: 5-word shingle Jaccard >= 0.9 -> keep one. The kept chunk is
       the one from the higher tier (A > B > C), then the newer document (year), then the first chunk_id. Every
       removal is written to results/corpus/v02/dedup_log_v02.csv.
Output corpus/chunks/library_v0.2.jsonl (chunk_id, doc_id, section_path, page_start, page_end, timeline_stage,
       n_tokens, text, sha256), results/corpus/v02/chunking_report_v02.txt (no output is overwritten).

  .venv-event-service\\Scripts\\python.exe scripts\\corpus_chunk.py
"""
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "corpus" / "corpus_manifest_v0.2.csv"
TEXT = REPO / "corpus" / "text" / "v0.2"
OUT = REPO / "corpus" / "chunks" / "library_v0.2.jsonl"
DEDUP_LOG = REPO / "results" / "corpus" / "v02" / "dedup_log_v02.csv"
DEDUP_LIST = REPO / "results" / "corpus" / "v02" / "dedup_removed_v02.txt"
REPORT = REPO / "results" / "corpus" / "v02" / "chunking_report_v02.txt"
TOKENIZER_REPO = "Qwen/Qwen3-4B"
MIN_TOK, MAX_TOK, OVERLAP, SHINGLE, NEAR_J = 300, 500, 0, 5, 0.9
TIER_RANK = {"A": 0, "B": 1, "C": 2}

LABEL_RE = re.compile(r"^(Standard|Guidance|Option|Support):\s*$")
STEP_RE = re.compile(r"^\s*(\(?\d{1,2}[.)]|\(?[a-z][.)]|[-•▪◦*]|Step\s+\d+[:.])\s+\S")
HEAD_NUM_RE = re.compile(r"^\s*((CHAPTER|Section|SECTION|Part|PART|Annex|ANNEX|Appendix|APPENDIX)\s+[\w.]+|"
                         r"\d{1,2}(\.\d{1,2}){0,3}\s+[A-Z][^.]{2,80}$|[0-9]{1,2}[A-Z]\.\d{2}\s+\S)")


def load_tokenizer():
    """tokenizer.json only, at the revision pinned in configs/procedure_models.json (tokenizer_for_chunking)."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    cfg = json.loads((REPO / "configs" / "procedure_models.json").read_text(encoding="utf-8"))["tokenizer_for_chunking"]
    assert cfg["model_id"] == TOKENIZER_REPO
    rev = cfg["revision"]
    path = hf_hub_download(TOKENIZER_REPO, "tokenizer.json", revision=rev)
    return Tokenizer.from_file(path), rev


def is_heading(line):
    s = line.strip()
    if s.startswith("#"):
        return True
    if len(s) > 100 or s.endswith((".", ",", ";", ":")) and not HEAD_NUM_RE.match(s):
        return False
    if HEAD_NUM_RE.match(s):
        # FIX-8c: a long numbered line ("22.6 The UK Department of Transport ... based on") is a numbered paragraph
        return len(s) <= 60
    letters = [c for c in s if c.isalpha()]
    # a short ALL-CAPS line is a heading only if it has a word of 2+ letters (a row of table marks "X X X X X" is not)
    return (4 <= len(s) <= 80 and len(letters) >= 4 and all(c.isupper() for c in letters)
            and re.search(r"[^\W\d_]{2,}", s) is not None)


def units_of(pages):
    """[(kind, text, page_start, page_end)] in document order. A unit may continue on the next page."""
    out, cur = [], None

    def flush():
        nonlocal cur
        if cur:
            out.append(tuple(cur))
        cur = None

    for p in pages:
        for line in p["text"].splitlines():
            s = line.strip()
            if not s:
                continue
            pg = p["page"]
            if is_heading(s):
                flush()
                out.append(("heading", s.lstrip("#").strip(), pg, pg))
            elif LABEL_RE.match(s):  # v0.2: MUTCD labels always start a new paragraph (never appended)
                flush()
                cur = ["paragraph", s, pg, pg]
            elif " | " in s:
                flush()
                out.append(("table_row", s, pg, pg))
            elif STEP_RE.match(s):
                flush()
                cur = ["step", s, pg, pg]
            elif cur is None:
                cur = ["paragraph", s, pg, pg]
            else:
                cur[1] += "\n" + s
                cur[3] = pg
    flush()
    return out


def hard_split(text, tok, limit):
    """Last resort for a piece with no sentence end inside the limit: split at line breaks, then at words."""
    parts, cur = [], ""
    for piece in re.split(r"(\n)", text):
        for w in (piece.split(" ") if ntok(tok, piece) > limit else [piece]):
            cand = cur + (" " if cur and not cur.endswith("\n") and w != "\n" else "") + w
            if cur.strip() and ntok(tok, cand) > limit:
                parts.append(cur.strip())
                cur = w
            else:
                cur = cand
    if cur.strip():
        parts.append(cur.strip())
    return parts


def split_sentences(text, tok, limit):
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", text)
    parts, cur = [], ""
    for s in sents:
        cand = (cur + " " + s).strip()
        if cur and ntok(tok, cand) > limit:
            parts.append(cur)
            cur = s
        else:
            cur = cand
    if cur:
        parts.append(cur)
    out = []
    for x in parts:
        out += hard_split(x, tok, limit) if ntok(tok, x) > limit else [x]
    return out


_cache = {}


def ntok(tok, text):
    if text not in _cache:
        _cache[text] = len(tok.encode(text, add_special_tokens=False).ids)
    return _cache[text]


def chunk_doc(doc, pages, tok, stage):
    """Returns (chunks, n_units_split): FIX-8b - a step / bullet / table row longer than MAX_TOK is not a real step
    (a bullet that swallowed the following text, or a layout row) and is split like a paragraph; FIX-8d - a chunk
    below MIN_TOK is merged into the next (else the previous) chunk of the document when the result fits MAX_TOK."""
    units, n_split = [], 0
    for kind, text, p0, p1 in units_of(pages):
        if kind != "heading" and ntok(tok, text) > MAX_TOK:
            n_split += kind != "paragraph"
            units += [("paragraph", x, p0, p1) for x in split_sentences(text, tok, MAX_TOK)]
        elif kind == "heading" and ntok(tok, text) > MAX_TOK:
            units += [("paragraph", x, p0, p1) for x in hard_split(text, tok, MAX_TOK)]
        else:
            units.append((kind, text, p0, p1))
    heads, cur, chunks = [], None, []

    def close():
        nonlocal cur
        if cur and cur["parts"]:
            chunks.append(cur)
        cur = None

    for kind, text, p0, p1 in units:
        if kind == "heading":
            if cur and cur["n"] >= MIN_TOK:
                close()
            heads = heads[-2:] + [text[:80]]  # the last 3 headings form the section path
        t = ntok(tok, text)
        if cur and cur["n"] + t + 1 > MAX_TOK:
            close()
        if cur is None:
            cur = {"parts": [], "n": 0, "page_start": p0, "page_end": p1, "section_path": " > ".join(heads)}
        cur["parts"].append(text)
        cur["n"] += t + 1
        cur["page_end"] = max(cur["page_end"], p1)
    close()
    # FIX-8d: merge small chunks
    i = 0
    while i < len(chunks):
        c = chunks[i]
        if c["n"] < MIN_TOK and len(chunks) > 1:
            if i + 1 < len(chunks) and c["n"] + chunks[i + 1]["n"] <= MAX_TOK:
                nx = chunks[i + 1]
                chunks[i + 1] = {"parts": c["parts"] + nx["parts"], "n": c["n"] + nx["n"],
                                 "page_start": c["page_start"], "page_end": max(c["page_end"], nx["page_end"]),
                                 "section_path": c["section_path"] or nx["section_path"]}
                del chunks[i]
                continue
            if i > 0 and c["n"] + chunks[i - 1]["n"] <= MAX_TOK:
                pv = chunks[i - 1]
                pv["parts"] += c["parts"]
                pv["n"] += c["n"]
                pv["page_end"] = max(pv["page_end"], c["page_end"])
                del chunks[i]
                continue
        i += 1
    out, per_page = [], Counter()
    for c in chunks:
        text = "\n".join(c["parts"])
        idx = per_page[c["page_start"]]
        per_page[c["page_start"]] += 1
        out.append({"chunk_id": f"{doc}#p{c['page_start']:03d}#c{idx:02d}", "doc_id": doc,
                    "section_path": c["section_path"], "page_start": c["page_start"], "page_end": c["page_end"],
                    "timeline_stage": stage, "n_tokens": ntok(tok, text), "text": text,
                    "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()})
    return out, n_split


def shingles(text):
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i + SHINGLE]) for i in range(max(1, len(w) - SHINGLE + 1))}


def dedup(chunks, meta):
    def rank(c):
        m = meta[c["doc_id"]]
        return (TIER_RANK.get(m["tier"][:1], 9), -m["year"], c["chunk_id"])

    log, drop = [], set()
    by_hash = defaultdict(list)
    for c in chunks:
        by_hash[c["sha256"]].append(c)
    for grp in by_hash.values():
        if len(grp) > 1:
            keep = min(grp, key=rank)
            for c in grp:
                if c is not keep:
                    drop.add(c["chunk_id"])
                    log.append({"removed": c["chunk_id"], "kept": keep["chunk_id"], "kind": "exact", "jaccard": "1.000"})
    rest = [c for c in chunks if c["chunk_id"] not in drop]
    sh = {c["chunk_id"]: shingles(c["text"]) for c in rest}
    inv = defaultdict(list)
    for c in rest:
        for s in sh[c["chunk_id"]]:
            inv[s].append(c["chunk_id"])
    byid = {c["chunk_id"]: c for c in rest}
    pairs = set()
    for cid in sh:
        cnt = Counter()
        for s in sh[cid]:
            lst = inv[s]
            if len(lst) <= 200:
                cnt.update(x for x in lst if x > cid)
        for other, k in cnt.items():
            a, b = len(sh[cid]), len(sh[other])
            if k >= NEAR_J * max(a, b) * 0.5:  # cheap pre-filter; exact Jaccard below
                pairs.add((cid, other))
    for a, b in sorted(pairs):
        if a in drop or b in drop:
            continue
        A, B = sh[a], sh[b]
        j = len(A & B) / len(A | B)
        if j >= NEAR_J:
            keep, rem = sorted([byid[a], byid[b]], key=rank)
            drop.add(rem["chunk_id"])
            log.append({"removed": rem["chunk_id"], "kept": keep["chunk_id"], "kind": "near", "jaccard": f"{j:.3f}"})
    return [c for c in chunks if c["chunk_id"] not in drop], log


def main():
    """Chunks every inclusion_decision == include row of the manifest from --text-dir (all must exist)."""
    global MANIFEST, TEXT, OUT, DEDUP_LOG, REPORT
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--text-dir", default=str(TEXT))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--dedup-log", default=str(DEDUP_LOG))
    ap.add_argument("--report", default=str(REPORT))
    a = ap.parse_args()
    MANIFEST, TEXT, OUT = Path(a.manifest).resolve(), Path(a.text_dir).resolve(), Path(a.out).resolve()
    DEDUP_LOG, REPORT = Path(a.dedup_log).resolve(), Path(a.report).resolve()
    for p in (OUT, DEDUP_LOG, REPORT, DEDUP_LIST):
        if p.exists():
            sys.exit(f"ERROR: {p} exists; refusing to overwrite")
    raw_rows = list(csv.reader(open(MANIFEST, encoding="utf-8", newline="")))
    bad = [(r[0] if r else "", len(r)) for r in raw_rows[1:] if len(r) != len(raw_rows[0])]
    if bad:
        sys.exit(f"ERROR: {MANIFEST.name}: rows whose number of values differs from the header: {bad}")
    manifest = {r[0]: dict(zip(raw_rows[0], r)) for r in raw_rows[1:]}
    meta = {d: {"tier": r["tier"].strip() or "C", "year": int(r["year"]) if r["year"].strip().isdigit() else 0,
                "stage": r["timeline_stages"].strip()} for d, r in manifest.items()}
    tok, rev = load_tokenizer()
    docs = [d for d, r in manifest.items() if r.get("inclusion_decision", "").strip() == "include"]
    files = [TEXT / f"{d}.jsonl" for d in docs]
    if not files or not all(f.exists() for f in files):
        sys.exit(f"ERROR: missing text files in {TEXT}: {[f.name for f in files if not f.exists()]}")
    all_chunks, per_doc = [], {}
    for f in files:
        doc = f.stem
        pages = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
        ch, over = chunk_doc(doc, pages, tok, meta[doc]["stage"])
        all_chunks += ch
        per_doc[doc] = {"chunks": len(ch), "tokens": sum(c["n_tokens"] for c in ch), "split_units": over,
                        "below_min": sum(c["n_tokens"] < MIN_TOK for c in ch),
                        "above_max": sum(c["n_tokens"] > MAX_TOK for c in ch)}
        print(f"{doc}: {len(ch)} chunks", flush=True)
    ids = [c["chunk_id"] for c in all_chunks]
    assert len(ids) == len(set(ids)), "duplicate chunk_id"
    kept, log = dedup(all_chunks, meta)
    # log only: "kept" = the FINAL surviving chunk (a chunk can be removed against one that is itself removed later);
    # "compared_with" = the chunk the similarity was measured against
    rem_to = {x["removed"]: x["kept"] for x in log}
    for x in log:
        final, seen = x["kept"], set()
        while final in rem_to and final not in seen:
            seen.add(final)
            final = rem_to[final]
        x["compared_with"], x["kept"] = x["kept"], final
    kept_ids = {c["chunk_id"] for c in kept}
    assert all(x["kept"] in kept_ids for x in log) and len({x["removed"] for x in log}) == len(log) == \
        len(all_chunks) - len(kept), "dedup log does not match the kept chunks"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for c in kept:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with open(DEDUP_LOG, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["removed", "kept", "compared_with", "kind", "jaccard"])
        w.writeheader()
        w.writerows(log)
    byid = {c["chunk_id"]: c for c in all_chunks}
    snip = lambda cid: re.sub(r"\s+", " ", byid[cid]["text"])[:150]
    n_ex = sum(x["kind"] == "exact" for x in log)
    D = [f"Chunks removed by dedup: {len(log)} entries = {n_ex} exact + {len(log) - n_ex} near "
         f"({len(all_chunks)} chunks before dedup, {len(kept)} kept)",
         "removed id -> kept id (the FINAL surviving chunk) | kind | similarity (Jaccard of 5-word shingles; exact = "
         "same sha256) measured against 'compared with' when that differs; then the first 150 characters of both", ""]
    for k, x in enumerate(log, 1):
        cw = f"; compared with {x['compared_with']}" if x["compared_with"] != x["kept"] else ""
        D += [f"{k:>3}. {x['removed']}  ->  kept {x['kept']}  ({x['kind']}, {x['jaccard']}{cw})",
              f"   removed: {snip(x['removed'])!r}", f"   kept:    {snip(x['kept'])!r}", ""]
    DEDUP_LIST.write_text("\n".join(D) + "\n", encoding="utf-8")
    toks = sorted(c["n_tokens"] for c in kept)
    removed_per_doc = Counter(x["removed"].split("#")[0] for x in log)
    L = [f"CHUNKING REPORT (corpus v0.2) - {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
         f"tokenizer: {TOKENIZER_REPO} tokenizer.json only, revision {rev} (tokens counted without special tokens)",
         f"target {MIN_TOK}-{MAX_TOK} tokens, overlap {OVERLAP}; numbered steps/bullets, table rows and headings are "
         f"not split unless longer than {MAX_TOK} tokens (then split like paragraphs: sentence ends, then lines/words); "
         f"chunks < {MIN_TOK} merged with a neighbour when the result is <= {MAX_TOK}",
         f"dedup: exact sha256, then {SHINGLE}-word shingle Jaccard >= {NEAR_J}; keep higher tier, then newer year",
         f"chunks before dedup {len(all_chunks):,}; removed exact {sum(x['kind'] == 'exact' for x in log)}, near "
         f"{sum(x['kind'] == 'near' for x in log)}; kept {len(kept):,}",
         f"tokens per kept chunk: min {toks[0]}, median {toks[len(toks) // 2]}, max {toks[-1]}; "
         f"< {MIN_TOK}: {sum(t < MIN_TOK for t in toks)}, > {MAX_TOK}: {sum(t > MAX_TOK for t in toks)}; "
         f"total tokens {sum(toks):,}",
         f"output {OUT.relative_to(REPO)} sha256 {hashlib.sha256(OUT.read_bytes()).hexdigest()}",
         f"manifest {MANIFEST.relative_to(REPO)} ({len(docs)} include documents); text {TEXT.relative_to(REPO)}", ""]
    for d, s in per_doc.items():
        L.append(f"{d:<18} chunks {s['chunks']:>4} (removed by dedup {removed_per_doc.get(d, 0)}), tokens "
                 f"{s['tokens']:>7,}, < {MIN_TOK}: {s['below_min']}, > {MAX_TOK}: {s['above_max']} "
                 f"(steps/rows over {MAX_TOK} tokens split: {s['split_units']})")
    L += ["", f"A chunk below {MIN_TOK} tokens remains only where merging it with a neighbour would exceed {MAX_TOK} "
              "tokens, or in a very short document. A chunk can exceed MAX_TOK by a few tokens because parts are "
              "joined with line breaks (counted per part + 1).",
          "timeline_stage is the document's timeline_stages value from the manifest (document level)."]
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:7]))


if __name__ == "__main__":
    main()

"""Week 12 P5: download the TIM procedure corpus and record licence evidence (development; corpus NOT frozen).

Input  corpus/corpus_manifest_draft.csv (left unchanged). Its 39 data rows have 34 fields under a 32-column header
       (two extra empty fields inside the empty block); they are read with fields 0-16 -> columns 0-16, field 30 ->
       inclusion_decision, field 31 -> known_issues (all other fields are empty; checked).
Rules  rows with inclusion_decision == include are downloaded; Austroads rows and exclude rows are skipped; "to check"
       rows are not downloaded (noted). Files go to corpus/raw/<doc_id>/ (gitignored).
         PDF URL            -> the PDF (<doc_id>.pdf)
         HTML publication   -> the index page + the HTML pages it links to on the same host under the same path prefix
                               (depth 1, at most MAX_PAGES pages); prefix = the folder of the index page when its file
                               name is index/default/toc, else the page path without its extension (so a single page
                               or a chapter page does not pull in the rest of its site or handbook). PDF links found in
                               an HTML publication are recorded, not downloaded (the HTML pages are the document).
         landing page       -> a row whose format says PDF but whose URL answers HTML: the page is saved and the PDF
                               links on it (same host) are downloaded; this is written to known_issues. If no PDF is
                               obtained, the row is NOT a document: an HTML error page (title with error / not found /
                               404, i.e. a soft 404) counts as download_failed, any other page as landing_only; neither
                               gets a sha256, so P6 does not extract it (FIX-5, after the first run)
       1 s between requests, a clear User-Agent, each URL tried 3 times (1 + 2 retries), then download_failed.
Output corpus/corpus_manifest_v0.1.csv (the 32 draft columns + born_digital_or_scanned; permits_* copied unchanged),
       corpus/raw/<doc_id>/download.json (URLs, statuses, page order), results/corpus/download_report.txt.
Licence evidence is extracted automatically (sentences with copyright / notice / licence / public domain / reproduce /
permission words from the front matter or notice pages, with their page) and must be checked by a person.

  .venv-event-service\\Scripts\\python.exe scripts\\corpus_download.py
"""
import csv
import hashlib
import io
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlparse

import httpx
import pdfplumber
from bs4 import BeautifulSoup

REPO = Path(__file__).resolve().parents[1]
DRAFT = REPO / "corpus" / "corpus_manifest_draft.csv"
OUT_MANIFEST = REPO / "corpus" / "corpus_manifest_v0.1.csv"
RAW = REPO / "corpus" / "raw"
REPORT = REPO / "results" / "corpus" / "download_report.txt"
UA = "TIM-corpus-builder/0.1 (university senior project on traffic incident management; research use; polite crawler)"
DELAY_S, TRIES, MAX_PAGES, TIMEOUT = 1.0, 3, 80, 90
EXTRA_COL = "born_digital_or_scanned"
INDEX_NAMES = {"index", "default", "toc"}
LICENCE_RE = re.compile(r"(copyright|©|\(c\)|public domain|licen[cs]e|reproduc|permission|all rights reserved|"
                        r"crown copyright|open government|notice|disclaimer|may be freely|without permission|"
                        r"not copyrighted|is not subject to copyright)", re.I)
CONTRACTOR_RE = re.compile(r"(Performing Organization Name and Address|Prepared by|Authors?:)", re.I)
CREDIT_RE = re.compile(r"(Source:|Photo(?:graph)?(?: credit)?:|Courtesy of|Image:|Figure source|©\s*\w|Reprinted with "
                       r"permission|Used with permission|Adapted from)", re.I)

_last = [0.0]


def polite_get(client, url):
    """GET with 1 s spacing and 3 tries. Returns (response or None, attempts log)."""
    log = []
    for attempt in range(1, TRIES + 1):
        wait = DELAY_S - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            r = client.get(url)
            log.append({"attempt": attempt, "status": r.status_code, "final_url": str(r.url),
                        "content_type": r.headers.get("content-type", "")})
            if r.status_code == 200:
                return r, log
        except Exception as e:  # noqa: BLE001
            log.append({"attempt": attempt, "error": f"{type(e).__name__}: {str(e)[:200]}"})
    return None, log


def read_draft():
    rows = list(csv.reader(open(DRAFT, encoding="utf-8", newline="")))
    header, data = rows[0], rows[1:]
    out = []
    for r in data:
        if len(r) == len(header):
            out.append(dict(zip(header, r)))
            continue
        if len(r) != 34 or any(v for i, v in enumerate(r) if i not in set(range(17)) | {30, 31}):
            sys.exit(f"ERROR: unexpected row layout for {r[:1]} ({len(r)} fields)")
        d = {h: "" for h in header}
        d.update(zip(header[:17], r[:17]))
        d["inclusion_decision"], d["known_issues"] = r[30], r[31]
        out.append(d)
    return header, out


def is_pdf(resp):
    return "pdf" in resp.headers.get("content-type", "").lower() or resp.content[:5] == b"%PDF-"


def prefix_of(url):
    p = urlparse(url).path
    name = p.rsplit("/", 1)[-1]
    stem = name.rsplit(".", 1)[0]
    if stem.lower() in INDEX_NAMES or name == "":
        return p.rsplit("/", 1)[0] + "/"
    return p.rsplit(".", 1)[0] if "." in name else p


def links(html, base):
    soup = BeautifulSoup(html, "html.parser")
    seen, out = set(), []
    for a in soup.find_all("a", href=True):
        u = urldefrag(urljoin(base, a["href"].strip()))[0]
        if u.startswith("http") and u not in seen:
            seen.add(u)
            out.append(u)
    return out


def safe_name(i, url):
    tail = re.sub(r"[^A-Za-z0-9._-]+", "_", urlparse(url).path.rsplit("/", 1)[-1] or "index") or "page"
    return f"{i:03d}_{tail}"[:120]


def sentences(text):
    """Sentences with their whitespace (incl. line breaks) collapsed to single spaces (FIX-6)."""
    return [re.sub(r"\s+", " ", s).strip() for s in re.split(r"(?<=[.!?])\s+|\n{2,}", re.sub(r"[ \t]+", " ", text))
            if s.strip()]


def pdf_facts(path):
    """pages_total, pages without a text layer, scanned?, licence sentences (front 8 + last 2 pages), author hint,
    third-party credit hint."""
    facts = {"pages_total": 0, "pages_no_text": [], "licence": [], "author_lines": [], "credits": []}
    with pdfplumber.open(path) as pdf:
        n = len(pdf.pages)
        facts["pages_total"] = n
        look = sorted(set(range(min(8, n))) | set(range(max(0, n - 2), n)))
        for i, page in enumerate(pdf.pages):
            has_chars = bool(page.chars)
            if not has_chars:
                facts["pages_no_text"].append({"page": i + 1, "images": len(page.images)})
            if i in look and has_chars:
                t = page.extract_text() or ""
                facts["licence"] += [{"page": i + 1, "text": s[:400]} for s in sentences(t) if LICENCE_RE.search(s)]
                for line in t.splitlines():
                    if CONTRACTOR_RE.search(line):
                        facts["author_lines"].append({"page": i + 1, "text": line.strip()[:200]})
            if has_chars and len(facts["credits"]) < 5 and i < 200:
                t = page.extract_text() or ""
                for line in t.splitlines():
                    if CREDIT_RE.search(line) and len(facts["credits"]) < 5:
                        facts["credits"].append({"page": i + 1, "text": line.strip()[:200]})
            page.flush_cache()
    # FIX-6: scanned = most pages have no text layer (one image-only cover page does not make a document scanned)
    facts["scanned"] = len(facts["pages_no_text"]) > 0.5 * n
    return facts


def html_facts(pages):
    """pages: [(name, html bytes)] in page order. Licence sentences from every page (notice/disclaimer text is usually
    on the index or a notice page); 'page' = page number in the saved order."""
    facts = {"pages_total": len(pages), "pages_no_text": [], "licence": [], "author_lines": [], "credits": []}
    for i, (_, html) in enumerate(pages, start=1):
        soup = BeautifulSoup(html, "html.parser")
        for t in soup(["script", "style", "nav", "header", "footer"]):
            t.decompose()
        text = soup.get_text("\n")
        if not text.strip():
            facts["pages_no_text"].append({"page": i, "images": 0})
        facts["licence"] += [{"page": i, "text": s[:400]} for s in sentences(text) if LICENCE_RE.search(s)][:8]
        for line in text.splitlines():
            if CONTRACTOR_RE.search(line) and len(facts["author_lines"]) < 5:
                facts["author_lines"].append({"page": i, "text": line.strip()[:200]})
            if CREDIT_RE.search(line) and len(facts["credits"]) < 5:
                facts["credits"].append({"page": i, "text": line.strip()[:200]})
    facts["scanned"] = False
    return facts


def author_type(facts, publisher):
    for a in facts["author_lines"]:
        t = a["text"]
        if re.search(r"Performing Organization|Prepared by", t, re.I):
            return f"contractor named (p{a['page']}: {t[:120]})"
    if re.search(r"FHWA|FEMA|USFA|PHMSA", publisher):
        return "federal staff (no contractor named in the front matter; automated check)"
    return "other"


def dedupe_licence(items, k=12):
    seen, out = set(), []
    for x in items:
        key = x["text"][:120]
        if key not in seen:
            seen.add(key)
            out.append(x)
    return out[:k]


def download_row(client, row):
    doc, url = row["doc_id"], row["source_url"].strip()
    folder = RAW / doc
    folder.mkdir(parents=True, exist_ok=True)
    rec = {"doc_id": doc, "source_url": url, "accessed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "requests": [], "files": [], "kind": None, "pdf_links_not_downloaded": [], "issues": []}
    r, log = polite_get(client, url)
    rec["requests"].append({"url": url, "log": log})
    if r is None:
        rec["kind"] = "download_failed"
        return rec
    if is_pdf(r):
        p = folder / f"{doc}.pdf"
        p.write_bytes(r.content)
        rec["kind"], rec["files"] = "pdf", [p.name]
        return rec
    # HTML
    index_html = r.content
    base = str(r.url)
    pdf_expected = row["format_size"].strip().upper().startswith("PDF")
    if pdf_expected:  # landing page: save it, download the linked PDFs on the same host
        (folder / "000_landing.html").write_bytes(index_html)
        rec["files"].append("000_landing.html")
        host = urlparse(base).netloc
        pdfs = [u for u in links(index_html, base) if urlparse(u).netloc == host and
                (u.lower().endswith(".pdf") or "/download" in u.lower() or "pdf" in u.lower())]
        rec["issues"].append(f"format_size says PDF but {url} answers HTML (landing page); "
                             f"{len(pdfs)} PDF-like links on the same host tried")
        got = 0
        for i, u in enumerate(pdfs[:5], start=1):
            pr, plog = polite_get(client, u)
            rec["requests"].append({"url": u, "log": plog})
            if pr is not None and is_pdf(pr):
                name = f"{doc}_{i:02d}.pdf" if got else f"{doc}.pdf"
                (folder / name).write_bytes(pr.content)
                rec["files"].append(name)
                got += 1
        rec["kind"] = "pdf_via_landing" if got else "landing_only"
        if not got:
            rec["issues"].append("no PDF could be downloaded from the landing page")
        return rec
    host, prefix = urlparse(base).netloc, prefix_of(base)
    pages = [(base, index_html)]
    cand = []
    for u in links(index_html, base):
        pu = urlparse(u)
        if pu.netloc != host or not pu.path.startswith(prefix) or u == base:
            continue
        if pu.path.lower().endswith(".pdf"):
            rec["pdf_links_not_downloaded"].append(u)
            continue
        if re.search(r"\.(jpg|jpeg|png|gif|zip|docx?|xlsx?|pptx?|mp4)$", pu.path, re.I):
            continue
        cand.append(u)
    if len(cand) > MAX_PAGES - 1:
        rec["issues"].append(f"{len(cand)} linked pages; only the first {MAX_PAGES - 1} downloaded (MAX_PAGES)")
        cand = cand[:MAX_PAGES - 1]
    for u in cand:
        pr, plog = polite_get(client, u)
        rec["requests"].append({"url": u, "log": plog})
        if pr is None:
            rec["issues"].append(f"page failed: {u}")
            continue
        if "html" not in pr.headers.get("content-type", "").lower():
            continue
        pages.append((str(pr.url), pr.content))
    for i, (u, html) in enumerate(pages):
        name = safe_name(i, u) + ("" if safe_name(i, u).lower().endswith((".htm", ".html")) else ".html")
        (folder / name).write_bytes(html)
        rec["files"].append(name)
    rec["page_urls"] = [u for u, _ in pages]
    rec["prefix"] = prefix
    rec["kind"] = "html"
    return rec


def main():
    if OUT_MANIFEST.exists():
        sys.exit(f"ERROR: {OUT_MANIFEST} exists; refusing to overwrite")
    header, rows = read_draft()
    RAW.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    out_rows, lines, summary = [], [], {}
    with httpx.Client(headers={"User-Agent": UA}, follow_redirects=True, timeout=TIMEOUT) as client:
        for row in rows:
            doc, dec = row["doc_id"], row["inclusion_decision"].strip().lower()
            new = dict(row)
            new[EXTRA_COL] = ""
            if "austroads" in row["publisher"].lower() or dec == "exclude":
                summary[doc] = "skipped (exclude / Austroads)"
                out_rows.append(new)
                continue
            if dec != "include":
                summary[doc] = f"not downloaded ({row['inclusion_decision']})"
                out_rows.append(new)
                continue
            if (RAW / doc / "download.json").exists():
                rec = json.loads((RAW / doc / "download.json").read_text(encoding="utf-8"))  # resume
            else:
                print(f"{doc}: {row['source_url']}", flush=True)
                rec = download_row(client, row)
                (RAW / doc / "download.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
            folder = RAW / doc
            issues = list(rec["issues"])
            if rec["kind"] == "landing_only":  # FIX-5: a landing/error page without a PDF is not the document
                html = (folder / rec["files"][0]).read_bytes()
                m = re.search(rb"<title>(.*?)</title>", html, re.S | re.I)
                title = m.group(1).decode("utf-8", "replace").strip() if m else ""
                if re.search(r"error|not found|404", title, re.I):
                    issues.append(f"the URL answers an HTML error page (soft 404, title {title!r}); counted as "
                                  "download_failed")
                    rec = {**rec, "kind": "download_failed"}
                else:
                    summary[doc] = "landing_only (no PDF could be downloaded; not used as a document)"
                    issues.append(f"landing page only (title {title!r}); the PDF could not be downloaded automatically;"
                                  " not used as a document")
                    new["known_issues"] = "; ".join(x for x in [row["known_issues"], *issues] if x)
                    out_rows.append(new)
                    continue
            if rec["kind"] == "download_failed":
                summary[doc] = "download_failed"
                issues.append("download_failed after 3 tries: " + json.dumps(rec["requests"][0]["log"])[:300])
                new["known_issues"] = "; ".join(x for x in [row["known_issues"], *issues] if x)
                out_rows.append(new)
                continue
            pdfs = [f for f in rec["files"] if f.endswith(".pdf")]
            if pdfs:
                main_pdf = folder / pdfs[0]
                blob = main_pdf.read_bytes()
                facts = pdf_facts(main_pdf)
                if len(pdfs) > 1:
                    issues.append(f"{len(pdfs)} PDFs downloaded from the landing page; the first is the document")
            else:
                pages = [(f, (folder / f).read_bytes()) for f in rec["files"]]
                blob = b"".join(h for _, h in pages)
                facts = html_facts(pages)
            lic = dedupe_licence(facts["licence"])
            new["accessed_date"] = rec["accessed_utc"]
            new["sha256"] = hashlib.sha256(blob).hexdigest()
            new["file_size_bytes"] = str(len(blob))
            new["pages_total"] = str(facts["pages_total"])
            nt = len(facts["pages_no_text"])
            new[EXTRA_COL] = ("scanned" if facts["scanned"] else "born-digital") + (
                f" ({nt} page(s) without a text layer)" if nt and not facts["scanned"] else "")
            new["licence_evidence"] = (" | ".join(f"p{x['page']}: {x['text']}" for x in lic)
                                       or "no copyright/notice/licence sentence found automatically")
            new["author_type"] = author_type(facts, row["publisher"])
            new["third_party_content_flag"] = (("yes (" + "; ".join(f"p{c['page']}: {c['text'][:80]}"
                                                                    for c in facts["credits"][:3]) + ")")
                                               if facts["credits"] else "no credit lines found automatically")
            no_text = facts["pages_no_text"]
            if no_text:
                issues.append(f"{len(no_text)} page(s) without a text layer: "
                              + ", ".join(f"p{p['page']}({p['images']} img)" for p in no_text[:10]))
            if rec.get("pdf_links_not_downloaded"):
                issues.append(f"{len(rec['pdf_links_not_downloaded'])} PDF link(s) in the HTML publication not "
                              f"downloaded (HTML pages used), e.g. {rec['pdf_links_not_downloaded'][0]}")
            # conflicts with the permits_* columns (not changed)
            lic_text = new["licence_evidence"].lower()
            if re.search(r"all rights reserved|copyright ©|© \d{4}|crown copyright", lic_text) and \
                    row["permits_redistribute"].strip().lower().startswith("yes"):
                issues.append("CONFLICT: licence evidence shows a copyright/rights claim but permits_redistribute = "
                              f"{row['permits_redistribute']!r}")
            if re.search(r"all rights reserved", lic_text) and row["permits_index"].strip().lower().startswith("yes"):
                issues.append("CHECK: 'all rights reserved' found while permits_index = yes")
            new["known_issues"] = "; ".join(x for x in [row["known_issues"], *issues] if x)
            summary[doc] = (f"{rec['kind']}: {len(rec['files'])} file(s), {len(blob):,} bytes, "
                            f"{facts['pages_total']} pages, {new[EXTRA_COL]}")
            out_rows.append(new)
    cols = header + [EXTRA_COL]
    with open(OUT_MANIFEST, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in out_rows:
            w.writerow({c: r.get(c, "") for c in cols})
    n_ok = sum(1 for v in summary.values() if v.split(":")[0] in ("pdf", "html", "pdf_via_landing", "landing_only"))
    L = [f"CORPUS DOWNLOAD REPORT (Week 12 P5) - {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
         f"input {DRAFT.relative_to(REPO)} sha256 {hashlib.sha256(DRAFT.read_bytes()).hexdigest()} ({len(rows)} rows; "
         "read with the 34-field realignment, see the script docstring)",
         f"output {OUT_MANIFEST.relative_to(REPO)} ({len(cols)} columns: the 32 draft columns + {EXTRA_COL}); raw files "
         f"under corpus/raw/<doc_id>/ (gitignored)",
         f"User-Agent: {UA}; {DELAY_S:.0f} s between requests; {TRIES} tries per URL; HTML depth 1, max {MAX_PAGES} pages",
         f"downloaded {n_ok}; failed {sum(v == 'download_failed' for v in summary.values())}; landing page only "
         f"{sum(v.startswith('landing_only') for v in summary.values())}; skipped "
         f"{sum(v.startswith('skipped') for v in summary.values())}; not downloaded (to check) "
         f"{sum(v.startswith('not downloaded') for v in summary.values())}", ""]
    for r in out_rows:
        d = r["doc_id"]
        L.append(f"{d:<18} {summary.get(d, '?')}")
        if r.get("known_issues"):
            L.append(f"{'':<18} issues: {r['known_issues'][:600]}")
        if r.get("licence_evidence"):
            L.append(f"{'':<18} licence: {r['licence_evidence'][:400]}")
    L += ["", "Licence evidence, author_type and third_party_content_flag were extracted automatically and must be "
              "checked by a person; the permits_* columns were copied from the draft unchanged."]
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:6]))


if __name__ == "__main__":
    main()

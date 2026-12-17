"""Corpus v0.2: extract page-numbered text for every include document of the corpus manifest.

Input  corpus/corpus_manifest_v0.2.csv (read with its header; every row must have as many values as the header, else
       stop; only rows with inclusion_decision == include; --docs restricts to some of them) and corpus/raw/<doc_id>/.
       Source file: the PDF/HTML files in download.json when that download succeeded; otherwise the single PDF placed
       manually in the folder (0 or 2+ -> stop).
Rules  PDF   pdfplumber (version recorded), page.extract_text() (two-column pages: left, then right column); pages keep
             their PDF page number (1-based). No OCR: a page with no text layer is kept as an empty page and listed;
             a document whose pages are mostly without text is flagged "scanned".
       HTML  BeautifulSoup: the main content container only (<main>, else <article>, else the element with id/class
             content / contenttext / contentdiv / main-content holding >= 30% of the body text, else <body>), with
             script/style/nav/header/footer/aside/form removed; every saved HTML file is one "page". Headings, list
             items and data-table rows become separate lines; numbered list items keep their number ("3. ").
       Cleaning (clean_pages; every removed line is listed in results/corpus/v02/removed_lines_v02.txt)
             HTML: navigation lines (is_nav: "Next Page >>", "Previous | Table of Contents | Next", "US DOT Home |
             FHWA Home | ...", breadcrumbs "Home >> ...", "Contents >> ...", "<< Prev", lines of only "-" / "|"); the "# " title line
             is kept on its first page only. Both: the "Form DOT F 1700.7 ... Reproduction of completed page
             authorized" line. Table of contents: on a TOC page (>= 60% of its lines are TOC lines:
             dot leaders + page number, or page number after 2+ spaces/tab) the TOC lines and the "Contents"/
             "Table of Contents"/"List of Figures/Tables" heading are removed (TOC_LINE, results/corpus/v02/
             toc_removed_v02.txt); TOC-like lines on other pages are kept.
             PDF: page-number lines ("15", "8-12", "Page 12", "12 of 66", "Page 2 / 84") only among the first/last 3
             non-empty lines of a page; number-only lines in the page body (table values) are kept.
             Both: repeated header/footer lines = a line (digits normalised) on > 50% of the pages (HTML >= 4 pages,
             PDF >= 10 pages), never a line without letters and never a structural label (Article N, Standard:/
             Guidance:/Option:/Support:, CHAPTER 6O, Section 6O.01).
             Hyphenated line breaks are joined ("inci-\\ndent" -> "incident") only when the next line starts with a
             lower-case letter. Numbered steps and table rows stay one line each (no reflow).
       Page selection  pages_included starting "N-M" in the manifest -> PDF pages N..M only; known_issues "exclude
             Appendices B and C" -> cut from the LAST line starting "Appendix B" (the table of contents lists it
             first) to the end; MUTCD-11-6O: Chapter 6O only (from the "CHAPTER 6O" heading line up to the "CHAPTER 6P"
             heading line); TSM-CH8-2026: incident pages only (TSM_INCIDENT_RE >= 3 hits); otherwise all pages.
Quality check: 3 random pages per document (numpy seed 0) are printed (first 300 characters) into the report, with
       automatic notes; they must be read by a person.
Output corpus/text/v0.2/<doc_id>.jsonl (doc_id, page, text, n_chars, source_file), results/corpus/v02/
       extraction_report_v02.txt, extraction_summary_v02.json, removed_lines_v02.txt. Nothing is overwritten.

  .venv-event-service\\Scripts\\python.exe scripts\\corpus_extract_text.py
"""
import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pdfplumber
from bs4 import BeautifulSoup

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "corpus" / "corpus_manifest_v0.2.csv"
RAW = REPO / "corpus" / "raw"
TEXT = REPO / "corpus" / "text" / "v0.2"
REPORT = REPO / "results" / "corpus" / "v02" / "extraction_report_v02.txt"
SUMMARY = REPO / "results" / "corpus" / "v02" / "extraction_summary_v02.json"
REMOVED = REPO / "results" / "corpus" / "v02" / "removed_lines_v02.txt"
TOC_OUT = REPO / "results" / "corpus" / "v02" / "toc_removed_v02.txt"
LIST_OUT = REPO / "results" / "corpus" / "v02" / "list_pages_removed_v02.txt"
TABLE_REVIEW = REPO / "results" / "corpus" / "v02" / "rotated_tables_review_v02.md"
TABLE_PNG = REPO / "results" / "corpus" / "v02" / "rotated_tables"
VOCAB_LIBRARY = REPO / "corpus" / "chunks" / "v0.2_attempt9" / "library_v0.2.jsonl"  # vocabulary for the table checks
REPEAT_SHARE = 0.5
MIN_PAGES_FOR_REPEAT = {"html": 4, "pdf": 10}  # PDFs with < 10 pages: no repeated-line rule
SEQ_SHARE = 0.5  # page-number sequence must hold on >= 50% of the pages with text
EDGE_LINES = 3  # PDF page-number lines are removed only among the first/last 3 non-empty lines of a page
# table of contents (PDF and HTML): a TOC line is a heading + dot leaders + page number ("Scene management ..... 18",
# ". . . 18"), or a heading ending with a page number after 2+ spaces or a tab; page numbers may be roman (iv)
TOC_LINE = re.compile(r"^\S.*?(?:(?:\s?\.){3,}|…{2,})\s*(\d{1,4}|[ivxlc]{1,6})$|^\S.*\S(?: {2,}|\t)\s*(\d{1,4}|[ivxlc]{1,6})$",
                      re.I)
TOC_HEADING = re.compile(r"^(table of contents|contents|list of figures|list of tables)$", re.I)
TOC_PAGE_SHARE = 0.6  # a page is a TOC page if >= 60% of its non-empty lines are TOC lines
# contents / index pages (PDF, remove_list_pages): zone = first/last 15% of the PDF pages
LIST_ZONE, LIST_SHARE = 0.15, 0.5
LIST_ANCHOR = re.compile(r"^(contents|table of contents|index|list of (figures|tables|exhibits))$", re.I)
# a line ending with a page number or a list of page / section references: "4.1 General 41", "Police, 23, 56-58",
# "gantry signing 4.12.3, 4.12.5, 5.4.3, 7.13.6–10" (section refs and appendix refs like A4 are allowed)
_REF = r"(?:[A-Z]?\d{1,4}(?:\.\d{1,3})*(?:\s*[–-]\s*\d{1,4})?|[ivxlc]{1,6})"
LIST_LINE = re.compile(rf"\s{_REF}(?:\s*,\s*{_REF})*,?$", re.I)
LIST_PROTECT = re.compile(r"^(\d+(\.\d+)*\.?\s+)?(appendix|appendices|references|glossary|definitions|bibliography)\b",
                          re.I)
TSM_INCIDENT_RE = re.compile(r"\b(incidents?|crash(?:es)?|accidents?|emergenc(?:y|ies)|unplanned (?:event|closure)s?|"
                             r"emergency services|police|breakdowns?|collisions?)\b", re.I)
TSM_MIN_HITS = 3  # a TSM page is an incident page if it mentions the incident words at least this often
MUTCD_START = re.compile(r"^\s*CHAPTER\s+6O\b", re.I | re.M)
MUTCD_END = re.compile(r"^\s*CHAPTER\s+6P\b", re.I | re.M)
# "15", "- 15 -", "8-12", "Page 12", "12 of 66", "Page 2 / 84"
PAGE_NUM_LINE = re.compile(r"^\s*[-–]?\s*(page\s*)?\d{1,4}(\s*([-–/]|of)\s*\d{1,4})?\s*[-–]?\s*$", re.I)
# web navigation (HTML only): a line made only of these items (separated by "|"), or only "-" / "|" characters
NAV_ITEMS = {"previous", "next", "previous page", "next page", "back", "top", "back to top", "return to top",
             "table of contents", "contents", "skip", "skip to content", "to content", "skip to main content",
             "feedback", "contact us", "privacy policy", "us dot home", "fhwa home", "operations home", "home",
             "accessibility", "web policies & notices", "web policies and notices", "foia", "site map", "search",
             "publications", "print", "united states department of transportation - federal highway administration",
             "united states department of transportation – federal highway administration"}
NAV_ONLY_SYMBOLS = re.compile(r"^[\s|\-–—]*$")
# breadcrumb / pager lines that start with a navigation link ("Contents >> 4.0 TITLE", "<< Contents", ">> Next",
# "<< Prev", "Next >> ..."); the heading after a breadcrumb is repeated on its own line, so nothing is lost
NAV_PREFIX = re.compile(r"^(Home\s*>>|Contents\s*>>|<<\s*Contents\b|>>\s*Next\b|<<\s*Prev(ious)?\b|Next\s*>>)", re.I)
# Technical Report Documentation page (form DOT F 1700.7) tail line - HTML and PDF
FORM_TAIL = re.compile(r"^(Form DOT F 1700\.7\b.*Reproduction of completed pages? authorized\.?|"
                       r"Form DOT F 1700\.7(\s*\(8-72\))?\.?|Reproduction of completed pages? authorized\.?)$", re.I)
DROP_TAGS = ["script", "style", "nav", "header", "footer", "aside", "form", "noscript", "button"]


def norm_line(s):
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", s.strip().lower()))


def join_hyphens(text):
    return re.sub(r"(\w)-\n([a-z])", r"\1\2", text)


def gutter_x(page):
    """x of a two-column gutter, or None. A gutter is a vertical band (width 6 pt) between 35% and 65% of the page
    width crossed by at most max(3, 0.5%) of the body characters (a full-width line may cross it) while both sides hold
    at least 25% of the body characters (top/bottom 8% of the page, where full-width headers/footers sit, are
    ignored). Pages with fewer than 400 body characters are read as one column."""
    w, h = float(page.width), float(page.height)
    body = [c for c in page.chars if 0.08 * h < c["top"] < 0.92 * h and c["text"].strip()]
    if len(body) < 400:
        return None
    best = None
    for k in range(35, 66):
        x = w * k / 100
        crossing = sum(1 for c in body if c["x0"] < x + 3 and c["x1"] > x - 3)
        left = sum(1 for c in body if c["x1"] <= x)
        if crossing <= max(3, 0.005 * len(body)) and 0.25 <= left / len(body) <= 0.75:
            if best is None or abs(k - 50) < abs(best[0] - 50):
                best = (k, x)
    return best[1] if best else None


def pdf_pages(path, doc=None):
    """Page text; two-column pages (gutter_x) are read left column, then right column (full-width header/footer
    bands are read before/after the columns). On a TABLE_PAGES page the table area is replaced by the rewritten
    table lines (or removed): text above the table, the title line, the rows, text below (one column)."""
    out = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            # v0.2: only upright characters are read (rotated labels in figures came out reversed, e.g. "ytixelpmoc")
            n_rot = sum(1 for c in page.chars if not c.get("upright", True))
            p = page.filter(lambda o: o.get("object_type") != "char" or o.get("upright", True))
            g = gutter_x(p) if p.chars else None
            tb = process_table_page(page, doc, i) if (doc, i) in TABLE_PAGES else None
            if tb is not None:
                (x0, y0, x1, y1), lines = tb
                mid = lambda o: (o["top"] + o["bottom"]) / 2
                above = p.filter(lambda o: o.get("object_type") != "char" or mid(o) < y0).extract_text() or ""
                below = p.filter(lambda o: o.get("object_type") != "char" or mid(o) > y1).extract_text() or ""
                al = above.splitlines()
                k = next((j for j in range(len(al) - 1, max(len(al) - 5, -1), -1) if TITLE_RE.match(al[j].strip())), None)
                if k is not None and lines:  # the title becomes one line directly before the rows
                    al = al[:k] + [" ".join(x.strip() for x in al[k:])]
                t = "\n".join(x for x in ["\n".join(al), "\n".join(lines), below] if x.strip())
            elif g is None:
                t = p.extract_text() or ""
            else:
                w, h = float(p.width), float(p.height)

                def region(x0, y0, x1, y1):  # objects assigned by their centre: nothing is read twice
                    return p.filter(lambda o: x0 <= (o["x0"] + o["x1"]) / 2 < x1 and y0 <= (o["top"] + o["bottom"]) / 2 < y1)

                parts = [region(0, 0, w + 1, 0.08 * h), region(0, 0.08 * h, g, 0.92 * h),
                         region(g, 0.08 * h, w + 1, 0.92 * h), region(0, 0.92 * h, w + 1, h + 1)]
                t = "\n".join(x for x in ((q.extract_text() or "") for q in parts) if x.strip())
            out.append({"page": i, "text": t, "has_text_layer": bool(page.chars), "two_column": g is not None,
                        "rotated_chars_dropped": n_rot})
            page.flush_cache()
    return out


# ---------------------------------------------------------------------------------------------------------------
# PROTOTYPE (not used by the pipeline yet): tables whose column headings are printed vertically (rotated text) and
# whose cells hold X / check marks ("matrix tables", e.g. TMC-OPS-HB Table 5-3).
MATRIX_MARKS = {"X", "x", "✓", "✔", "√", "ü", "●"}  # "ü" = Wingdings check mark
ROW_NUM_RE = re.compile(r"^\d+(\.\d+)*\.?$")


def rotated_lines(page, x_tol=1.5):
    """Non-upright chars grouped into text lines: same rotation sign, x0 within x_tol, contiguous along the text
    direction. Each line is read in its own direction: matrix b > 0 (90° counter-clockwise) reads bottom-to-top,
    b < 0 reads top-to-bottom. Returns dicts with text, x0, x1, top, bottom."""
    rot = [c for c in page.chars if not c.get("upright", True)]
    bands = []  # 1) x bands: same rotation sign, x0 within x_tol of the band's first char
    for c in sorted(rot, key=lambda c: (c["matrix"][1] > 0, c["x0"])):
        up = c["matrix"][1] > 0
        if bands and bands[-1]["up"] == up and c["x0"] - bands[-1]["x0"] <= x_tol:
            bands[-1]["chars"].append(c)
        else:
            bands.append({"up": up, "x0": c["x0"], "chars": [c]})
    groups = []  # 2) inside a band, a vertical gap > 6 pt starts a new line
    for b in bands:
        for c in sorted(b["chars"], key=lambda c: c["top"]):
            if groups and groups[-1]["band"] is b and c["top"] <= groups[-1]["bottom"] + 6:
                groups[-1]["chars"].append(c)
                groups[-1]["bottom"] = max(groups[-1]["bottom"], c["bottom"])
            else:
                groups.append({"band": b, "up": b["up"], "bottom": c["bottom"], "chars": [c]})
    out = []
    for g in groups:
        cs = sorted(g["chars"], key=lambda c: -c["bottom"] if g["up"] else c["top"])
        txt = ""
        for prev, c in zip([None] + cs[:-1], cs):
            gap = (prev["top"] - c["bottom"]) if (prev is not None and g["up"]) else \
                  (c["top"] - prev["bottom"]) if prev is not None else 0
            if prev is not None and gap > 2 and c["text"] != " " and not txt.endswith(" "):
                txt += " "
            txt += c["text"]
        txt = re.sub(r"\s+", " ", txt).strip()
        if txt:
            out.append({"text": txt, "x0": min(c["x0"] for c in cs), "x1": max(c["x1"] for c in cs),
                        "top": min(c["top"] for c in cs), "bottom": max(c["bottom"] for c in cs)})
    return sorted(out, key=lambda l: (l["x0"], l["top"]))


def _merge_adjacent(lines, gap=3.0):
    """Lines in adjacent x bands (gap <= 3 pt) and overlapping vertically are one multi-line label. A line that
    ends with '-' followed by a lower-case start is joined without the hyphen ("Re-" + "quirements")."""
    merged = []
    for l in sorted(lines, key=lambda l: l["x0"]):
        m = next((m for m in reversed(merged) if -1 <= l["x0"] - m["x1"] <= gap and
                  min(m["bottom"], l["bottom"]) - max(m["top"], l["top"]) > 0), None)
        if m:
            if m["text"].endswith("-") and l["text"][:1].islower():
                m["text"] = m["text"][:-1] + l["text"]
            else:
                m["text"] += " " + l["text"]
            m.update(x1=max(m["x1"], l["x1"]), top=min(m["top"], l["top"]), bottom=max(m["bottom"], l["bottom"]))
        else:
            merged.append(dict(l))
    return merged


def reconstruct_matrix_table(page):
    """PROTOTYPE. Rebuild a matrix table from one pdfplumber page. Returns None if the page has no matrix table,
    else a dict: text (one 'Table columns: ...' line, then one line per row '<row label>: <heading>; <heading>'),
    headings, side_heading, rows [{label, category, marks: [heading, ...], n_marks}], unassigned_marks.

    a) rotated chars are collected (not dropped) and grouped into lines (rotated_lines);
    b) header lines = rotated lines whose bottom is on the most common bottom edge (±3 pt); adjacent x bands are
       merged into one heading (_merge_adjacent); the other rotated lines are row-group (category) labels;
    c) each line is read in its rotation direction (real words, not reversed);
    d) a mark (MATRIX_MARKS, upright, below the header) goes to the heading whose x range (±2 pt) holds its centre,
       and to the row whose vertical range holds its centre;
    e) rows: upright words left of the first mark column and right of the category labels; a row starts at a
       line whose first word is a section number (if most rows have one), else at a vertical gap > 12 pt."""
    lines = rotated_lines(page)
    if len(lines) < 3:
        return None
    hb = Counter(round(l["bottom"]) for l in lines).most_common(1)[0][0]
    head = _merge_adjacent([l for l in lines if abs(l["bottom"] - hb) <= 3])
    side = [l for l in lines if abs(l["bottom"] - hb) > 3]
    up = page.filter(lambda o: o.get("object_type") != "char" or o.get("upright", True))
    words = up.extract_words()
    marks = [w for w in words if w["text"] in MATRIX_MARKS and w["top"] > hb]
    cx = lambda w: (w["x0"] + w["x1"]) / 2
    cy = lambda w: (w["top"] + w["bottom"]) / 2
    with_mark = [h for h in head if any(h["x0"] - 2 <= cx(m) <= h["x1"] + 2 for m in marks)]
    if len(with_mark) < 1 or len(marks) < 3:
        return None
    first = min(h["x0"] for h in with_mark)
    cols = [h for h in head if h["x0"] >= first - 2]
    side_head = [h for h in head if h["x0"] < first - 2]
    rects = page.rects
    bottom = max((r["bottom"] for r in rects), default=0) if len(rects) >= 20 else max(m["bottom"] for m in marks) + 20
    left = max([l["x1"] for l in side] + [0])  # category labels only (a rotated "Handbook Section" heading sits above the row labels)
    body = [w for w in words if w["top"] > hb + 2 and w["bottom"] <= bottom + 1 and left < w["x0"] and
            w["x1"] < first - 2 and w["text"] not in MATRIX_MARKS]
    tl = []  # text lines of the row-label column
    for w in sorted(body, key=lambda w: (round(w["top"]), w["x0"])):
        if tl and abs(tl[-1]["top"] - w["top"]) <= 2:
            tl[-1]["words"].append(w)
        else:
            tl.append({"top": w["top"], "words": [w]})
    if not tl:
        return None
    numbered = sum(bool(ROW_NUM_RE.match(l["words"][0]["text"])) for l in tl)
    rows = []
    for i, l in enumerate(tl):
        start = ROW_NUM_RE.match(l["words"][0]["text"]) if numbered >= 0.3 * len(tl) else \
            (i == 0 or l["top"] - tl[i - 1]["top"] > 12)
        txt = " ".join(w["text"] for w in l["words"])
        if start or not rows:
            rows.append({"top": l["top"], "label": txt})
        else:
            rows[-1]["label"] = (rows[-1]["label"][:-1] + txt if rows[-1]["label"].endswith("-") and txt[:1].islower()
                                 else rows[-1]["label"] + " " + txt)
    for i, r in enumerate(rows):
        r["end"] = rows[i + 1]["top"] if i + 1 < len(rows) else bottom + 1
        r["marks"], r["n_marks"] = [], 0
    # category labels: side lines are clustered into x bands (gap > 5 pt starts a new band); per band the label
    # nearest to the row centre (0 if inside) is used; bands are joined left to right
    bands = []
    for l in sorted(_merge_adjacent(side), key=lambda l: l["x0"]):
        if bands and l["x0"] - max(x["x1"] for x in bands[-1]) <= 5:
            bands[-1].append(l)
        else:
            bands.append([l])
    unassigned = []
    for m in marks:
        col = next((h for h in cols if h["x0"] - 2 <= cx(m) <= h["x1"] + 2), None)
        row = next((r for r in rows if r["top"] - 4 <= cy(m) < r["end"] - 1), None)
        if col is None or row is None:
            unassigned.append({"text": m["text"], "x": round(cx(m)), "y": round(cy(m))})
            continue
        row["n_marks"] += 1
        if col["text"] not in row["marks"]:
            row["marks"].append(col["text"])
    out = ["Table columns: " + "; ".join(h["text"] for h in cols)]
    for r in rows:
        mid = (r["top"] + r["end"]) / 2
        cat = [min(b, key=lambda l: 0 if l["top"] <= mid <= l["bottom"] else min(abs(mid - l["top"]), abs(mid - l["bottom"])))["text"]
               for b in bands]
        r["category"] = " ".join(cat)
        r["marks"].sort(key=lambda t: [h["text"] for h in cols].index(t))
        lab = r["label"] + (f" ({side_head[0]['text'] if side_head else 'Group'}: {r['category']})" if cat else "")
        out.append(f"{lab}: " + ("; ".join(r["marks"]) if r["marks"] else "(no marks)"))
    return {"text": "\n".join(out), "headings": [h["text"] for h in cols],
            "side_heading": [h["text"] for h in side_head], "rows": rows, "unassigned_marks": unassigned,
            "n_marks": len(marks), "header_bottom": hb, "table_bottom": bottom}


# ---------------------------------------------------------------------------------------------------------------
# v0.2 final step: tables with rotated headings / mark columns. Pages from the rotated-text inventory
# (results/corpus/v02/rotated_pages_inventory_v02.md). Everywhere else rotated characters stay dropped.
TABLE_PAGES = {**{("TMC-OPS-HB", p): "matrix" for p in (100, 103, 113, 118, 121, 122, 123, 125, 128, 195, 196, 197)},
               ("TMC-OPS-HB", 23): "table", ("TMC-OPS-HB", 24): "table",
               ("EUEIP-RH-2021", 228): "keep", ("EUEIP-RH-2021", 229): "table",
               ("CEDR-TIM-2011", 33): "remove"}
TABLE_MARKS = MATRIX_MARKS | {"O", "M"}
TABLE_TEXT = {"char_dir_rotated": "btt"}  # "ttb" was not needed: "btt" gives the letters in reading order
TITLE_RE = re.compile(r"^(Table|Exhibit)\s+[A-Z]?\d+([-.]\d+)*\b")
TABLE_LOG = []      # one dict per processed table (written to the review file by main)
TABLE_VOCAB = None  # corpus vocabulary for the real-words check (set by main)


def table_vocab(library):
    """Corpus vocabulary for the real-words check: lower-case words of a library file, WITHOUT the chunks that
    overlap a TABLE_PAGES page (their broken table text, e.g. 'iteria', must not validate itself)."""
    vocab = set()
    for line in open(library, encoding="utf-8"):
        j = json.loads(line)
        if any(j["doc_id"] == d and j["page_start"] <= p <= j["page_end"] for d, p in TABLE_PAGES):
            continue
        vocab.update(w.lower() for w in re.findall(r"[A-Za-z]+", j["text"]))
    return vocab


def _carry(carry, texts, cells):
    """Category carry-down through vertically merged cells: a ruled cell (not None) in category column ci sets
    carry[ci] (empty if it has no category text) and clears the deeper columns that have no cell in this row
    (a cell spanning them, e.g. 'Performance' over 'In the TMC'). None = merged from above: carry is kept."""
    for ci, (t, b) in enumerate(zip(texts, cells)):
        if b is not None:
            carry[ci] = t
            for j in range(ci + 1, len(carry)):
                if cells[j] is None:
                    carry[j] = ""


def _clean_cell(s):
    """Cell text on one line; a hyphen at a line end followed by a lower-case letter is joined ("Proc-\\ness")."""
    s = re.sub(r"-\n(?=[a-z])", "", s or "")
    return re.sub(r"\s+", " ", s).strip()


def _letters(s):
    return "".join(sorted(c for c in s.lower() if c.isalpha()))


def _words_ok(texts):
    """(ok, problems): every word (letters only) is in TABLE_VOCAB and none is a reversed vocabulary word."""
    bad = []
    for t in texts:
        for w in re.findall(r"[A-Za-z]+", t):
            lw = w.lower()
            if lw not in TABLE_VOCAB or (len(lw) > 3 and lw[::-1] in TABLE_VOCAB and lw[::-1] != lw and lw not in TABLE_VOCAB):
                bad.append(w)
    return not bad, sorted(set(bad))


def _table_grid(page, table):
    """extract_table rows (char_dir_rotated='btt'); a cell holding rotated chars is re-read with rotated_lines
    (pdfplumber orders the words of a vertical label wrongly: 'Con-\\nOperational cepts')."""
    rows = table.extract(**TABLE_TEXT)
    rot = [[None] * len(r) for r in rows]  # the rotated text of each cell (category labels), else None
    for ri, row in enumerate(table.rows):
        for ci, bbox in enumerate(row.cells):
            if bbox is None:
                continue
            sub = page.crop(bbox)
            if any(not c.get("upright", True) for c in sub.chars):
                ls = _merge_adjacent(rotated_lines(sub))
                rot[ri][ci] = " ".join(l["text"] for l in sorted(ls, key=lambda l: l["x0"]))
                up = sub.filter(lambda o: o.get("object_type") != "char" or o.get("upright", True)).extract_text() or ""
                rows[ri][ci] = rot[ri][ci] + ("\n" + up if up.strip() else "")  # a cell may hold both (p123)
    return rows, rot


def _pick_table(page, kind):
    """The ruled table holding the page's rotated chars (or marks); None if extract_table finds no such table."""
    pts = [((c["x0"] + c["x1"]) / 2, (c["top"] + c["bottom"]) / 2) for c in page.chars
           if not c.get("upright", True) or c["text"] in TABLE_MARKS]
    best = None
    for t in page.find_tables():
        x0, y0, x1, y1 = t.bbox
        n = sum(x0 <= x <= x1 and y0 <= y <= y1 for x, y in pts)
        if n and (best is None or n > best[0]):
            best = (n, t)
    return best[1] if best else None


def _title_above(page, top):
    """The table title ("Table 5-3 ...") from the upright lines just above the table, joined into one line."""
    reg = page.filter(lambda o: o.get("object_type") != "char" or (o.get("upright", True) and
                      top - 60 <= (o["top"] + o["bottom"]) / 2 < top))
    ls = [x.strip() for x in (reg.extract_text() or "").splitlines() if x.strip()]
    i = next((k for k, x in enumerate(ls) if TITLE_RE.match(x)), None)
    return " ".join(ls[i:]) if i is not None else ""


def _matrix_lines(page, table, log):
    """Prototype reconstruction + independent cross-check against extract_table. Returns the lines or None."""
    r = reconstruct_matrix_table(page)
    grid, rot = _table_grid(page, table)
    if r is None:
        log["reason"] = "prototype found no matrix table"
        return None
    heads = {_letters(h): h for h in r["headings"]}
    # header row of extract_table = the row with the most cells matching a prototype heading (letter multiset)
    hrow = max(range(len(grid)), key=lambda i: sum(_letters(c or "") in heads for c in grid[i]))
    colmap = {ci: heads[_letters(c)] for ci, c in enumerate(grid[hrow]) if c and _letters(c) in heads}
    if len(colmap) != len(r["headings"]):
        log["reason"] = f"methods disagree: extract_table matched {len(colmap)} of {len(r['headings'])} headings"
        return None
    # group headings: upright cells above the heading row spanning the heading columns
    groups = []
    for ri in range(hrow):
        for ci, bbox in enumerate(table.rows[ri].cells):
            txt = _clean_cell(grid[ri][ci])
            if bbox is None or not txt:
                continue
            members = [colmap[k] for k, b in enumerate(table.rows[hrow].cells)
                       if k in colmap and b is not None and bbox[0] - 1 <= (b[0] + b[2]) / 2 <= bbox[2] + 1]
            if members:
                groups.append((txt, members))
    grouped = {h for _, m in groups for h in m}
    if grouped != set(r["headings"]):
        groups.append(("Other", [h for h in r["headings"] if h not in grouped]))
    ext, cats = {}, {}
    first_col = min(colmap)
    carry = [""] * first_col  # category = rotated text of the ruled cells left of the mark columns, carried down
    for ri in range(hrow + 1, len(grid)):
        row = grid[ri]
        _carry(carry, [rot[ri][ci] or "" for ci in range(first_col)], table.rows[ri].cells[:first_col])
        lab = None
        for c in row[:first_col]:
            for ln in (c or "").split("\n"):
                if ROW_NUM_RE.match(ln.strip().split(" ")[0] if ln.strip() else "") and lab is None:
                    lab = ln.strip()
        if lab:  # a wrapped label continues on the next lines of the same cell
            cell = next(c for c in row[:first_col] if c and lab in c)
            lab = _clean_cell(cell[cell.index(lab):])
            num = lab.split(" ")[0]
            ext[num] = {colmap[ci] for ci, c in enumerate(row) if ci in colmap and (c or "").strip() in TABLE_MARKS}
            cats[num] = " ".join(x for x in carry if x)
    diff = []
    for row in r["rows"]:
        num = row["label"].split(" ")[0]
        if set(row["marks"]) != ext.get(num):
            diff.append(f"{num}: prototype {sorted(row['marks'])} / extract_table {sorted(ext.get(num, set()))}")
    if len(ext) != len(r["rows"]):
        diff.append(f"row count: prototype {len(r['rows'])} / extract_table {len(ext)}")
    log["agreement"] = "agree on every row" if not diff else "disagree"
    if diff:
        log["reason"] = "table removed: methods disagree"
        log["diff"] = diff
        return None
    # categories: taken from the ruled cells (exact cell borders); the prototype's nearest-label guess is only compared
    cdiff = [f"{row['label'].split(' ')[0]}: prototype {row['category']!r} / ruled cells {cats.get(row['label'].split(' ')[0])!r}"
             for row in r["rows"] if row["category"] != cats.get(row["label"].split(" ")[0])]
    log["category_check"] = "prototype = ruled cells" if not cdiff else cdiff
    side = r["side_heading"][0] if r["side_heading"] else "Group"
    out = ["Table columns: " + " ".join(f"{g}: {'; '.join(m)}." for g, m in groups)]
    for row in r["rows"]:
        parts = [f"{g}: {'; '.join(h for h in m if h in row['marks'])}." for g, m in groups if set(m) & set(row["marks"])]
        c = cats.get(row["label"].split(" ")[0], "")
        cat = f" ({side}: {c})" if c else ""
        out.append(f"{row['label']}{cat}" + (" — " + " ".join(parts) if parts else ""))
    return out


def _table_lines(page, table, log):
    """Other ruled tables: checks, then one self-contained line per row. Returns the lines or None."""
    grid, rot = _table_grid(page, table)
    nonempty = lambda row: [c for c in row if c is not None and _clean_cell(c)]
    k = 0
    title = []
    while k < len(grid) and len(nonempty(grid[k])) == 1:  # title rows inside the table
        title.append(_clean_cell(nonempty(grid[k])[0]))
        k += 1
    if k >= len(grid) - 1:
        log["reason"] = "no header row"
        return None
    header, body = grid[k], grid[k + 1:]
    # headings = the title rows, the header row and every rotated (vertical heading / category) cell
    texts = title + [_clean_cell(c) for c in header if c] + [x for r_ in rot for x in r_ if x]
    ok_words, bad = _words_ok(texts)
    ok_cells = all(len(row) == len(header) for row in body)
    cells = [b for row in table.rows for b in row.cells if b is not None]
    x0, y0, x1, y1 = table.bbox
    marks = [w for w in page.extract_words() if w["text"] in TABLE_MARKS and x0 <= w["x0"] and w["x1"] <= x1 and y0 <= w["top"] and w["bottom"] <= y1]
    outside = [m["text"] for m in marks if not any(b[0] - 0.5 <= m["x0"] and m["x1"] <= b[2] + 0.5 and b[1] - 0.5 <= m["top"]
                                                    and m["bottom"] <= b[3] + 0.5 for b in cells)]
    log["checks"] = {"table found from ruling lines": True, "headings are real words": ok_words or f"no: {bad}",
                     "every row has the header's cell count": ok_cells, "every mark inside a cell": not outside or f"no: {outside}"}
    if not (ok_words and ok_cells and not outside):
        log["reason"] = "checks failed: " + "; ".join(f"{k2} -> {v}" for k2, v in log["checks"].items() if v is not True)
        return None
    # label column = the last column under the FIRST header cell (e.g. "Core Criteria" spanning 2 columns), or, if
    # that column has text in < 50% of the body rows, the first column of the next header cell ("Handbook Section").
    # Earlier columns are the category (carried down through vertically merged cells); later columns are values.
    ncol = len(header)
    filled = [sum(bool(_clean_cell(row[c])) for row in body) for c in range(ncol)]
    end0 = next((c for c in range(1, ncol) if header[c] is not None), ncol) - 1
    lab_c = end0 if filled[end0] >= 0.5 * len(body) else min(end0 + 1, ncol - 1)
    # the real-words check also covers every label / category cell (not only the header row)
    ok2, bad2 = _words_ok([_clean_cell(row[c]) for row in body for c in range(lab_c + 1) if row[c]])
    if not ok2:
        log["checks"]["headings are real words"] = f"no: {sorted(set(bad) | set(bad2))}"
        log["reason"] = f"checks failed: headings are real words -> no: {sorted(set(bad) | set(bad2))}"
        return None
    heads, cur = [], ""
    for c in range(ncol):
        cur = _clean_cell(header[c]) or cur
        heads.append(cur)
    carry = [""] * lab_c
    out = [" ".join(title)] if title else []
    for bi, row in enumerate(body):
        _carry(carry, [_clean_cell(row[c]) for c in range(lab_c)], table.rows[k + 1 + bi].cells[:lab_c])
        label = _clean_cell(row[lab_c]) or " ".join(carry[c] for c in range(lab_c) if carry[c])
        cat = " ".join(carry[c] for c in range(lab_c) if carry[c] and carry[c] != label)
        vals = [f"{heads[c]}: {_clean_cell(row[c])}." for c in range(lab_c + 1, ncol) if row[c] and _clean_cell(row[c])]
        if not label and not vals:
            continue
        out.append(label + (f" ({heads[0]}: {cat})" if cat else "") + (" — " + " ".join(vals) if vals else ""))
    return out


def process_table_page(page, doc, n):
    """(bbox, lines) for a TABLE_PAGES page: lines = the rewritten table, or [] when the table text is removed.
    None when no table is handled (kind unknown). Appends one record to TABLE_LOG."""
    kind = TABLE_PAGES[(doc, n)]
    log = {"doc_id": doc, "page": n, "kind": kind, "agreement": "n/a"}
    TABLE_LOG.append(log)
    if kind == "keep":  # reviewed by the user: the page text is extracted as usual (identical to attempt 9)
        log.update(status="KEPT (page text as in attempt 9)",
                   reason="user decision: the table failed the real-words check only because of 'IMpartners' (glued "
                          "in the PDF) and 'recognisability' (British spelling)")
        return None
    table = _pick_table(page, kind)
    if table is None:
        log.update(status="KEPT (page text unchanged)", reason="extract_table found no ruled table holding the rotated text/marks")
        return None
    log["bbox"] = [round(v, 1) for v in table.bbox]
    if kind == "remove":
        log.update(status="REMOVED", reason="meaning is in cell shading, which is not in the text layer")
        return table.bbox, []
    lines = _matrix_lines(page, table, log) if kind == "matrix" else _table_lines(page, table, log)
    title = _title_above(page, table.bbox[1])
    if lines is None:
        log.update(status="REMOVED", title=title)
        return table.bbox, []
    log.update(status="PASS (rewritten)", title=title, lines=lines)
    return table.bbox, lines


def html_main_text(html):
    soup = BeautifulSoup(html, "html.parser")
    for t in soup(DROP_TAGS):
        t.decompose()
    # FIX-7a: a candidate container is used only if it holds >= 30% of the body text (FHWA pages have an EMPTY
    # skip-link anchor <a id="content">, which was picked before and gave 0 characters)
    body = soup.body or soup
    n_body = len(body.get_text(strip=True)) or 1
    # v0.2: FHWA pages use id="content" / "contenttext" / "contentdiv" for the main container (93-99% of the text)
    cont = re.compile(r"^(main-?)?content(text|div)?$", re.I)
    cands = [soup.find("main"), soup.find("article"), *soup.find_all(id=cont), *soup.find_all(class_=cont)]
    main = next((c for c in cands if c is not None and len(c.get_text(strip=True)) >= 0.3 * n_body), body)
    for ol in main.find_all("ol"):
        start = int(ol.get("start", 1)) if str(ol.get("start", "1")).isdigit() else 1
        for k, li in enumerate(ol.find_all("li", recursive=False)):
            li.insert(0, f"{start + k}. ")
    for ul in main.find_all("ul"):
        for li in ul.find_all("li", recursive=False):
            li.insert(0, "- ")
    for tr in main.find_all("tr"):  # one DATA-table row = one line, cells joined with " | "
        cells = tr.find_all(["td", "th"], recursive=False)
        # FIX-8a: layout tables (old FHWA pages put the whole page in a table) are NOT flattened: a row is a data row
        # only if no cell holds block elements and every cell is short
        # v0.2: a cell may wrap its text in <p>/<div>/lists (TIM-PR-RES-2008 tables); only a nested table or a long
        # cell marks a layout row
        if not cells or any(c.find("table") or len(c.get_text(" ", strip=True)) > 400 for c in cells):
            continue
        tr.replace_with(soup.new_string("\n" + " | ".join(c.get_text(" ", strip=True) for c in cells) + "\n"))
    for h in main.find_all(re.compile(r"^h[1-6]$")):
        h.insert(0, "#" * int(h.name[1]) + " ")
    for br in main.find_all("br"):
        br.replace_with(soup.new_string("\n"))
    for el in main.find_all(["p", "li", "div", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "dt", "dd", "caption",
                             "blockquote", "table", "ul", "ol", "section", "td", "th", "tr"]):
        el.insert(0, "\n")  # block boundaries become line breaks; inline elements stay inside their line
        el.append("\n")
    text = main.get_text("")
    return "\n".join(re.sub(r"[ \t\xa0]+", " ", x).strip() for x in text.splitlines() if x.strip())


STRUCTURAL_LABEL_RE = re.compile(r"^(Articles?\s+\d+|(Standard|Guidance|Option|Support):?\s*$|CHAPTER\s+\d+[A-Z]?|"
                                  r"Section\s+\d+[A-Z]?\.\d+)")


def is_nav(line):
    """HTML navigation line: only "-"/"|" characters, or every "|"-separated item is a NAV_ITEMS entry
    ("<< Previous Page", "Next Page >>", "Previous | Table of Contents | Next", "US DOT Home | FHWA Home | ...")."""
    if NAV_ONLY_SYMBOLS.match(line) or NAV_PREFIX.match(line):
        return True
    items = [re.sub(r"\s+", " ", re.sub(r"[<>«»]", " ", t)).strip().lower() for t in line.split("|")]
    items = [t for t in items if t]
    return bool(items) and all(t in NAV_ITEMS for t in items)


def page_number_offset(pages):
    """PDF page numbers follow the page sequence: printed number = page index + a constant offset. Every edge line
    (first/last EDGE_LINES non-empty lines) matching PAGE_NUM_LINE gives a candidate number (for "8-12" or "2 / 84"
    style lines: the part that can follow the sequence, i.e. each number in the line); the offset found on the most
    pages wins. Returns (offset or None, pages matching, pages with text); None when it holds on < 50% of the pages
    with text (then no page-number line is removed)."""
    votes, n_text = Counter(), 0
    for p in pages:
        lines = [x.strip() for x in p["text"].splitlines() if x.strip()]
        if not lines:
            continue
        n_text += 1
        offs = set()
        for i, x in enumerate(lines):
            if (i < EDGE_LINES or i >= len(lines) - EDGE_LINES) and PAGE_NUM_LINE.match(x):
                offs |= {int(v) - p["page"] for v in re.findall(r"\d+", x)}
        votes.update(offs)
    if not votes or not n_text:
        return None, 0, n_text
    off, k = votes.most_common(1)[0]
    return (off if k >= SEQ_SHARE * n_text else None), k, n_text


def norm_title(s):
    """Title key: lower-case, a trailing "(...)" removed (e.g. "(Primer)"), only letters/digits and single spaces."""
    s = re.sub(r"\s*\([^)]*\)\s*$", "", s.strip().lower())
    return re.sub(r"\s+", " ", re.sub(r"[^\w]+", " ", s)).strip()


def edge_key(line):
    """Key for the odd/even running-header rule: norm_line plus every stand-alone roman numeral -> # (front-matter
    page numbers "ix", and "Part I/II/III" in footers such as "Page 6-18 Part II")."""
    return re.sub(r"\b[ivxlc]{1,6}\b", "#", norm_line(line))


def clean_pages(pages, kind, toc_log=None, foreign_titles=frozenset()):
    """Remove navigation, page-number and repeated header/footer lines; join hyphenated breaks. Returns a Counter
    of (rule, original line) -> times removed. Rules, in order:
      HTML  nav         is_nav(line)
            title       a "# " (h1) line already seen on an earlier page (the title is kept on its first page)
      PDF   page number PAGE_NUM_LINE among the first/last EDGE_LINES non-empty lines of a page AND one of its numbers
                        = page index + the document offset found by page_number_offset (sequence must hold on >= 50%
                        of the pages, else nothing is removed); every other number-only line (body, sign codes,
                        dimensions, table values) is kept
      both  repeated    a line (digits normalised to #) on > 50% of the pages, in HTML documents with >= 4 pages and
                        PDFs with >= 10 pages; never a line without letters (digit normalisation must not turn body
                        numbers into repeated lines) and never a STRUCTURAL_LABEL_RE line (Article N, Standard:/
                        Guidance:/Option:/Support:, CHAPTER 6O, Section 6O.01)."""
    removed = Counter()
    seen_titles = set()
    pn = page_number_offset(pages) if kind == "pdf" else (None, 0, 0)
    removed[("_page_number_detection", f"offset={pn[0]} matching pages {pn[1]}/{pn[2]}")] += 0
    for p in pages:
        lines = [x.rstrip() for x in p["text"].splitlines() if x.strip()]
        keep = []
        for i, x in enumerate(lines):
            s = x.strip()
            if FORM_TAIL.match(s):
                removed[("form tail", s)] += 1
                continue
            if kind == "html" and is_nav(s):
                removed[("nav", s)] += 1
                continue
            if kind == "html" and s.startswith("# ") and norm_title(s[2:]) in foreign_titles:
                removed[("foreign title", s)] += 1  # h1 = the title of a DIFFERENT manifest document (publisher error)
                continue
            if kind == "html" and s.startswith("# "):
                if s.lower() in seen_titles:
                    removed[("title", s)] += 1
                    continue
                seen_titles.add(s.lower())
            if (pn[0] is not None and (i < EDGE_LINES or i >= len(lines) - EDGE_LINES) and PAGE_NUM_LINE.match(s)
                    and p["page"] + pn[0] in {int(v) for v in re.findall(r"\d+", s)}):
                removed[("page number", s)] += 1
                continue
            keep.append(x)
        p["lines"] = keep
    # table of contents: only on a TOC page (>= TOC_PAGE_SHARE of its non-empty lines are TOC lines) are the TOC lines
    # and the contents heading removed; TOC-like lines on any other page (table rows) are kept
    for p in pages:
        lines = p["lines"]
        if lines and sum(bool(TOC_LINE.match(x.strip())) for x in lines) >= TOC_PAGE_SHARE * len(lines):
            keep = []
            for x in lines:
                s = x.strip()
                if TOC_LINE.match(s) or TOC_HEADING.match(s):
                    removed[("toc", s)] += 1
                    if toc_log is not None:
                        toc_log.append((p["page"], s))
                    continue
                keep.append(x)
            p["lines"] = keep
    n = len(pages)
    rep = set()
    if n >= MIN_PAGES_FOR_REPEAT[kind]:
        df = Counter()
        for p in pages:
            df.update({norm_line(x) for x in p["lines"]})
        rep = {k for k, c in df.items() if c / n > REPEAT_SHARE and len(k) < 200 and re.search(r"[^\W\d_]", k)}
    # PDF running headers/footers that alternate between odd and even pages: an EDGE line (first/last EDGE_LINES
    # non-empty lines) whose edge_key occurs on > 50% of the odd pages or > 50% of the even pages (same exceptions)
    rep_edge = set()
    if kind == "pdf" and n >= MIN_PAGES_FOR_REPEAT[kind]:
        dfo, dfe = Counter(), Counter()
        n_odd, n_even = sum(p["page"] % 2 == 1 for p in pages), sum(p["page"] % 2 == 0 for p in pages)
        for p in pages:
            ls = p["lines"]
            keys = {edge_key(x) for i, x in enumerate(ls) if i < EDGE_LINES or i >= len(ls) - EDGE_LINES}
            (dfo if p["page"] % 2 else dfe).update(keys)
        rep_edge = {k for k in set(dfo) | set(dfe) if (dfo[k] / max(n_odd, 1) > REPEAT_SHARE or
                    dfe[k] / max(n_even, 1) > REPEAT_SHARE) and len(k) < 200 and re.search(r"[^\W\d_#]", k)}
    for p in pages:
        keep = []
        ls = p.pop("lines")
        for i, x in enumerate(ls):
            if STRUCTURAL_LABEL_RE.match(x.strip()):
                keep.append(x)
                continue
            if norm_line(x) in rep:
                removed[("repeated", x.strip())] += 1
                continue
            if (i < EDGE_LINES or i >= len(ls) - EDGE_LINES) and edge_key(x) in rep_edge:
                removed[("running header odd/even", x.strip())] += 1
                continue
            keep.append(x)
        p["text"] = join_hyphens("\n".join(keep))
    return removed


def remove_list_pages(pages):
    """PDF contents / index pages (after clean_pages). Zone: the first or last LIST_ZONE share of the PDF pages.
    Anchor: a page whose first 5 non-empty lines include a line that is only LIST_ANCHOR (Contents, Table of
    Contents, Index, List of Figures/Tables/Exhibits). The anchor page is removed if >= LIST_SHARE of its non-empty
    lines are LIST_LINE lines; then the following pages are removed while they stay in the same zone and pass the
    same share; the first failing page stops it. A page whose first 5 lines hold an Appendix / References / Glossary
    / Definitions / Bibliography heading is never removed. Returns [(page, first two lines)]; removed pages get
    empty text."""
    n = len(pages)
    z = math.ceil(LIST_ZONE * n)
    zone = lambda pg: "front" if pg <= z else ("back" if pg > n - z else None)
    lines = {p["page"]: [x.strip() for x in p["text"].splitlines() if x.strip()] for p in pages}
    by = {p["page"]: p for p in pages}

    def listy(pg):
        ls = lines[pg]
        return bool(ls) and sum(bool(LIST_LINE.search(x)) for x in ls) >= LIST_SHARE * len(ls)

    def protected(pg):  # a heading, not a contents entry ("1.2 Definitions 11" ends with a page number)
        return any(LIST_PROTECT.match(x) and not LIST_LINE.search(x) for x in lines[pg][:5])

    out, done = [], set()
    for p in pages:
        pg = p["page"]
        if pg in done or zone(pg) is None or not any(LIST_ANCHOR.match(x) for x in lines[pg][:5]):
            continue
        if protected(pg) or not listy(pg):
            continue
        zn, cur = zone(pg), pg
        while cur in by and zone(cur) == zn and not protected(cur) and listy(cur):
            out.append((cur, lines[cur][:2]))
            done.add(cur)
            by[cur]["text"] = ""
            cur += 1
    return out


def select_pages(doc, pages, row=None):
    row = row or {}
    m = re.match(r"\s*(\d+)\s*-\s*(\d+)", row.get("pages_included", ""))
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        sel = [p for p in pages if a <= p["page"] <= b]
        return sel, f"pages_included {a}-{b} from the manifest (cell: {row['pages_included']!r})", sel
    if re.search(r"exclude Appendices B and C", row.get("known_issues", ""), re.I):
        app_b = re.compile(r"^\s*Appendix\s+B\b", re.I | re.M)
        hits = [p["page"] for p in pages if app_b.search(p["text"])]
        if not hits:
            sys.exit(f"ERROR: {doc}: no line starting 'Appendix B'; cannot apply the appendix rule")
        cut = hits[-1]
        sel = []
        for p in pages:
            if p["page"] < cut:
                sel.append(p)
            elif p["page"] == cut:
                pre = p["text"][:app_b.search(p["text"]).start()]
                if pre.strip():
                    sel.append({**p, "text": pre})
        return sel, (f"known_issues 'exclude Appendices B and C': cut at the last line starting 'Appendix B' "
                     f"(p{cut}; other matches {hits[:-1]} = table of contents) to the end of the document"), sel
    if doc == "MUTCD-11-6O":
        start = next((p["page"] for p in pages if MUTCD_START.search(p["text"])), None)
        if start is None:
            return pages, "MUTCD rule: no 'CHAPTER 6O' heading found -> NO pages included", []
        end = next((p["page"] for p in pages if p["page"] > start and MUTCD_END.search(p["text"])), None)
        sel = []
        for p in pages:  # FIX-7b: cut at the heading lines, not at page borders
            if p["page"] < start or (end and p["page"] > end):
                continue
            t = p["text"]
            if p["page"] == start:
                t = t[MUTCD_START.search(t).start():]
            if end and p["page"] == end:
                t = t[:MUTCD_END.search(t).start()]
            if t.strip():
                sel.append({**p, "text": t})
        return sel, (f"Chapter 6O only: from the line starting 'CHAPTER 6O' (p{start}) up to the line starting "
                     f"'CHAPTER 6P' ({'p' + str(end) if end else 'end of PDF'}); text before/after those lines on "
                     f"the boundary pages is cut"), sel
    if doc == "TSM-CH8-2026":
        sel = [p for p in pages if len(TSM_INCIDENT_RE.findall(p["text"])) >= TSM_MIN_HITS]
        return sel, (f"incident sections only: pages with >= {TSM_MIN_HITS} matches of {TSM_INCIDENT_RE.pattern}"), sel
    return pages, "all pages", pages


def ranges(nums):
    out, s, prev = [], None, None
    for x in nums:
        if s is None:
            s = prev = x
        elif x == prev + 1:
            prev = x
        else:
            out.append(f"{s}-{prev}" if s != prev else f"{s}")
            s = prev = x
    if s is not None:
        out.append(f"{s}-{prev}" if s != prev else f"{s}")
    return ",".join(out)


def qc_notes(t):
    notes = []
    if not t.strip():
        notes.append("EMPTY")
    elif len(t) < 200:
        notes.append("short (<200 chars)")
    if re.search(r"\b\w{25,}\b", t):
        notes.append("very long word (joined text?)")
    if re.search(r"(\b\w\b ){6,}", t):
        notes.append("spaced-out letters")
    return ", ".join(notes) or "ok (automatic)"


def source_files(doc):
    """(kind, files) for one document: the download.json files when the download succeeded, else the single PDF
    placed manually in the folder."""
    folder = RAW / doc
    rec = json.loads((folder / "download.json").read_text(encoding="utf-8")) if (folder / "download.json").exists() else None
    if rec and rec.get("kind") in ("pdf", "pdf_via_landing", "html"):
        pdfs = [f for f in rec["files"] if f.endswith(".pdf")]
        return ("pdf", pdfs[:1]) if pdfs else ("html", rec["files"])
    listed = set(rec["files"]) if rec else set()
    manual = sorted(f.name for f in folder.glob("*.pdf") if f.name not in listed)
    if len(manual) != 1:
        sys.exit(f"ERROR: {doc}: expected exactly one manually placed PDF in {folder}, found {manual}")
    return "pdf", manual


def main():
    global MANIFEST, TEXT, REPORT, SUMMARY, REMOVED
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--docs", default="", help="comma-separated doc_ids (default: every include row)")
    ap.add_argument("--out-dir", default=str(TEXT))
    ap.add_argument("--report", default=str(REPORT))
    ap.add_argument("--summary", default=str(SUMMARY))
    ap.add_argument("--removed", default=str(REMOVED), help="every removed line, per document and rule")
    a = ap.parse_args()
    MANIFEST, TEXT = Path(a.manifest).resolve(), Path(a.out_dir).resolve()
    REPORT, SUMMARY, REMOVED = Path(a.report).resolve(), Path(a.summary).resolve(), Path(a.removed).resolve()
    for out in (REPORT, SUMMARY, REMOVED, TOC_OUT, LIST_OUT, TABLE_REVIEW, TABLE_PNG):
        if out.exists():
            sys.exit(f"ERROR: {out} exists; refusing to overwrite")
    if not MANIFEST.exists():
        sys.exit(f"ERROR: {MANIFEST} missing (run scripts/corpus_download.py first)")
    if not VOCAB_LIBRARY.exists():
        sys.exit(f"ERROR: {VOCAB_LIBRARY} missing (vocabulary for the table checks)")
    global TABLE_VOCAB
    TABLE_VOCAB = table_vocab(VOCAB_LIBRARY)
    TEXT.mkdir(parents=True, exist_ok=True)
    raw_rows = list(csv.reader(open(MANIFEST, encoding="utf-8", newline="")))
    bad = [(r[0] if r else "", len(r)) for r in raw_rows[1:] if len(r) != len(raw_rows[0])]
    if bad:
        sys.exit(f"ERROR: {MANIFEST.name}: rows whose number of values differs from the header: {bad}")
    all_rows = [dict(zip(raw_rows[0], r)) for r in raw_rows[1:]]
    if a.docs:
        want = a.docs.split(",")
        rows = [r for r in all_rows if r["doc_id"] in want and r.get("inclusion_decision", "").strip() == "include"]
        missing = sorted(set(want) - {r["doc_id"] for r in rows})
        if missing:
            sys.exit(f"ERROR: --docs not found as include rows: {missing}")
    else:
        rows = [r for r in all_rows if r.get("inclusion_decision", "").strip() == "include"]
    existing = [r["doc_id"] for r in rows if (TEXT / f"{r['doc_id']}.jsonl").exists()]
    if existing:
        sys.exit(f"ERROR: {TEXT} already has {existing[:5]}...; refusing to overwrite")
    rng = np.random.default_rng(0)
    summary, L, removed_all, toc_all, list_all = {}, [], {}, {}, {}
    titles = {r["doc_id"]: norm_title(r.get("title", "")) for r in all_rows}
    for r in rows:
        doc = r["doc_id"]
        kind, files = source_files(doc)
        if kind == "pdf":
            pages = pdf_pages(RAW / doc / files[0], doc)
            src = [files[0]] * len(pages)
        else:
            pages, src = [], []
            for i, f in enumerate(files, start=1):
                pages.append({"page": i, "text": html_main_text((RAW / doc / f).read_bytes()), "has_text_layer": True})
                src.append(f)
            kind = "html"
        for p, s in zip(pages, src):
            p["source_file"] = s
        no_text = [p["page"] for p in pages if not p["has_text_layer"]]
        scanned = len(no_text) > 0.5 * len(pages)
        toc_all[doc] = []
        foreign = frozenset(t for d2, t in titles.items() if d2 != doc and t and t != titles.get(doc))
        removed = clean_pages(pages, kind, toc_all[doc], foreign)
        removed_all[doc] = removed
        list_all[doc] = remove_list_pages(pages) if kind == "pdf" else []
        sel, rule, _ = select_pages(doc, pages, r)
        sel = [p for p in sel if p["text"].strip()]
        with open(TEXT / f"{doc}.jsonl", "w", encoding="utf-8") as f:
            for p in sel:
                f.write(json.dumps({"doc_id": doc, "page": p["page"], "text": p["text"], "n_chars": len(p["text"]),
                                    "source_file": p["source_file"]}, ensure_ascii=False) + "\n")
        qc_pages = sorted(rng.choice(len(sel), size=min(3, len(sel)), replace=False).tolist()) if sel else []
        summary[doc] = {"kind": kind, "source_file": src[0] if src else None, "pages_total": len(pages), "pages_included": ranges([p["page"] for p in sel]),
                        "n_pages_included": len(sel), "rule": rule, "pages_without_text_layer": ranges(no_text),
                        "scanned_flag": scanned, "chars": sum(len(p["text"]) for p in sel),
                        "page_numbers": next((x for (r2, x) in removed if r2 == "_page_number_detection"), "html: n/a"),
                        "lines_removed": {rule: sum(n for (r2, _), n in removed.items() if r2 == rule)
                                          for rule in ("nav", "form tail", "title", "foreign title", "page number", "toc", "repeated",
                                                       "running header odd/even")},
                        "toc_pages": sorted({pg for pg, _ in toc_all[doc]}),
                        "list_pages_removed": [pg for pg, _ in list_all[doc]],
                        "rotated_chars_dropped": sum(p.get("rotated_chars_dropped", 0) for p in pages),
                        "top_removed": [f"{r2}: {x}" for (r2, x), _ in removed.most_common(3)],
                        "qc": [{"page": sel[i]["page"], "notes": qc_notes(sel[i]["text"]),
                                "excerpt": re.sub(r"\s+", " ", sel[i]["text"][:300])} for i in qc_pages]}
        print(f"{doc}: {kind} {len(sel)}/{len(pages)} pages, {summary[doc]['chars']:,} chars", flush=True)
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    L += [f"TEXT EXTRACTION REPORT (corpus v0.2) - {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
          f"pdfplumber {version('pdfplumber')}, pdfminer.six {version('pdfminer.six')}, beautifulsoup4 "
          f"{version('beautifulsoup4')}; input {MANIFEST.relative_to(REPO)} ({len(rows)} include documents)",
          f"rules: see clean_pages; repeated line = on > {REPEAT_SHARE:.0%} of pages (HTML >= "
          f"{MIN_PAGES_FOR_REPEAT['html']} pages, PDF >= {MIN_PAGES_FOR_REPEAT['pdf']} pages); PDF page numbers only "
          f"among the first/last {EDGE_LINES} lines; no OCR; QC pages: numpy default_rng(0), 3 per document",
          f"every removed line: {REMOVED.relative_to(REPO)}",
          f"documents flagged scanned: {[d for d, s in summary.items() if s['scanned_flag']] or 'none'}",
          f"total included pages {sum(s['n_pages_included'] for s in summary.values()):,}; total characters "
          f"{sum(s['chars'] for s in summary.values()):,}", ""]
    for d, s in summary.items():
        L.append(f"{d}  [{s['kind']}] pages {s['n_pages_included']}/{s['pages_total']} included ({s['pages_included']})"
                 f"; {s['chars']:,} chars; rule: {s['rule']}")
        L.append(f"    without text layer: {s['pages_without_text_layer'] or 'none'}; scanned flag: {s['scanned_flag']};"
                 f" page numbers: {s['page_numbers']}; lines removed: {s['lines_removed']} (e.g. {s['top_removed']})")
        for q in s["qc"]:
            L.append(f"    QC p{q['page']}: {q['notes']} | {q['excerpt'][:300]}")
        L.append("")
    L.append("The QC excerpts were checked automatically only (notes above); a person must read them.")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    R = [f"Lines removed by clean_pages per document (rule, times removed, line). Counted over ALL pages of the source, "
         f"before page selection. {MANIFEST.relative_to(REPO)}", ""]
    for d, rem in removed_all.items():
        R.append(f"== {d}: {sum(rem.values())} removals, {len(rem)} distinct lines")
        R += [f"   {r2:<12} {n:>5} x {x!r}" for (r2, x), n in sorted(rem.items(), key=lambda t: (t[0][0], -t[1]))]
        R.append("")
    REMOVED.write_text("\n".join(R) + "\n", encoding="utf-8")
    T = [f"Table-of-contents lines removed per document (TOC pages = pages where >= {TOC_PAGE_SHARE:.0%} of the non-empty "
         f"lines are TOC lines; only there are TOC lines and the contents heading removed). Format: page | line", ""]
    for d, lst in toc_all.items():
        T.append(f"== {d}: TOC pages {sorted({pg for pg, _ in lst}) or 'none'}; {len(lst)} lines removed")
        T += [f"   p{pg:<4} {x!r}" for pg, x in lst]
        T.append("")
    TOC_OUT.write_text("\n".join(T) + "\n", encoding="utf-8")
    Q = [f"Contents / index pages removed (remove_list_pages: PDF, first/last {LIST_ZONE:.0%} of the pages, anchor heading in "
         f"the first 5 lines, >= {LIST_SHARE:.0%} list lines, continued while the next page passes). Rotated (non-upright) "
         f"characters dropped per document are also listed. Format: page | first two lines", ""]
    for d in list_all:
        Q.append(f"== {d}: pages removed {[pg for pg, _ in list_all[d]] or 'none'}; rotated characters dropped "
                 f"{summary[d]['rotated_chars_dropped']}")
        Q += [f"   p{pg:<4} {first2!r}" for pg, first2 in list_all[d]]
        Q.append("")
    LIST_OUT.write_text("\n".join(Q) + "\n", encoding="utf-8")
    write_table_review()
    print("\n".join(L[:5]))


def write_table_review():
    """results/corpus/v02/rotated_tables_review_v02.md + a 150 dpi PNG of every processed table page."""
    if not TABLE_LOG:
        return
    TABLE_PNG.mkdir(parents=True)
    R = ["# Rotated-heading tables - review (corpus v0.2)", "",
         f"Vocabulary for the real-words check: {len(TABLE_VOCAB):,} words from `{VOCAB_LIBRARY.relative_to(REPO)}` "
         "without the chunks that overlap a table page. extract_table text setting: char_dir_rotated=\"btt\" "
         "(\"ttb\" was not needed); cells holding rotated chars are re-read with rotated_lines.", "",
         "| doc_id | page | kind | status | method agreement | reason |", "|---|---|---|---|---|---|"]
    for g in TABLE_LOG:
        R.append(f"| {g['doc_id']} | {g['page']} | {g['kind']} | {g['status']} | {g.get('agreement', 'n/a')} | "
                 f"{g.get('reason', '')} |")
    for g in TABLE_LOG:
        png = TABLE_PNG / f"{g['doc_id']}_p{g['page']}.png"
        kind, files = source_files(g["doc_id"])
        with pdfplumber.open(RAW / g["doc_id"] / files[0]) as pdf:
            pdf.pages[g["page"] - 1].to_image(resolution=150).save(png)
        R += ["", f"## {g['doc_id']} p{g['page']} - {g['status']}", "",
              f"- kind: {g['kind']}; table bbox: {g.get('bbox')}; page image: `{png.relative_to(REPO).as_posix()}`",
              f"- method agreement: {g.get('agreement', 'n/a')}"]
        if g.get("reason"):
            R.append(f"- reason: {g['reason']}")
        for d in g.get("diff", []):
            R.append(f"  - differing row: {d}")
        if "category_check" in g:
            cc = g["category_check"]
            R.append(f"- categories (used: ruled cells): {cc if isinstance(cc, str) else 'prototype differs on ' + str(len(cc)) + ' rows (ruled cells used)'}")
            if not isinstance(cc, str):
                R += [f"  - {x}" for x in cc]
        if "checks" in g:
            R += [f"- check: {k} -> {'PASS' if v is True else v}" for k, v in g["checks"].items()]
        if g.get("title"):
            R.append(f"- title line: {g['title']}")
        if g.get("lines"):
            R += ["", "```text", *g["lines"], "```"]
    TABLE_REVIEW.write_text("\n".join(R) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

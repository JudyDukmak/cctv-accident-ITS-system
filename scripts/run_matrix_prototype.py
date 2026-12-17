"""PROTOTYPE run (Phase 1): rebuild matrix tables (rotated column headings, X marks) on chosen PDF pages with
corpus_extract_text.reconstruct_matrix_table. Nothing in the library, database or manifest is changed.

Per page it writes to results/corpus/v02/matrix_prototype/ (refuses to overwrite):
  <doc>_p<page>.png   page render, 150 dpi
  <doc>_p<page>.txt   reconstructed table text
and one checks file matrix_prototype_checks.txt:
  - every heading word (letters only, lower-case) occurs in the corpus v0.2 library text (corpus vocabulary; there
    is no system dictionary on this machine), and no heading word is a reversed corpus word;
  - per row: number of X marks found = number of headings listed; and no mark left unassigned.

  .venv-event-service\\Scripts\\python.exe scripts\\run_matrix_prototype.py TMC-OPS-HB 113 118
"""
import json
import re
import sys
from pathlib import Path

import pdfplumber

sys.path.insert(0, str(Path(__file__).resolve().parent))
import corpus_extract_text as X  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "corpus" / "v02" / "matrix_prototype"
LIB = REPO / "corpus" / "chunks" / "library_v0.2.jsonl"


def main():
    doc, pages = sys.argv[1], [int(p) for p in sys.argv[2:]]
    OUT.mkdir(parents=True, exist_ok=True)
    targets = [OUT / f"{doc}_p{n}.{e}" for n in pages for e in ("png", "txt")] + [OUT / "matrix_prototype_checks.txt"]
    for t in targets:
        if t.exists():
            sys.exit(f"ERROR: {t} exists; refusing to overwrite")
    vocab = set()
    for line in LIB.open(encoding="utf-8"):
        vocab.update(w.lower() for w in re.findall(r"[A-Za-z]+", json.loads(line)["text"]))
    rec = json.loads((X.RAW / doc / "download.json").read_text(encoding="utf-8"))
    C = [f"Matrix-table prototype checks - {doc}, pages {pages}",
         f"corpus vocabulary: {len(vocab):,} distinct words from {LIB.relative_to(REPO)}", ""]
    ok_all = True
    with pdfplumber.open(X.RAW / doc / rec["files"][0]) as pdf:
        for n in pages:
            pg = pdf.pages[n - 1]
            pg.to_image(resolution=150).save(OUT / f"{doc}_p{n}.png")
            r = X.reconstruct_matrix_table(pg)
            if r is None:
                C.append(f"== p{n}: no matrix table found")
                ok_all = False
                continue
            (OUT / f"{doc}_p{n}.txt").write_text(r["text"] + "\n", encoding="utf-8")
            C.append(f"== p{n}: {len(r['headings'])} headings, {len(r['rows'])} rows, {r['n_marks']} marks, "
                     f"side heading {r['side_heading']}")
            for h in r["headings"] + r["side_heading"] + sorted({x["category"] for x in r["rows"]}):
                ws = [w.lower() for w in re.findall(r"[A-Za-z]+", h)]
                bad = [w for w in ws if w not in vocab]
                rev = [w for w in ws if len(w) > 3 and w[::-1] in vocab and w not in vocab]
                ok = not bad and not rev
                ok_all &= ok
                C.append(f"  heading words {'PASS' if ok else 'FAIL'}: {h!r}" + (f" not in corpus: {bad}" if bad else "")
                         + (f" reversed words: {rev}" if rev else ""))
            for row in r["rows"]:
                ok = row["n_marks"] == len(row["marks"])
                ok_all &= ok
                C.append(f"  row marks {'PASS' if ok else 'FAIL'}: {row['n_marks']} X = {len(row['marks'])} headings "
                         f"| {row['label']}")
            ok = not r["unassigned_marks"]
            ok_all &= ok
            C.append(f"  unassigned marks {'PASS' if ok else 'FAIL'}: {r['unassigned_marks']}")
            C.append("")
    C.append(f"ALL CHECKS {'PASS' if ok_all else 'FAIL'}")
    (OUT / "matrix_prototype_checks.txt").write_text("\n".join(C) + "\n", encoding="utf-8")
    print("\n".join(C))


if __name__ == "__main__":
    main()

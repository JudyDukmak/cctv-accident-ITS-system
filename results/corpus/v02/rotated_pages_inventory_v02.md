# Rotated-text pages in the library (corpus v0.2, attempt 9)

Read-only inventory for the matrix-table prototype (Phase 1). Pages = pages in `corpus/text/v0.2/*.jsonl` with
text; HTML documents have no rotated text. Counts are non-upright pdfplumber chars on the page.

How the class was set:
- **automatic features** (columns `lines`, `aligned`, `marks`): `rotated_lines` groups the rotated chars into lines;
  `aligned` = lines whose bottom edge is on the most common bottom (±3 pt), i.e. column headings; `marks` = upright
  X / check / O marks below that edge inside a heading's x range;
- **matrix table** = aligned ≥ 3 and marks ≥ 3. Every other page was classed by looking at its page render.
- `prototype` = `reconstruct_matrix_table` returns a table (run after the p121 fix).

| doc_id | page | rotated chars | lines | aligned | marks | class | prototype | note |
|---|---|---|---|---|---|---|---|---|
| CEDR-TIM-2011 | 33 | 125 | 10 | 9 | 0 | other table | no | TIM grid (Fig. 10): rotated phase headings; cells are shaded, no marks - meaning is in the shading |
| EUEIP-RH-2021 | 221 | 22 | 2 | 1 | 0 | figure label | no | interface diagram labels |
| EUEIP-RH-2021 | 228 | 20 | 1 | 1 | 0 | other table | no | Level-of-service table; rotated row-group label 'INFORMATION QUALITY' |
| ICS-GUIDE-2006 | 10 | 25 | 2 | 1 | 0 | figure label | no | axis label of a figure |
| ICS-GUIDE-2006 | 11 | 4 | 1 | 1 | 0 | figure label | no | photo credit |
| ICS-GUIDE-2006 | 24 | 4 | 1 | 1 | 0 | figure label | no | photo credit |
| ICS-GUIDE-2006 | 37 | 39 | 6 | 1 | 0 | figure label | no | Exhibit 4-1 diagram: Strategic / Tactical / Support Level |
| ICS-GUIDE-2006 | 46 | 56 | 3 | 1 | 0 | figure label | no | photo credits |
| ICS-GUIDE-2006 | 48 | 56 | 3 | 1 | 0 | figure label | no | photo credits |
| ICS-GUIDE-2006 | 50 | 34 | 2 | 1 | 0 | figure label | no | flowchart side label; glyphs have no Unicode mapping |
| ICS-GUIDE-2006 | 55 | 37 | 1 | 1 | 0 | figure label | no | flowchart side label; glyphs have no Unicode mapping |
| SEC-CRASH-2023 | 56 | 17 | 6 | 1 | 0 | figure label | no | letters inside crash-scene photographs |
| TMC-OPS-HB | 23 | 90 | 9 | 2 | 0 | other table | no | Table 1-1: rotated category labels for row groups; no marks |
| TMC-OPS-HB | 24 | 173 | 17 | 3 | 0 | other table | no | Table 1-1 (continued): rotated category labels for row groups; no marks |
| TMC-OPS-HB | 100 | 217 | 12 | 11 | 18 | matrix table | yes | X marks; rotated life-cycle / resource column headings |
| TMC-OPS-HB | 103 | 226 | 13 | 11 | 16 | matrix table | yes | X marks; rotated life-cycle / resource column headings |
| TMC-OPS-HB | 113 | 267 | 15 | 11 | 26 | matrix table | yes | X marks; rotated life-cycle / resource column headings |
| TMC-OPS-HB | 118 | 278 | 15 | 11 | 26 | matrix table | yes | X marks; rotated life-cycle / resource column headings |
| TMC-OPS-HB | 121 | 254 | 15 | 12 | 19 | matrix table | yes | X marks; rotated life-cycle / resource column headings |
| TMC-OPS-HB | 122 | 230 | 14 | 11 | 12 | matrix table | yes | X marks; rotated life-cycle / resource column headings |
| TMC-OPS-HB | 123 | 223 | 13 | 11 | 13 | matrix table | yes | X marks; rotated life-cycle / resource column headings |
| TMC-OPS-HB | 125 | 247 | 15 | 11 | 14 | matrix table | yes | X marks; rotated life-cycle / resource column headings |
| TMC-OPS-HB | 128 | 221 | 13 | 11 | 8 | matrix table | yes | X marks; rotated life-cycle / resource column headings |
| TMC-OPS-HB | 142 | 3 | 1 | 1 | 0 | figure label | no | flowchart branch label 'YES' |
| TMC-OPS-HB | 195 | 295 | 18 | 11 | 59 | matrix table | yes | X marks; rotated life-cycle / resource column headings |
| TMC-OPS-HB | 196 | 329 | 21 | 11 | 57 | matrix table | yes | X marks; rotated life-cycle / resource column headings |
| TMC-OPS-HB | 197 | 260 | 17 | 11 | 35 | matrix table | yes | X marks; rotated life-cycle / resource column headings |
| TSM-CH8-2026 | 381 | 19 | 4 | 4 | 0 | figure label | no | drawing dimension labels (Datum, 50m, 100m) |

## Summary

| class | pages | rotated chars |
|---|---|---|
| matrix table | 12 | 3,047 |
| other table | 4 | 408 |
| figure label | 12 | 316 |
| **total** | **28** | **3,771** |

Documents with rotated text on library pages: {'CEDR-TIM-2011': 1, 'EUEIP-RH-2021': 2, 'ICS-GUIDE-2006': 8, 'SEC-CRASH-2023': 1, 'TMC-OPS-HB': 15, 'TSM-CH8-2026': 1}.

Notes:
- All matrix tables are in TMC-OPS-HB (pp. 100-128 and 195-197; the rotated headings are the systems-engineering phases and personnel resources).
  The prototype rebuilds all 12 after the p121 fix (every X assigned to one column and one row).
- Not in this list because the page has no rotated text: EUEIP-RH-2021 p229 has two mark rows 'O O O O O'
  (a matrix with upright headings). The new chunker heading rule stops them being headings; the table itself is
  not rebuilt by the prototype.
- CEDR-TIM-2011 p33: the grid's meaning is in cell shading, which text extraction cannot recover.

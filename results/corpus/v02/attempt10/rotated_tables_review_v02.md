# Rotated-heading tables - review (corpus v0.2)

Vocabulary for the real-words check: 12,542 words from `corpus\chunks\v0.2_attempt9\library_v0.2.jsonl` without the chunks that overlap a table page. extract_table text setting: char_dir_rotated="btt" ("ttb" was not needed); cells holding rotated chars are re-read with rotated_lines.

| doc_id | page | kind | status | method agreement | reason |
|---|---|---|---|---|---|
| CEDR-TIM-2011 | 33 | remove | REMOVED | n/a | meaning is in cell shading, which is not in the text layer |
| TMC-OPS-HB | 23 | table | PASS (rewritten) | n/a |  |
| TMC-OPS-HB | 24 | table | PASS (rewritten) | n/a |  |
| TMC-OPS-HB | 100 | matrix | PASS (rewritten) | agree on every row |  |
| TMC-OPS-HB | 103 | matrix | PASS (rewritten) | agree on every row |  |
| TMC-OPS-HB | 113 | matrix | PASS (rewritten) | agree on every row |  |
| TMC-OPS-HB | 118 | matrix | PASS (rewritten) | agree on every row |  |
| TMC-OPS-HB | 121 | matrix | PASS (rewritten) | agree on every row |  |
| TMC-OPS-HB | 122 | matrix | PASS (rewritten) | agree on every row |  |
| TMC-OPS-HB | 123 | matrix | PASS (rewritten) | agree on every row |  |
| TMC-OPS-HB | 125 | matrix | PASS (rewritten) | agree on every row |  |
| TMC-OPS-HB | 128 | matrix | PASS (rewritten) | agree on every row |  |
| TMC-OPS-HB | 195 | matrix | PASS (rewritten) | agree on every row |  |
| TMC-OPS-HB | 196 | matrix | PASS (rewritten) | agree on every row |  |
| TMC-OPS-HB | 197 | matrix | PASS (rewritten) | agree on every row |  |
| EUEIP-RH-2021 | 228 | table | REMOVED | n/a | checks failed: headings are real words -> no: ['IMpartners', 'recognisability'] |
| EUEIP-RH-2021 | 229 | table | REMOVED | n/a | checks failed: headings are real words -> no: ['ELAY', 'EQUENCY', 'ONTENT', 'avigation', 'cognizality', 'ene', 'etection', 'fety', 'inforation', 'iteria', 'mes', 'otection', 'rom', 'rvice', 'uality'] |

## CEDR-TIM-2011 p33 - REMOVED

- kind: remove; table bbox: [83.9, 197.9, 585.7, 535.9]; page image: `results/corpus/v02/rotated_tables/CEDR-TIM-2011_p33.png`
- method agreement: n/a
- reason: meaning is in cell shading, which is not in the text layer

## TMC-OPS-HB p23 - PASS (rewritten)

- kind: table; table bbox: [120.8, 217.3, 419.1, 562.7]; page image: `results/corpus/v02/rotated_tables/TMC-OPS-HB_p23.png`
- method agreement: n/a
- check: table found from ruling lines -> PASS
- check: headings are real words -> PASS
- check: every row has the header's cell count -> PASS
- check: every mark inside a cell -> PASS
- title line: Table 1-1 Range of Content for a TMC Operations Manual

```text
5.2.1. Area of coverage (Category: Inventory)
5.2.2. Functions (Category: Inventory)
5.2.3. Services Provided (Category: Inventory)
5.2.4. Field Located Traffic Control Devices (Category: Inventory)
5.2.5. Highway Construction Plans (Category: Inventory)
5.2.6. TMC Components (Category: Inventory)
5.2.7. Stakeholders (Category: Inventory)
5.3.1. Emergency and Other Contact Numbers (Category: Daily Operations)
5.3.2. TMC Emergency Plan (Category: Daily Operations)
5.3.3. General Policies (Category: Daily Operations)
5.3.4. General System Operation (Category: Daily Operations)
5.4.1. Goals of the Traffic Management System (Category: Freeway System Operational Concepts)
5.4.2. Interagency and Interjurisdictional Coordination (Category: Freeway System Operational Concepts)
5.4.3. Malfunction Response (Category: Freeway System Operational Concepts)
5.4.4. Traffic Monitoring (Category: Freeway System Operational Concepts)
5.4.5. Traffic Response (Category: Freeway System Operational Concepts)
5.4.6. Field Devices – Freeway Systems (Category: Freeway System Operational Concepts)
5.5.1. System Start-Up Procedures (Category: Freeway System Operational Procedures)
5.5.2. System Shut Down Procedures (Category: Freeway System Operational Procedures)
5.5.3. Operator Interface (Category: Freeway System Operational Procedures)
5.5.4. Incident Management Procedures (Category: Freeway System Operational Procedures)
```

## TMC-OPS-HB p24 - PASS (rewritten)

- kind: table; table bbox: [192.8, 108.7, 491.1, 652.4]; page image: `results/corpus/v02/rotated_tables/TMC-OPS-HB_p24.png`
- method agreement: n/a
- check: table found from ruling lines -> PASS
- check: headings are real words -> PASS
- check: every row has the header's cell count -> PASS
- check: every mark inside a cell -> PASS
- title line: Table 1-1 Range of Content for a TMC Operations Manual (Cont.)

```text
5.6.1. Goals of the Traffic Signal Management System (Category: Traffic Management System Operational Concepts)
5.6.2. Interagency and Interjurisdictional Coordination (Category: Traffic Management System Operational Concepts)
5.6.3. Control Area (Category: Traffic Management System Operational Concepts)
5.6.4. Traffic Signal Operations (Category: Traffic Management System Operational Concepts)
5.6.5. Agency Responsibilities in Developing Signal Timing (Category: Traffic Management System Operational Concepts)
5.6.6. Field Devices Traffic Signal Systems (Category: Traffic Management System Operational Concepts)
5.7.1. System Start-Up Procedures (Category: Traffic Management System Operational Procedures)
5.7.2. System Shut Down Procedures (Category: Traffic Management System Operational Procedures)
5.7.3. Operator Interface (Category: Traffic Management System Operational Procedures)
5.7.4. Incident Management Procedures (Category: Traffic Management System Operational Procedures)
5.8.1. Routine Maintenance (Category: TMC Maintenance Procedures)
5.8.2. Preventative Maintenance (Category: TMC Maintenance Procedures)
5.8.3. Spare/Back-up Equipment (Category: TMC Maintenance Procedures)
5.8.4. Emergency (Category: TMC Maintenance Procedures)
5.8.5. Agency Maintenance (Category: TMC Maintenance Procedures)
5.8.6. Contract Maintenance (Category: TMC Maintenance Procedures)
5.9.1. Incidents and Events (Category: System Operation Logs)
5.9.2. Operations (Category: System Operation Logs)
5.9.3. Maintenance (Category: System Operation Logs)
5.9.4. Citizen Requests (Category: System Operation Logs)
5.10. System Reports
5.11. Traffic Data Collection and Storage
5.12. Risk Management
5.13. System Documentation
5.14.1. Service Providers and Stakeholders (Category: Other Organizations Context)
5.14.2. Agreements, Contracts, and Memoranda of Understanding (Category: Other Organizations Context)
5.14.3. Advisory Functions of Other Related Organizations (Category: Other Organizations Context)
5.15.1. Potential Agencies in TMC (Category: Other Organizations In the TMC)
5.15.2. Operating Agreements (Category: Other Organizations In the TMC)
5.15.3. Roles and Responsibilities (Category: Other Organizations In the TMC)
5.16.2. Performance Measures (Category: Performance)
5.16.4. Other Aspects of Performance Measurement (Category: Performance)
```

## TMC-OPS-HB p100 - PASS (rewritten)

- kind: matrix; table bbox: [91.4, 169.9, 523.4, 476.2]; page image: `results/corpus/v02/rotated_tables/TMC-OPS-HB_p100.png`
- method agreement: agree on every row
- categories (used: ruled cells): prototype = ruled cells
- title line: Table 5-1 Summary of Systems Life Cycle Timing and Resources for “Inventory” Content of a TMC Operations Manual

```text
Table columns: Phase in Systems Engineering Process: Concept of Operations & Requirements; Design; Implementation & Integration; Testing & Verification; Operations. Personnel Resources: Planning & Change Agent Roles; Cross-Cutting Roles; Design, Procurement, & Operations Roles.
5.2.1. Area of coverage (Category: Inventory) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles.
5.2.2. Functions (Category: Inventory) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles.
5.2.3. Services Provided (Category: Inventory) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles.
5.2.4. Field Located Traffic Control Devices (Category: Inventory) — Phase in Systems Engineering Process: Concept of Operations & Requirements; Design; Operations. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.2.5. Highway Construction Plans (Category: Inventory) — Phase in Systems Engineering Process: Implementation & Integration. Personnel Resources: Design, Procurement, & Operations Roles.
5.2.6. TMC Components (Category: Inventory) — Phase in Systems Engineering Process: Concept of Operations & Requirements; Design. Personnel Resources: Design, Procurement, & Operations Roles.
5.2.7. Stakeholders (Category: Inventory) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles.
```

## TMC-OPS-HB p103 - PASS (rewritten)

- kind: matrix; table bbox: [117.0, 345.7, 558.0, 591.4]; page image: `results/corpus/v02/rotated_tables/TMC-OPS-HB_p103.png`
- method agreement: agree on every row
- categories (used: ruled cells): prototype = ruled cells
- title line: Table 5-2 Summary of Systems Life Cycle Timing and Resources for Daily Operations Content of a TMC Operations Manual

```text
Table columns: Phase in Systems Engineering Process: Concept of Operations & Requirements; Design; Implementation & Integration; Testing & Verification; Operations. Personnel Resources: Planning & Change Agent Roles; Cross-Cutting Roles; Design, Procurement, & Operations Roles.
5.3.1. Emergency and Other Contact Numbers (Category: Daily Operations) — Phase in Systems Engineering Process: Concept of Operations & Requirements; Operations. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.3.2. TMC Emergency Plan (Category: Daily Operations) — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Design, Procurement, & Operations Roles.
5.3.3. General Policies (Category: Daily Operations) — Phase in Systems Engineering Process: Concept of Operations & Requirements; Implementation & Integration. Personnel Resources: Cross-Cutting Roles; Design, Procurement, & Operations Roles.
5.3.4. General System Operation (Category: Daily Operations) — Phase in Systems Engineering Process: Concept of Operations & Requirements; Design; Operations. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
```

## TMC-OPS-HB p113 - PASS (rewritten)

- kind: matrix; table bbox: [88.6, 128.5, 538.6, 498.1]; page image: `results/corpus/v02/rotated_tables/TMC-OPS-HB_p113.png`
- method agreement: agree on every row
- categories (used: ruled cells): prototype = ruled cells
- title line: Table 5-3 Summary of Systems Life Cycle Timing and Resources for Freeway Operational Concepts and Procedures Content of a TMC Operations Manual

```text
Table columns: Phase in Systems Engineering Process: Concept of Operations & Requirements; Design; Implementation & Integration; Testing & Verification; Operations. Personnel Resources: Planning & Change Agent Roles; Cross-Cutting Roles; Design, Procurement, & Operations Roles.
5.4.1. Goals of the Traffic Management System (Category: Freeway System Operational Concepts) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.4.2. Interagency and Interjurisdictional Coordination (Category: Freeway System Operational Concepts) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.4.3. Malfunction Response (Category: Freeway System Operational Concepts) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.4.4. Traffic Monitoring (Category: Freeway System Operational Concepts) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.4.5. Traffic Response (Category: Freeway System Operational Concepts) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.4.6. Field Devices – Freeway Systems (Category: Freeway System Operational Concepts) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.5.1. System Start-Up Procedures (Category: Freeway System Operational Procedures) — Phase in Systems Engineering Process: Design. Personnel Resources: Design, Procurement, & Operations Roles.
5.5.2. System Shut Down Procedures (Category: Freeway System Operational Procedures) — Phase in Systems Engineering Process: Design. Personnel Resources: Design, Procurement, & Operations Roles.
5.5.3. Operator Interface (Category: Freeway System Operational Procedures) — Phase in Systems Engineering Process: Design. Personnel Resources: Design, Procurement, & Operations Roles.
5.5.4. Incident Management Procedures (Category: Freeway System Operational Procedures) — Phase in Systems Engineering Process: Design. Personnel Resources: Design, Procurement, & Operations Roles.
```

## TMC-OPS-HB p118 - PASS (rewritten)

- kind: matrix; table bbox: [73.4, 128.5, 523.4, 508.4]; page image: `results/corpus/v02/rotated_tables/TMC-OPS-HB_p118.png`
- method agreement: agree on every row
- categories (used: ruled cells): prototype = ruled cells
- title line: Table 5-4 Summary of Systems Life Cycle Timing and Resources for Operational Concepts and Operational Procedures Content of a TMC Operations Manual

```text
Table columns: Phase in Systems Engineering Process: Concept of Operations & Requirements; Design; Implementation & Integration; Testing & Verification; Operations. Personnel Resources: Planning & Change Agent Roles; Cross-Cutting Roles; Design, Procurement, & Operations Roles.
5.6.1. Goals of the Traffic Signal Management System (Category: Traffic Management System Operational Concepts) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.6.2. Interagency and Interjurisdictional Coordination (Category: Traffic Management System Operational Concepts) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.6.3. Control Area (Category: Traffic Management System Operational Concepts) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.6.4. Traffic Signal Operations (Category: Traffic Management System Operational Concepts) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.6.5. Agency Responsibilities in Developing Signal Timing (Category: Traffic Management System Operational Concepts) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.6.6. Field Devices Traffic Signal Systems (Category: Traffic Management System Operational Concepts) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.7.1. System Start-Up Procedures (Category: Traffic Management System Operational Procedures) — Phase in Systems Engineering Process: Design. Personnel Resources: Design, Procurement, & Operations Roles.
5.7.2. System Shut Down Procedures (Category: Traffic Management System Operational Procedures) — Phase in Systems Engineering Process: Design. Personnel Resources: Design, Procurement, & Operations Roles.
5.7.3. Operator Interface (Category: Traffic Management System Operational Procedures) — Phase in Systems Engineering Process: Design. Personnel Resources: Design, Procurement, & Operations Roles.
5.7.4. Incident Management Procedures (Category: Traffic Management System Operational Procedures) — Phase in Systems Engineering Process: Design. Personnel Resources: Design, Procurement, & Operations Roles.
```

## TMC-OPS-HB p121 - PASS (rewritten)

- kind: matrix; table bbox: [108.0, 128.5, 558.0, 391.4]; page image: `results/corpus/v02/rotated_tables/TMC-OPS-HB_p121.png`
- method agreement: agree on every row
- categories (used: ruled cells): prototype = ruled cells
- title line: Table 5-5 – Summary of Systems Life Cycle Timing and Resources for Maintenance Procedures Content of a TMC Operations Manual

```text
Table columns: Phase in Systems Engineering Process: Design; Implementation & Integration; Testing & Verification; Operations. Personnel Resources: Planning & Change Agent Roles; Cross-Cutting Roles; Design, Procurement, & Operations Roles.
5.8.1. Routine Maintenance (Category: TMC Maintenance Procedures) — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Design, Procurement, & Operations Roles.
5.8.2. Preventative Maintenance (Category: TMC Maintenance Procedures) — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Design, Procurement, & Operations Roles.
5.8.3. Spare/Backup Equipment (Category: TMC Maintenance Procedures) — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Design, Procurement, & Operations Roles.
5.8.4. Emergency (Category: TMC Maintenance Procedures) — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Design, Procurement, & Operations Roles.
5.8.5. Agency Maintenance (Category: TMC Maintenance Procedures) — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Design, Procurement, & Operations Roles.
5.8.6. Contract Maintenance (Category: TMC Maintenance Procedures) — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Cross-Cutting Roles; Design, Procurement, & Operations Roles.
```

## TMC-OPS-HB p122 - PASS (rewritten)

- kind: matrix; table bbox: [73.4, 278.5, 523.4, 513.8]; page image: `results/corpus/v02/rotated_tables/TMC-OPS-HB_p122.png`
- method agreement: agree on every row
- categories (used: ruled cells): prototype = ruled cells
- title line: Table 5-6 – Summary of Systems Life Cycle Timing and Resources for System Operations Logs Content of a TMC Operations Manual

```text
Table columns: Phase in Systems Engineering Process: Design; Implementation & Integration; Testing & Verification; Operations. Personnel Resources: Planning & Change Agent Roles; Cross-Cutting Roles; Design, Procurement, & Operations Roles.
5.9.1. Incidents and Events (Category: System Operation Logs) — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Design, Procurement, & Operations Roles.
5.9.2. Operations (Category: System Operation Logs) — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Design, Procurement, & Operations Roles.
5.9.3. Maintenance (Category: System Operation Logs) — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Design, Procurement, & Operations Roles.
5.9.4. Citizen Requests (Category: System Operation Logs) — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Design, Procurement, & Operations Roles.
```

## TMC-OPS-HB p123 - PASS (rewritten)

- kind: matrix; table bbox: [114.1, 316.3, 538.6, 608.3]; page image: `results/corpus/v02/rotated_tables/TMC-OPS-HB_p123.png`
- method agreement: agree on every row
- categories (used: ruled cells): prototype differs on 3 rows (ruled cells used)
  - 5.11.: prototype 'System Reports' / ruled cells ''
  - 5.12.: prototype 'System Reports' / ruled cells ''
  - 5.13.: prototype 'System Reports' / ruled cells ''
- title line: Table 5-7 – Summary of Systems Life Cycle Timing and Resources for System Reports Content of a TMC Operations Manual

```text
Table columns: Phase in Systems Engineering Process: Design; Implementation & Integration; Testing & Verification; Operations. Personnel Resources: Planning & Change Agent Roles; Cross-Cutting Roles; Design, Procurement, & Operations Roles.
5.10. System Reports (Category: System Reports) — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Design, Procurement, & Operations Roles.
5.11. Traffic Data Collection and Storage — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Design, Procurement, & Operations Roles.
5.12. Risk Management — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Cross-Cutting Roles; Design, Procurement, & Operations Roles.
5.13. System Documentation — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Design, Procurement, & Operations Roles.
```

## TMC-OPS-HB p125 - PASS (rewritten)

- kind: matrix; table bbox: [88.6, 116.5, 538.6, 410.4]; page image: `results/corpus/v02/rotated_tables/TMC-OPS-HB_p125.png`
- method agreement: agree on every row
- categories (used: ruled cells): prototype = ruled cells
- title line: Table 5-8 Summary of Systems Life Cycle Timing and Resources for Organizational Setting and Representation Content of a TMC Operations Manual

```text
Table columns: Phase in Systems Engineering Process: Concept of Operations & Requirements; Design; Implementation & Integration; Testing & Verification; Operations. Personnel Resources: Planning & Change Agent Roles; Cross-Cutting Roles; Design, Procurement, & Operations Roles.
5.14.1. Service Providers and Stakeholders (Category: Other Organizations Context) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles.
5.14.2. Agreements, Contracts, and Memoranda of Understanding (Category: Other Organizations Context) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Cross-Cutting Roles.
5.14.3. Advisory Functions of Other Related Organizations (Category: Other Organizations Context) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles.
5.15.1. Potential Agencies in TMC (Category: Other Organizations In the TMC) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles.
5.15.2. Operating Agreements (Category: Other Organizations In the TMC) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Cross-Cutting Roles.
5.15.3. Roles and Responsibilities (Category: Other Organizations In the TMC) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles.
```

## TMC-OPS-HB p128 - PASS (rewritten)

- kind: matrix; table bbox: [73.4, 331.9, 523.4, 564.7]; page image: `results/corpus/v02/rotated_tables/TMC-OPS-HB_p128.png`
- method agreement: agree on every row
- categories (used: ruled cells): prototype = ruled cells
- title line: Table 5-9 – Summary of Systems Life Cycle Timing and Resources for Performance Monitoring Content of a TMC Operations Manual

```text
Table columns: Phase in Systems Engineering Process: Concept of Operations & Requirements; Design; Implementation & Integration; Testing & Verification; Operations. Personnel Resources: Planning & Change Agent Roles; Cross-Cutting Roles; Design, Procurement, & Operations Roles.
5.16.2. Performance Measures (Category: Performance) — Phase in Systems Engineering Process: Concept of Operations & Requirements; Design. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.16.4. Other Aspects of Performance Measurement (Category: Performance) — Phase in Systems Engineering Process: Concept of Operations & Requirements; Design. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
```

## TMC-OPS-HB p195 - PASS (rewritten)

- kind: matrix; table bbox: [88.6, 128.5, 538.6, 659.7]; page image: `results/corpus/v02/rotated_tables/TMC-OPS-HB_p195.png`
- method agreement: agree on every row
- categories (used: ruled cells): prototype differs on 11 rows (ruled cells used)
  - 5.2.7.: prototype 'Daily Operations' / ruled cells 'Inventory'
  - 5.4.1.: prototype 'Operational Concepts' / ruled cells 'Freeway System Operational Concepts'
  - 5.4.2.: prototype 'Operational Concepts' / ruled cells 'Freeway System Operational Concepts'
  - 5.4.3.: prototype 'Freeway System' / ruled cells 'Freeway System Operational Concepts'
  - 5.4.4.: prototype 'Freeway System' / ruled cells 'Freeway System Operational Concepts'
  - 5.4.5.: prototype 'Freeway System' / ruled cells 'Freeway System Operational Concepts'
  - 5.4.6.: prototype 'Freeway System' / ruled cells 'Freeway System Operational Concepts'
  - 5.5.1.: prototype 'Operational Procedures' / ruled cells 'Freeway System Operational Procedures'
  - 5.5.2.: prototype 'Operational Procedures' / ruled cells 'Freeway System Operational Procedures'
  - 5.5.3.: prototype 'Operational Procedures' / ruled cells 'Freeway System Operational Procedures'
  - 5.5.4.: prototype 'Operational Procedures' / ruled cells 'Freeway System Operational Procedures'
- title line: Table 8-1 Summary of Systems Life Cycle Timing and Resources for Content of a TMC Operations Manual

```text
Table columns: Phase in Systems Engineering Process: Concept of Operations & Requirements; Design; Implementation & Integration; Testing & Verification; Operations. Personnel Resources: Planning & Change Agent Roles; Cross-Cutting Roles; Design, Procurement, & Operations Roles.
5.2.1. Area of coverage (Category: Inventory) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles.
5.2.2. Functions (Category: Inventory) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles.
5.2.3. Services Provided (Category: Inventory) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles.
5.2.4. Field Located Traffic Control Devices (Category: Inventory) — Phase in Systems Engineering Process: Concept of Operations & Requirements; Design; Operations. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.2.5. Highway Construction Plans (Category: Inventory) — Phase in Systems Engineering Process: Implementation & Integration. Personnel Resources: Design, Procurement, & Operations Roles.
5.2.6. TMC Components (Category: Inventory) — Phase in Systems Engineering Process: Concept of Operations & Requirements; Design. Personnel Resources: Design, Procurement, & Operations Roles.
5.2.7. Stakeholders (Category: Inventory) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles.
5.3.1. Emergency and Other Contact Numbers (Category: Daily Operations) — Phase in Systems Engineering Process: Concept of Operations & Requirements; Operations. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.3.2. TMC Emergency Plan (Category: Daily Operations) — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Design, Procurement, & Operations Roles.
5.3.3. General Policies (Category: Daily Operations) — Phase in Systems Engineering Process: Concept of Operations & Requirements; Implementation & Integration. Personnel Resources: Cross-Cutting Roles; Design, Procurement, & Operations Roles.
5.3.4. General System Operation (Category: Daily Operations) — Phase in Systems Engineering Process: Concept of Operations & Requirements; Design. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.4.1. Goals of the Traffic Management System (Category: Freeway System Operational Concepts) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.4.2. Interagency and Inter- Jurisdictional Coordination (Category: Freeway System Operational Concepts) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.4.3. Malfunction Response (Category: Freeway System Operational Concepts) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.4.4. Traffic Monitoring (Category: Freeway System Operational Concepts) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.4.5. Traffic Response (Category: Freeway System Operational Concepts) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.4.6. Field Devices – Freeway Systems (Category: Freeway System Operational Concepts) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.5.1. System Start-Up Procedures (Category: Freeway System Operational Procedures) — Phase in Systems Engineering Process: Design. Personnel Resources: Design, Procurement, & Operations Roles.
5.5.2. System Shut Down Procedures (Category: Freeway System Operational Procedures) — Phase in Systems Engineering Process: Design. Personnel Resources: Design, Procurement, & Operations Roles.
5.5.3. Operator Interface (Category: Freeway System Operational Procedures) — Phase in Systems Engineering Process: Design. Personnel Resources: Design, Procurement, & Operations Roles.
5.5.4. Incident Management Procedures (Category: Freeway System Operational Procedures) — Phase in Systems Engineering Process: Design. Personnel Resources: Design, Procurement, & Operations Roles.
```

## TMC-OPS-HB p196 - PASS (rewritten)

- kind: matrix; table bbox: [73.4, 128.5, 523.4, 641.6]; page image: `results/corpus/v02/rotated_tables/TMC-OPS-HB_p196.png`
- method agreement: agree on every row
- categories (used: ruled cells): prototype differs on 10 rows (ruled cells used)
  - 5.6.1.: prototype 'Operational Concepts' / ruled cells 'Traffic Management System Operational Concepts'
  - 5.6.2.: prototype 'Traffic Management System' / ruled cells 'Traffic Management System Operational Concepts'
  - 5.6.3.: prototype 'Traffic Management System' / ruled cells 'Traffic Management System Operational Concepts'
  - 5.6.4.: prototype 'Traffic Management System' / ruled cells 'Traffic Management System Operational Concepts'
  - 5.6.5.: prototype 'Traffic Management System' / ruled cells 'Traffic Management System Operational Concepts'
  - 5.6.6.: prototype 'Traffic Management System' / ruled cells 'Traffic Management System Operational Concepts'
  - 5.7.1.: prototype 'Traffic Management System' / ruled cells 'Traffic Management System Operational Procedures'
  - 5.7.2.: prototype 'Traffic Management System' / ruled cells 'Traffic Management System Operational Procedures'
  - 5.7.3.: prototype 'Operational Procedures' / ruled cells 'Traffic Management System Operational Procedures'
  - 5.7.4.: prototype 'Operational Procedures' / ruled cells 'Traffic Management System Operational Procedures'
- title line: Table 8-1 Summary of Systems Life Cycle Timing and Resources for Content of a TMC Operations Manual (Cont.)

```text
Table columns: Phase in Systems Engineering Process: Concept of Operations & Requirements; Design; Implementation & Integration; Testing & Verification; Operations. Personnel Resources: Planning & Change Agent Roles; Cross-Cutting Roles; Design, Procurement, & Operations Roles.
5.6.1. Goals of the Traffic Signal Management System (Category: Traffic Management System Operational Concepts) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.6.2. Interagency and Inter- Jurisdictional Coordination (Category: Traffic Management System Operational Concepts) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.6.3. Control Area (Category: Traffic Management System Operational Concepts) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.6.4. Traffic Signal Operations (Category: Traffic Management System Operational Concepts) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.6.5. Agency Responsibilities in Developing Signal Timing (Category: Traffic Management System Operational Concepts) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.6.6. Field Devices Traffic Signal Systems (Category: Traffic Management System Operational Concepts) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.7.1. System Start-Up Procedures (Category: Traffic Management System Operational Procedures) — Phase in Systems Engineering Process: Design. Personnel Resources: Design, Procurement, & Operations Roles.
5.7.2. System Shut Down Procedures (Category: Traffic Management System Operational Procedures) — Phase in Systems Engineering Process: Design. Personnel Resources: Design, Procurement, & Operations Roles.
5.7.3. Operator Interface (Category: Traffic Management System Operational Procedures) — Phase in Systems Engineering Process: Design. Personnel Resources: Design, Procurement, & Operations Roles.
5.7.4. Incident Management Procedures (Category: Traffic Management System Operational Procedures) — Phase in Systems Engineering Process: Design. Personnel Resources: Design, Procurement, & Operations Roles.
5.8.1. Routine Maintenance (Category: TMC Maintenance Procedures) — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Design, Procurement, & Operations Roles.
5.8.2. Preventative Maintenance (Category: TMC Maintenance Procedures) — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Design, Procurement, & Operations Roles.
5.8.3. Spare/Backup Equipment (Category: TMC Maintenance Procedures) — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Design, Procurement, & Operations Roles.
5.8.4. Emergency (Category: TMC Maintenance Procedures) — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Design, Procurement, & Operations Roles.
5.8.5. Agency Maintenance (Category: TMC Maintenance Procedures) — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Design, Procurement, & Operations Roles.
5.8.6. Contract Maintenance (Category: TMC Maintenance Procedures) — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Cross-Cutting Roles; Design, Procurement, & Operations Roles.
5.9.1. Incidents and Events (Category: System Operation Logs) — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Design, Procurement, & Operations Roles.
5.9.2. Operations (Category: System Operation Logs) — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Design, Procurement, & Operations Roles.
5.9.3. Maintenance (Category: System Operation Logs) — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Design, Procurement, & Operations Roles.
5.9.4. Citizen Requests (Category: System Operation Logs) — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Design, Procurement, & Operations Roles.
```

## TMC-OPS-HB p197 - PASS (rewritten)

- kind: matrix; table bbox: [88.6, 128.5, 538.6, 541.0]; page image: `results/corpus/v02/rotated_tables/TMC-OPS-HB_p197.png`
- method agreement: agree on every row
- categories (used: ruled cells): prototype differs on 10 rows (ruled cells used)
  - 5.10.: prototype 'Other Organizations' / ruled cells ''
  - 5.11.: prototype 'Other Organizations' / ruled cells ''
  - 5.12.: prototype 'Other Organizations' / ruled cells ''
  - 5.13.: prototype 'Other Organizations' / ruled cells ''
  - 5.14.1.: prototype 'Other Organizations' / ruled cells 'Other Organizations Context'
  - 5.14.2.: prototype 'Other Organizations' / ruled cells 'Other Organizations Context'
  - 5.14.3.: prototype 'Other Organizations' / ruled cells 'Other Organizations Context'
  - 5.15.1.: prototype 'Other Organizations' / ruled cells 'Other Organizations In the TMC'
  - 5.15.2.: prototype 'Other Organizations' / ruled cells 'Other Organizations In the TMC'
  - 5.15.3.: prototype 'In the TMC' / ruled cells 'Other Organizations In the TMC'
- title line: Table 8-1 Summary of Systems Life Cycle Timing and Resources for Content of a TMC Operations Manual (Cont.)

```text
Table columns: Phase in Systems Engineering Process: Concept of Operations & Requirements; Design; Implementation & Integration; Testing & Verification; Operations. Personnel Resources: Planning & Change Agent Roles; Cross-Cutting Roles; Design, Procurement, & Operations Roles.
5.10. System Reports — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Design, Procurement, & Operations Roles.
5.11. Traffic Data Collection and Storage — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Design, Procurement, & Operations Roles.
5.12. Risk Management — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Cross-Cutting Roles; Design, Procurement, & Operations Roles.
5.13. System Documentation — Phase in Systems Engineering Process: Design; Operations. Personnel Resources: Design, Procurement, & Operations Roles.
5.14.1. Service Providers and Stakeholders (Category: Other Organizations Context) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles.
5.14.2. Agreements, Contracts, and Memoranda of Understanding (Category: Other Organizations Context) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Cross-Cutting Roles.
5.14.3. Advisory Functions of Other Related Organizations (Category: Other Organizations Context) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles.
5.15.1. Potential Agencies in TMC (Category: Other Organizations In the TMC) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles.
5.15.2. Operating Agreements (Category: Other Organizations In the TMC) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles; Cross-Cutting Roles.
5.15.3. Roles and Responsibilities (Category: Other Organizations In the TMC) — Phase in Systems Engineering Process: Concept of Operations & Requirements. Personnel Resources: Planning & Change Agent Roles.
5.16.2. Performance Measures (Category: Performance) — Phase in Systems Engineering Process: Concept of Operations & Requirements; Design. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
5.16.4. Other Aspects of Performance Measurement (Category: Performance) — Phase in Systems Engineering Process: Concept of Operations & Requirements; Design. Personnel Resources: Planning & Change Agent Roles; Design, Procurement, & Operations Roles.
```

## EUEIP-RH-2021 p228 - REMOVED

- kind: table; table bbox: [178.3, 208.1, 546.8, 678.1]; page image: `results/corpus/v02/rotated_tables/EUEIP-RH-2021_p228.png`
- method agreement: n/a
- reason: checks failed: headings are real words -> no: ['IMpartners', 'recognisability']
- check: table found from ruling lines -> PASS
- check: headings are real words -> no: ['IMpartners', 'recognisability']
- check: every row has the header's cell count -> PASS
- check: every mark inside a cell -> PASS
- title line: Table 38: L evel of Service recommendation for Incident Warning and Management

## EUEIP-RH-2021 p229 - REMOVED

- kind: table; table bbox: [102.2, 220.7, 546.8, 665.0]; page image: `results/corpus/v02/rotated_tables/EUEIP-RH-2021_p229.png`
- method agreement: n/a
- reason: checks failed: headings are real words -> no: ['ELAY', 'EQUENCY', 'ONTENT', 'avigation', 'cognizality', 'ene', 'etection', 'fety', 'inforation', 'iteria', 'mes', 'otection', 'rom', 'rvice', 'uality']
- check: table found from ruling lines -> PASS
- check: headings are real words -> no: ['ELAY', 'EQUENCY', 'ONTENT', 'avigation', 'cognizality', 'ene', 'etection', 'fety', 'inforation', 'iteria', 'mes', 'otection', 'rom', 'rvice', 'uality']
- check: every row has the header's cell count -> PASS
- check: every mark inside a cell -> PASS
- title line: Table 39: L evel of Service to Operating Environment mapping table (see also chapter 2.5.3 and ANNEX C)

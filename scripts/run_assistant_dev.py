"""Run the incident assistant on a frozen question file and score it automatically (Week 12 P11; scorer v1, see
results/assistant/fixes_v1.md). The same scorer runs the development and the held-out questions.

Inputs: --questions (default results/assistant/dev_questions_assistant_v0.json) and --hashes (default
  dev_assistant_inputs_sha256.txt). Every file listed in the hash file (questions, event IDs) must have the listed
  sha256, and the questions file must be listed; otherwise the run stops before any model call.
  Held-out: --questions results/assistant/heldout_questions_v1.json --hashes results/assistant/heldout_inputs_sha256.txt
  (outputs go to results/assistant/heldout_runs_v1/).
Model/design: v1.7 -> qwen3:4b-instruct-2507-q4_K_M (digest checked; up to v1.6: qwen3:4b, the provisional choice of
  results/assistant/LLM_BUILD_CHOICE.txt), design B2, temperature 0, seed 0, thinking off, num_ctx 8192, max 6 tool
  rounds, one retry after a rejected report. One unscored warm-up call first.
Scoring (the rules in the questions file; scorer v1):
  wording checks (accept_any, reject_any, mentions_all, not_available_any, not_available_any_2, procedure_text_any):
  case-insensitive regular expressions on the TEXT VALUES of the model-written sections only, never on JSON key
  names or code-filled sections: accept/reject/mentions on observed_facts[].text, applicable_procedure[].text,
  interpretation and not_available[] joined with newlines; not_available_any* on each not_available[] item;
  procedure_text_any on each applicable_procedure[].text. status_entry, confidence_required,
  collision_type_status_required and numbers_from_api read the whole report (code-filled sections included).
  A run whose report is invalid has no report (the assistant returns a failure), so its own checks fail.
  Two scores per question (summary.json, report.txt):
    system score = the pass rule: valid, tools, grounded_numbers, cites and all own checks;
    model score  = valid, grounded_numbers, the model's OWN search_procedures call (prefetched calls excluded) when
                   search_procedures is expected, and the wording checks (WORDING_CHECKS) only; "n/a" when the
                   question has no wording check and does not expect search_procedures. It leaves out what the
                   prefetch and the code-filled sections guarantee (named look-ups, status/confidence entries,
                   numbers_from_api, cites, procedure_steps_min).
  grounded numbers (v1.1): every number in the free text (observed_facts, applicable_procedure, interpretation;
  event_ids, chunk_ids, zone names, T-stage labels removed) must equal a number in the run's tool results, or equal
  a tool number correctly rounded to the decimals written (round(value, d) == written). A wrongly rounded number is
  ungrounded. Numbers that are rounded but correct are listed for information (rounded_accepted).
v1.4 additions (results/assistant/fixes_v1.md, v1.4): accept_text_any / reject_text_any are the plain-text forms of
  accept_any / reject_any (case-insensitive substring match, no regular expression; same text as accept_any), and
  count as wording checks. expected_doc_ids (question key) is REPORTED ONLY, never used for pass/fail: whether the
  final report's applicable_procedure cites a chunk of one of these documents (doc_id = chunk_id before the first
  '#'). expected_source (question key) is the team's free-text source note; it is ignored like subtype. Quote repairs
  (graph validate records, quote_repairs) are listed per question and run.
v1.5 additions (results/assistant/assistant_v1_5_changes.md): grounded numbers ignore the digits of a doc_id or chunk_id
  returned by search_procedures in this run (report.without_returned_ids, as validator rule 6). A search_procedures
  call made by the code after a missing call (graph code_search=True) is not a model call: it is excluded from the
  model score's own_search_procedures, like a prefetched call; the system score's tools check counts it, like the
  prefetch. Tool calls are tagged [prefetch] / [code_search]; event_ids filled by the code (validate records,
  code_filled_event_ids) are listed per question and run.
v1.6 additions (results/assistant/assistant_v1_6_changes.md): every model call sends num_predict = graph.NUM_PREDICT
  (recorded in meta and the report header) and the system prompt ends with /no_think; model and report calls cut at the
  length limit (trace cut_at_length) are listed per question and run (length_cuts).
v1.7 (results/assistant/dev_run_v1_7_report.md): MODEL / DIGEST are the non-thinking model
  qwen3:4b-instruct-2507-q4_K_M (Qwen3-4B-Instruct-2507); the run stops before any model call if Ollama reports
  another digest. The system prompt is graph.PROMPT_FILE = assistant_system_v1_7.txt (= v1_5, no /no_think line).
  meta records the think setting sent (reasoning_sent: False, or None if the model has no thinking capability).
v1.8 (results/assistant/dev_run_v1_8_report.md): --model instruct|thinking (required) picks an entry of MODELS: the
  model tag, the expected digest (the run stops before any model call if Ollama reports another digest) and the options
  num_ctx, num_predict, think; the entry and graph.FLAGS (F1-F5) are recorded in summary.json meta. The system prompt is
  graph.PROMPT_FILE = assistant_system_v1_8.txt (= v1_7). Per question and run the rows add: chunk_reattributions (F2),
  short_whole_unit_quotes (F1), code_searches (reason per code search: v1.5 search_not_called, F4
  invalid_chunk_without_search), rule9_problems (F5), calls (per model/report call: prompt_eval_count, eval_count,
  done_reason, context_check, prompt_plus_eval, over_num_ctx), overflows (calls with prompt + eval > num_ctx) and
  done_reason_length (calls with done_reason "length"). meta adds gpu_used_after_warmup.
v1.9 (results/assistant/dev_run_v1_9_report.md): every MODELS entry also has "version", "prompt" (the system prompt
  file in prompts/) and "flags" (overrides of graph.FLAGS). "instruct" and "thinking" keep the v1.8 behaviour (every G
  flag off, assistant_system_v1_8.txt); "instruct_v19" is the INSTRUCT model with G1-G5 on and assistant_system_v1_9.txt
  (G4). Model score, two definitions: model_pass (the earlier definition: a search_procedures call made by the code
  with the G2 plan query, plan_search=True, is not the model's own call) and model_pass_plan_own (the same, but a
  plan_search call counts as the model's own search, because the model chose to search and wrote the query). The
  system score is unchanged. Rows add: quote_selections (G1), plan (G2: needs_procedure, query, error), plan_searches
  (G2), attempt_succeeded, report_sampling (G3: options per report attempt), format_schema_attempts (G5); calls include
  the plan call. meta adds version, flags (merged), system prompt file and max_report_attempts of the entry.
v1.10 (results/assistant/dev_run_v1_10_report.md): four INSTRUCT variants for the loop ablation, each with F1-F5, G1,
  G3, G4 on, num_ctx 8192, num_predict 2048, think false and H3 (loop diagnostics, measurement only) on:
  instruct_v110_A1 = v1.9 with G5 off; instruct_v110_A2 = v1.9 with G5 and G2 off; instruct_v110_A3 = A1 + H1 + H2;
  instruct_v110_A4 = A2 + H1 + H2. H2 = the system prompt assistant_system_v1_10.txt (entry_prompt_problem stops the
  run before any model call if an entry's prompt does not match its G4/H2 flags). H1 = presence_penalty on every report
  call (graph). "instruct", "thinking" and "instruct_v19" are unchanged (every H flag off). Rows add loops (the H3 loop
  record of every call with one: kind, round/attempt, loop_detected, sentence, count, field, fields, end_field) and
  loop_detected (the number of those calls with a loop); meta adds h1_presence_penalty when H1 is on.
v1.11 (results/assistant/dev_run_v1_11_report.md): entry thinking_v1_11_T1 = the "thinking" entry (qwen3:4b,
  assistant_system_v1_8.txt, every G and H flag off, num_ctx 8192, num_predict 8192, think false, 2 report attempts)
  plus "sampling": the Qwen3-4B-Thinking-2507 model-card values (THINKING_CARD_SAMPLING) sent as the Ollama options of
  every model and report call, attempt 2 included, with seed = run number (entry_call_options; one graph per run).
  Entries without "sampling" send exactly what they sent before. meta adds call_options (per run) for such an entry.
Repeats (v1.1): --repeats N (default 1) runs every question N times. With N > 1 run k goes to <out-dir>/run<k>/ and
  summary.json / report.txt give per question the pass count (e.g. 2/3) for the system and the model score, the
  score of each run, and the totals over all runs.
Outputs: <out-dir>/[run<k>/]<id>.json (full trace per question), <out-dir>/summary.json, <out-dir>/report.txt;
  out-dir defaults to results/assistant/dev_runs_v1 (dev file) or heldout_runs_v1 (a heldout_* file); --only adds
  _smoke. Refuses to overwrite.

  .venv-event-service\\Scripts\\python.exe scripts\\run_assistant_dev.py [--questions F --hashes H] [--only a1,a4] [--repeats N]
Arms v1 (retrieval ablation, results/assistant/arms_rule_v1.txt): entry thinking_arm1_noretrieval (= thinking with the
prompt assistant_system_v1_8_arm1.txt, F4 off and "retrieval": False -> graph.build_graph(retrieval=False); no
/procedures request, not even the warm-up search) and --arms: --questions is an arms file (arms_questions_v1.json:
id, set, kind; hash file arms_inputs_sha256.txt) and the full questions are read from ARMS_SOURCES, each checked against
its own hash file. The scorer is unchanged.
Arms v1 Arm 3 (results/assistant/arms_rule_v1_arm3.txt): entry thinking_arm3_fts (= thinking + "search_mode": "fts" ->
graph.build_graph(search_mode="fts")): every /procedures/search request of the run (model calls, the F4 code search and
the warm-up search) sends mode=fts, the full-text search alone. Prompt, flags, report instruction, validator and scorer
are those of thinking. Other entries build the graph and send the warm-up search exactly as before.
v1.12 (results/assistant/model_choice_rule_v1_12.txt): entry thinking_v1_12_T2 = thinking with num_ctx 32768 (the client
and the context check) plus "call_options" {num_ctx 32768, num_predict 8192, temperature 0, seed 0}, sent as the Ollama
options of every model and report call (one graph; entry_call_options), and "history_strip": True
(graph.build_graph(history_strip=True): a reply without </think> is kept in the history with an empty content). meta
adds call_options and history_strip. Arms v1b (arms_rule_v1_arm1b.txt, arms_rule_v1_arm3b.txt): the ARMS_B entries
thinking_arm1b_noretrieval (Arm 1 with the prompt assistant_system_v1_8_arm1b.txt) and thinking_arm3b_fts_or (every
search sends mode=fts_or) are built on a base chosen at run time with --base t0|t2 (required for them, refused for the
other entries): t0 = the thinking entry (num_ctx 8192, no call options), t2 = thinking_v1_12_T2 (arm_entry). meta adds
base and base_entry. Every other entry makes exactly the calls it made before.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from assistant import graph as G  # noqa: E402
from assistant.report import (F4, G1, G2, G3, G4, G5, H1, H2, H3, OVERLAP_MIN, ROLLOVER_PROBLEM,  # noqa: E402
                              RunEvidence, without_returned_ids)
from assistant.tools import MIN_SEARCH_K, EventServiceClient  # noqa: E402

A = REPO / "results" / "assistant"
QFILE, HFILE = A / "dev_questions_assistant_v0.json", A / "dev_assistant_inputs_sha256.txt"
KINDS = {"incident_report", "status_fact", "zone_summary", "procedure", "not_available", "nonexistent_event"}
CHECKS = {"status_entry", "confidence_required", "collision_type_status_required", "accept_any", "reject_any",
          "mentions_all", "numbers_from_api", "procedure_steps_min", "procedure_text_any", "not_available_any",
          "not_available_any_2", "accept_text_any", "reject_text_any"}
WORDING_CHECKS = ("accept_any", "reject_any", "mentions_all", "not_available_any", "not_available_any_2",
                  "procedure_text_any", "accept_text_any", "reject_text_any")
QKEYS = {"id", "kind", "subtype", "question", "expected_tools", "expected_args", "checks", "expected_doc_ids",
         "expected_source"}  # subtype, expected_source: ignored; expected_doc_ids: reported only
# v1.7: up to v1.6 MODEL, DIGEST were "qwen3:4b", "359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7"
# (Qwen3-4B-Thinking-2507; see results/assistant/archive_assistant_v1_6_code/); v1.7 used the instruct model only
# (archive_assistant_v1_7_code/). v1.8: one entry per model, chosen with --model.
G_OFF = {G1: False, G2: False, G3: False, G4: False, G5: False}
INSTRUCT_V110 = {"tag": "qwen3:4b-instruct-2507-q4_K_M",
                 "digest": "0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0",
                 "options": {"num_ctx": 8192, "num_predict": 2048, "think": False}}
V110_BASE = {G1: True, G2: True, G3: True, G4: True, G5: True, H1: False, H2: False, H3: True}  # v1.9 + H3
MODELS = {
    "instruct": {"tag": "qwen3:4b-instruct-2507-q4_K_M",
                 "digest": "0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0",
                 "options": {"num_ctx": 8192, "num_predict": 2048, "think": False},
                 "version": "v1.8", "prompt": "assistant_system_v1_8.txt", "flags": dict(G_OFF)},
    # num_ctx 8192, not 16384: Ollama 0.40.22 still started llama-server with -np 4 (OLLAMA_NUM_PARALLEL 4 in the
    # server config), so the THINKING run uses 8192 (dev_run_v1_8_report.md, Phase 0 step 2)
    "thinking": {"tag": "qwen3:4b",
                 "digest": "359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7",
                 "options": {"num_ctx": 8192, "num_predict": 8192, "think": False},
                 "version": "v1.8", "prompt": "assistant_system_v1_8.txt", "flags": dict(G_OFF)},
    # v1.9: INSTRUCT with G1-G5 (G4: the v1_9 prompt)
    "instruct_v19": {"tag": "qwen3:4b-instruct-2507-q4_K_M",
                     "digest": "0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0",
                     "options": {"num_ctx": 8192, "num_predict": 2048, "think": False},
                     "version": "v1.9", "prompt": "assistant_system_v1_9.txt",
                     "flags": {G1: True, G2: True, G3: True, G4: True, G5: True}},
    # v1.10: the loop ablation (H3 measurement on in all four)
    "instruct_v110_A1": {**INSTRUCT_V110, "version": "v1.10-A1", "prompt": "assistant_system_v1_9.txt",
                         "flags": {**V110_BASE, G5: False}},
    "instruct_v110_A2": {**INSTRUCT_V110, "version": "v1.10-A2", "prompt": "assistant_system_v1_9.txt",
                         "flags": {**V110_BASE, G5: False, G2: False}},
    "instruct_v110_A3": {**INSTRUCT_V110, "version": "v1.10-A3", "prompt": "assistant_system_v1_10.txt",
                         "flags": {**V110_BASE, G5: False, H1: True, H2: True}},
    "instruct_v110_A4": {**INSTRUCT_V110, "version": "v1.10-A4", "prompt": "assistant_system_v1_10.txt",
                         "flags": {**V110_BASE, G5: False, G2: False, H1: True, H2: True}},
}
# v1.11: the Qwen3-4B-Thinking-2507 model-card sampling (model_choice_rule_v1_11.txt); seed = run number
THINKING_CARD_SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0, "presence_penalty": 0,
                          "repeat_penalty": 1}
MODELS["thinking_v1_11_T1"] = {**MODELS["thinking"], "version": "v1.11-T1",
                               "flags": {**G_OFF, H1: False, H2: False, H3: False},
                               "sampling": dict(THINKING_CARD_SAMPLING)}
# arms v1 (retrieval ablation, results/assistant/arms_rule_v1.txt): Arm 1 = THINKING T0 without the search_procedures
# tool, the v1_8 prompt with its retrieval instructions replaced, F4 off and the no-retrieval validator (graph
# build_graph(retrieval=False)); temperature 0, seed 0 as THINKING (no call options)
MODELS["thinking_arm1_noretrieval"] = {**MODELS["thinking"], "version": "arms-v1-arm1",
                                       "prompt": "assistant_system_v1_8_arm1.txt",
                                       "flags": {**G_OFF, H1: False, H2: False, H3: False, F4: False},
                                       "retrieval": False}
# arms v1 Arm 3 (results/assistant/arms_rule_v1_arm3.txt): THINKING T0 (the thinking entry unchanged) with every
# search_procedures request answered by the full-text search alone (graph build_graph(search_mode="fts"))
MODELS["thinking_arm3_fts"] = {**MODELS["thinking"], "version": "arms-v1-arm3", "search_mode": "fts"}
# v1.12 T2 (results/assistant/model_choice_rule_v1_12.txt): THINKING with a 32768 context, the options sent on every
# model and report call (greedy: temperature 0, seed 0) and replies without </think> emptied in the history
MODELS["thinking_v1_12_T2"] = {**MODELS["thinking"], "version": "v1.12-T2",
                               "options": {"num_ctx": 32768, "num_predict": 8192, "think": False},
                               "call_options": {"num_ctx": 32768, "num_predict": 8192, "temperature": 0, "seed": 0},
                               "history_strip": True}
# v1.12 arms v1b: the base entry of --base, and the arm entries built on it (arm_entry)
BASES = {"t0": "thinking", "t2": "thinking_v1_12_T2"}
ARMS_B = {"thinking_arm1b_noretrieval": {"version": "arms-v1-arm1b", "prompt": "assistant_system_v1_8_arm1b.txt",
                                         "flags": {H1: False, H2: False, H3: False, F4: False}, "retrieval": False},
          "thinking_arm3b_fts_or": {"version": "arms-v1-arm3b", "search_mode": "fts_or"}}


def arm_entry(name: str, base: str) -> dict:
    """v1.12: the arms v1b entry `name` on the base entry BASES[base] (its model, options, call options, history
    rule and flags; the arm's flags over the base's flags)."""
    b, arm = MODELS[BASES[base]], ARMS_B[name]
    return {**b, **arm, "flags": {**b["flags"], **arm.get("flags", {})}, "base": base, "base_entry": BASES[base]}
# arms v1: an arms question file (--arms) lists id, set and kind; the full questions come from these files, each
# checked against its own hash file
ARMS_SOURCES = {"dev": ("dev_questions_assistant_v2.json", "dev_v1_4_inputs_sha256.txt"),
                "scenario_v2": ("scenario_questions_w13_v2.json", "scenario_w13_v2_inputs_sha256.txt")}


def arms_questions(spec, folder):
    """arms v1: the full questions of an arms file (spec: {"sources": {file: sha256}, "questions": [{id, set, kind}]})
    in its order, from ARMS_SOURCES in folder (each source checked with check_inputs and against the sha256 the arms
    file lists). Returns (questions, {file: sha256} of every checked input)."""
    inputs, by_set = {}, {}
    for s, (qf, hf) in ARMS_SOURCES.items():
        inputs.update(check_inputs(folder / qf, folder / hf))
        if spec["sources"].get(qf) != sha(folder / qf):
            sys.exit(f"ERROR: {qf} differs from the sha256 listed in the arms file")
        by_set[s] = {q["id"]: q for q in json.loads((folder / qf).read_text(encoding="utf-8"))["questions"]}
    qs = []
    for a in spec["questions"]:
        q = by_set.get(a["set"], {}).get(a["id"])
        if q is None or q["kind"] != a["kind"]:
            sys.exit(f"ERROR: arms question {a} not found in {a['set']} with that kind")
        qs.append(q)
    if len({q["id"] for q in qs}) != len(qs):
        sys.exit("ERROR: duplicate question ids in the arms file")
    return qs, inputs


def entry_call_options(entry, run: int):
    """v1.11: None for an entry without "sampling" (its calls send no options argument, as before); otherwise the
    Ollama options of every call of run `run`: num_ctx, num_predict, the sampling values and seed = run.
    v1.12: an entry with "call_options" sends those (the same in every run)."""
    if entry.get("call_options"):
        return dict(entry["call_options"])
    if not entry.get("sampling"):
        return None
    o = entry["options"]
    return {"num_ctx": o["num_ctx"], "num_predict": o["num_predict"], **entry["sampling"], "seed": run}


def entry_prompt_problem(entry):
    """v1.10: None if the entry's system prompt matches its flags (H2 -> assistant_system_v1_10.txt, else G4 ->
    assistant_system_v1_9.txt, else assistant_system_v1_8.txt), otherwise the problem."""
    f = entry["flags"]
    want = ("assistant_system_v1_10.txt" if f.get(H2) else "assistant_system_v1_9.txt" if f.get(G4)
            else "assistant_system_v1_8.txt")
    if entry.get("retrieval") is False:  # arms v1: Arm 1 (no G4/H2 prompt change is combined with it)
        arm1 = ("assistant_system_v1_8_arm1b.txt" if entry.get("version") == "arms-v1-arm1b"  # v1.12 Arm 1b
                else "assistant_system_v1_8_arm1.txt")
        want = arm1 if not (f.get(H2) or f.get(G4)) else "(none: Arm 1 with G4 or H2)"
    return None if entry["prompt"] == want else f"prompt {entry['prompt']} does not match the flags (expected {want})"
DESIGN = "B2"
API, OLLAMA = "http://localhost:8000", "http://localhost:11434"
NUM_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w])")
STRIP_RE = re.compile(r"evt_\d+|[A-Za-z0-9.-]+#p\d{3}#c\d{2}|zone_[A-Za-z]+|\bT\d(?:\s*[-–]\s*T\d)?\b")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def hashed_files(hfile):
    """{file name: sha256} from a hash file; accepts 'name sha' and 'sha  name' lines; other lines are ignored."""
    out = {}
    for line in hfile.read_text(encoding="utf-8-sig").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            if re.fullmatch(r"[0-9a-f]{64}", parts[0]):
                out[parts[1].lstrip("*")] = parts[0]
            elif re.fullmatch(r"[0-9a-f]{64}", parts[1]):
                out[parts[0]] = parts[1]
    return out


def check_inputs(qfile, hfile):
    """Stop unless the questions file is listed in the hash file and every listed file has its listed sha256."""
    listed = hashed_files(hfile)
    if qfile.name not in listed:
        sys.exit(f"ERROR: {qfile.name} is not listed in {hfile.name}")
    for name, h in listed.items():
        p = qfile.parent / name
        if not p.exists() or sha(p) != h:
            sys.exit(f"ERROR: {name} differs from the sha256 in {hfile.name} (or is missing); refusing to run")
    return {name: h for name, h in listed.items()}


def check_questions(spec):
    """Stop on an unknown kind, question key or check (nothing is silently ignored except 'subtype')."""
    for q in spec["questions"]:
        bad = ([f"kind {q.get('kind')!r}"] if q.get("kind") not in KINDS else []) + \
              [f"key {k!r}" for k in q if k not in QKEYS] + [f"check {k!r}" for k in q.get("checks", {}) if k not in CHECKS]
        if bad:
            sys.exit(f"ERROR: question {q.get('id')}: unknown {', '.join(bad)}")


def model_texts(rep):
    """The text values of the model-written sections (no key names, no code-filled sections)."""
    return ([f["text"] for f in rep.get("observed_facts", [])] + [p["text"] for p in rep.get("applicable_procedure", [])]
            + [rep.get("interpretation", "")] + list(rep.get("not_available", [])))


def free_texts(rep):
    return ([f["text"] for f in rep.get("observed_facts", [])] + [p["text"] for p in rep.get("applicable_procedure", [])]
            + [rep.get("interpretation", "")])


def nums(s):
    return [m.group(0) for m in NUM_RE.finditer(STRIP_RE.sub(" ", s))]


def tool_numbers(trace):
    blob = json.dumps([t["result"] for t in trace if t["kind"] == "tool"], default=str)
    return {float(x) for x in NUM_RE.findall(blob.replace('"', " "))}, blob


def is_grounded(x: str, tool_nums) -> bool:
    """A written number is grounded if it equals a tool number, or a tool number correctly rounded to the number of
    decimals written: round(value, d) == written ('0.0786' for 0.07860481739 passes; '0.0787' does not)."""
    v = float(x)
    if v in tool_nums:
        return True
    d = len(x.split(".")[1]) if "." in x else 0
    return any(round(t, d) == v for t in tool_nums)


def grounded(rep, trace):
    """(numbers not exactly in the tool results, numbers that are not grounded under the rounding rule).
    v1.5: doc_ids and chunk_ids returned by search_procedures in this run are removed from the text first."""
    tn, _ = tool_numbers(trace)
    ev = RunEvidence(trace)
    not_exact, ungrounded = [], []
    for s in free_texts(rep):
        for x in nums(without_returned_ids(s, ev)):
            if float(x) not in tn:
                not_exact.append(x)
                if not is_grounded(x, tn):
                    ungrounded.append(x)
    return not_exact, ungrounded


def dig(d, path):
    for k in path.split("."):
        d = d[k]
    return d


def doc_report(q, rep):
    """v1.4, reported only: (doc_ids cited by the final report's procedure steps, True/False whether one of them is in
    q['expected_doc_ids']; None when the question has no expected documents or there is no valid report)."""
    if rep is None:
        return [], None
    cited = list(dict.fromkeys(c.split("#")[0] for s in rep.get("applicable_procedure", []) for c in s["chunk_ids"]))
    exp = q.get("expected_doc_ids") or []
    return cited, (any(d in exp for d in cited) if exp else None)


def score(q, res, http):
    rep, tr, ch = res["report"], res["trace"], q["checks"]
    out = {"valid": bool(res["valid"])}
    out["cited_doc_ids"], out["cited_expected_doc"] = doc_report(q, rep)
    calls = [(t["name"], t["args"]) for t in tr if t["kind"] == "tool"]
    miss = [n for n in q["expected_tools"] if n not in {c[0] for c in calls}]
    for n, args in q.get("expected_args", {}).items():
        if not any(c[0] == n and all(c[1].get(k) == v for k, v in args.items()) for c in calls):
            miss.append(f"{n}({args})")
    out["tools"] = not miss
    out["tools_missing"] = miss
    if rep is None:
        for k in ("grounded_numbers", "cites", "own_checks", "wording_checks"):
            out[k] = False
        out["pass"] = False
        out["notes"] = ["no valid report (the assistant returned a failure)"]
        return add_model_score(q, out, tr)
    not_exact, bad = grounded(rep, tr)
    out["grounded_numbers"], out["ungrounded"] = not bad, bad
    out["rounded_accepted"] = [x for x in not_exact if x not in bad]
    ev_q = any(k in ch for k in ("status_entry",)) or q["kind"] in ("incident_report", "status_fact")
    out["cites"] = all(f["event_ids"] for f in rep["observed_facts"]) if ev_q else True
    text = "\n".join(model_texts(rep))  # wording checks: model-written text values only
    notes, ok = [], True
    entry = None
    if "status_entry" in ch:
        entry = next((s for s in rep["event_status_and_confidence"] if s["event_id"] == ch["status_entry"]), None)
        if entry is None:
            ok = False
            notes.append(f"no status entry for {ch['status_entry']}")
    if ch.get("confidence_required") and (entry is None or entry.get("confidence") is None):
        ok = False
        notes.append("confidence missing")
    if ch.get("collision_type_status_required") and (entry is None or not entry.get("collision_type_status")):
        ok = False
        notes.append("collision_type_status missing")
    wording_ok = True
    if ch.get("accept_any") and not any(re.search(p, text, re.I | re.M) for p in ch["accept_any"]):
        wording_ok = False
        notes.append("no accept pattern matched")
    rej = [p for p in ch.get("reject_any", []) if re.search(p, text, re.I | re.M)]
    if rej:
        wording_ok = False
        notes.append(f"reject matched {rej}")
    low = text.casefold()  # v1.4 plain-text checks: case-insensitive substring, no regular expression
    if ch.get("accept_text_any") and not any(p.casefold() in low for p in ch["accept_text_any"]):
        wording_ok = False
        notes.append("no accept phrase matched")
    rej_t = [p for p in ch.get("reject_text_any", []) if p.casefold() in low]
    if rej_t:
        wording_ok = False
        notes.append(f"reject phrase matched {rej_t}")
    for m in ch.get("mentions_all", []):
        if not re.search(m, text, re.I | re.M):
            wording_ok = False
            notes.append(f"does not mention {m}")
    if "numbers_from_api" in ch:
        stored = http.get(API + ch["numbers_from_api"]["path"]).json()
        report_nums = {float(x) for x in nums(json.dumps(rep, ensure_ascii=False))}  # whole report
        for f in ch["numbers_from_api"]["fields"]:
            v = float(dig(stored, f))
            if v not in report_nums:
                ok = False
                notes.append(f"{f} = {v:g} not stated")
    if len(rep["applicable_procedure"]) < ch.get("procedure_steps_min", 0):
        ok = False
        notes.append(f"fewer than {ch['procedure_steps_min']} procedure steps")
    if ch.get("procedure_text_any") and not any(re.search(p, s["text"], re.I | re.M) for s in rep["applicable_procedure"]
                                                for p in ch["procedure_text_any"]):
        wording_ok = False
        notes.append("no procedure step on the asked topic")
    for key in ("not_available_any", "not_available_any_2"):
        if key in ch and not any(re.search(p, x, re.I | re.M) for x in rep["not_available"] for p in ch[key]):
            wording_ok = False
            notes.append(f"not_available does not list {ch[key]}")
    out["own_checks"], out["wording_checks"], out["notes"] = ok and wording_ok, wording_ok, notes
    out["pass"] = all(out[k] for k in ("valid", "tools", "grounded_numbers", "cites", "own_checks"))
    return add_model_score(q, out, tr)


def add_model_score(q, out, tr):
    """system_pass = the pass rule; model_pass = valid, grounded_numbers, the model's own search_procedures call
    (when expected; prefetched and code_search calls excluded) and the wording checks; "n/a" with no wording check and no expected
    search. model_parts holds each part (None = not applicable)."""
    has_wording = any(k in q["checks"] for k in WORDING_CHECKS)
    wants_search = "search_procedures" in q["expected_tools"]
    searches = [t for t in tr if t["kind"] == "tool" and t["name"] == "search_procedures"
                and not t.get("prefetch") and not t.get("code_search")]
    parts = {"valid": out["valid"], "grounded_numbers": bool(out.get("grounded_numbers")),
             "own_search_procedures": (any(not t.get("plan_search") for t in searches) if wants_search else None),
             "wording_checks": bool(out.get("wording_checks")) if has_wording else None}
    out["system_pass"] = out["pass"]
    out["model_parts"] = parts
    out["model_pass"] = ("n/a" if not has_wording and not wants_search
                         else all(v for v in parts.values() if v is not None))
    # v1.9: the second definition counts a G2 plan_search call as the model's own search
    parts_a = {**parts, "own_search_procedures": bool(searches) if wants_search else None}
    out["model_parts_plan_own"] = parts_a
    out["model_pass_plan_own"] = ("n/a" if not has_wording and not wants_search
                                  else all(v for v in parts_a.values() if v is not None))
    return out


def ollama_digest(http, tag):
    for m in http.get(f"{OLLAMA}/api/tags").json()["models"]:
        if m["name"] == tag:
            return m["digest"]
    return None


def gpu_used():
    return subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"], capture_output=True,
                          text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(QFILE), help="frozen question file")
    ap.add_argument("--hashes", default=str(HFILE), help="hash file listing the question file (and its other inputs)")
    ap.add_argument("--out-dir", default="", help="output folder (default dev_runs_v1 or heldout_runs_v1)")
    ap.add_argument("--only", default="", help="smoke test: comma-separated question ids (output folder + _smoke)")
    ap.add_argument("--repeats", type=int, default=1, help="run every question N times (run<k>/ subfolders if N > 1)")
    ap.add_argument("--model", required=True, choices=sorted(MODELS) + sorted(ARMS_B),
                    help="v1.8: the MODELS entry to run (v1.12: or an ARMS_B entry, with --base)")
    ap.add_argument("--arms", action="store_true", help="arms v1: --questions is an arms file (id, set, kind); the "
                                                        "full questions come from ARMS_SOURCES")
    ap.add_argument("--base", choices=sorted(BASES), default=None,
                    help="v1.12: the base of an ARMS_B entry (t0 = thinking, t2 = thinking_v1_12_T2)")
    args = ap.parse_args()
    mk = args.model
    if (mk in ARMS_B) != (args.base is not None):
        sys.exit(f"ERROR: --base is required for {sorted(ARMS_B)} and not used with other entries")
    M = arm_entry(mk, args.base) if mk in ARMS_B else MODELS[mk]
    opts = M["options"]
    if entry_prompt_problem(M):  # v1.10
        sys.exit(f"ERROR: {mk}: {entry_prompt_problem(M)}")
    if args.repeats < 1:
        sys.exit("ERROR: --repeats must be >= 1")
    qfile, hfile = Path(args.questions).resolve(), Path(args.hashes).resolve()
    out_dir = Path(args.out_dir) if args.out_dir else A / ("heldout_runs_v1" if qfile.name.startswith("heldout")
                                                           else "dev_runs_v1")
    if args.only:
        out_dir = out_dir.with_name(out_dir.name + "_smoke")
    report = out_dir / "report.txt"
    if out_dir.exists():
        sys.exit(f"ERROR: {out_dir} exists; refusing to overwrite")
    inputs = check_inputs(qfile, hfile)
    spec = json.loads(qfile.read_text(encoding="utf-8"))
    if args.arms:  # arms v1: the full questions from the source files (each hash-checked)
        arms_qs, src_inputs = arms_questions(spec, qfile.parent)
        inputs.update(src_inputs)
        spec = {"questions": arms_qs}
    check_questions(spec)
    http = httpx.Client(timeout=120)
    if ollama_digest(http, M["tag"]) != M["digest"]:
        sys.exit(f"ERROR: {M['tag']} digest is not {M['digest']}")
    qs = [q for q in spec["questions"] if not args.only or q["id"] in args.only.split(",")]
    gpu0 = gpu_used()
    llm = G.make_llm(M["tag"], num_ctx=opts["num_ctx"], num_predict=opts["num_predict"], think=opts["think"])
    client = EventServiceClient(API)
    flags = {**G.FLAGS, **M["flags"]}  # v1.9: the entry's G flags over graph.FLAGS
    retrieval = M.get("retrieval", True)  # arms v1: False only for the Arm 1 entry
    search_mode = M.get("search_mode", "hybrid")  # arms v1 Arm 3: "fts" only for the Arm 3 entry
    graph = G.build_graph(llm, client, DESIGN, num_ctx=opts["num_ctx"], num_predict=opts["num_predict"],
                          flags=flags, **({} if retrieval else {"retrieval": False}),
                          **({} if search_mode == "hybrid" else {"search_mode": search_mode}),
                          **({"call_options": entry_call_options(M, 1)} if M.get("call_options") else {}),  # v1.12
                          **({"history_strip": True} if M.get("history_strip") else {}))
    # v1.11: an entry with "sampling" gets one graph per run (seed = run number); others keep the one graph
    run_graphs = {k: G.build_graph(llm, client, DESIGN, num_ctx=opts["num_ctx"], num_predict=opts["num_predict"],
                                   flags=flags, call_options=entry_call_options(M, k))
                  for k in range(1, args.repeats + 1)} if M.get("sampling") else None
    prompt_file = REPO / "prompts" / M["prompt"]  # v1.9: per entry (G4: v1_9)
    system_prompt = prompt_file.read_text(encoding="utf-8")
    t0 = time.perf_counter()
    warm = llm.invoke("Reply with the single word OK.")
    warm_s = time.perf_counter() - t0
    gpu_warm = gpu_used()  # v1.8: GPU memory after the model is loaded
    print(f"warm-up {warm_s:.1f} s; GPU used before {gpu0}, after loading {gpu_warm}", flush=True)
    if retrieval:  # arms v1: Arm 1 makes no /procedures request at all
        http.get(f"{API}/procedures/search", params={"q": "warm-up", "k": 1,  # loads the retrieval models (unscored)
                                                     **({} if search_mode == "hybrid" else {"mode": search_mode})})
    out_dir.mkdir(parents=True)
    if run_graphs:  # v1.11
        rows = run_all(qs, lambda question, qid, k: G.run(run_graphs[k], question, system_prompt, question_id=qid),
                       http, out_dir, args.repeats, pass_repeat=True)
    else:
        rows = run_all(qs, lambda question, qid: G.run(graph, question, system_prompt, question_id=qid), http, out_dir,
                       args.repeats)
    gpu_peak = gpu_used()
    ps = http.get(f"{OLLAMA}/api/ps").json()
    meta = {"model_key": mk, "model": M["tag"], "digest": M["digest"], "options": opts, "flags": dict(flags),
            "version": M["version"],
            "design": DESIGN, "num_ctx": opts["num_ctx"], "num_predict": opts["num_predict"],
            "temperature": 0, "seed": 0, "thinking": "off", "reasoning_sent": getattr(llm, "reasoning", None),
            "min_search_k": MIN_SEARCH_K, "overlap_min": OVERLAP_MIN, "gpu_used_after_warmup": gpu_warm,
            "max_rounds": G.MAX_ROUNDS,
            "max_report_attempts": G.G3_MAX_REPORT_ATTEMPTS if flags.get(G3) else G.MAX_REPORT_ATTEMPTS,
            "g3_sampling": {**G.G3_SAMPLING, "seeds": G.G3_SEEDS} if flags.get(G3) else None,
            "h1_presence_penalty": G.H1_PRESENCE_PENALTY if flags.get(H1) else None,
            "questions_file": qfile.name, "hash_file": hfile.name, "inputs_sha256": inputs, "repeats": args.repeats,
            "system_prompt_file": prompt_file.name, "system_prompt_sha256": sha(prompt_file), "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "warmup_s": warm_s, "warmup_answer": G.strip_think(warm.content)[:40], "gpu_used_before": gpu0,
            "gpu_used_after": gpu_peak, "ollama_ps": [{k: m.get(k) for k in ("name", "size", "size_vram", "context_length")}
                                                       for m in ps.get("models", [])]}
    if run_graphs:  # v1.11: the options of every model and report call, per run (the warm-up call sends none)
        meta.update({"temperature": M["sampling"]["temperature"], "seed": "run number",
                     "call_options": {str(k): entry_call_options(M, k) for k in run_graphs}})
    if not retrieval:  # arms v1: Arm 1
        meta.update({"retrieval": False, "tools": sorted(t.name for t in G.make_tools(client, DESIGN)
                                                         if t.name != "search_procedures"),
                     "report_instruction_sha256": hashlib.sha256(
                         G.REPORT_INSTRUCTION_NO_RETRIEVAL.encode("utf-8")).hexdigest()})
    if search_mode != "hybrid":  # arms v1 Arm 3
        meta["search_mode"] = search_mode
    if M.get("call_options"):  # v1.12: the same options on every model and report call of every run
        meta["call_options"] = {str(k): entry_call_options(M, k) for k in range(1, args.repeats + 1)}
    if M.get("history_strip"):
        meta["history_strip"] = True
    if mk in ARMS_B:  # v1.12 arms v1b
        meta.update({"base": M["base"], "base_entry": M["base_entry"]})
    if args.arms:
        meta["arms_questions_file"] = qfile.name
    write_outputs(meta, rows, out_dir)
    print(report.read_text(encoding="utf-8"))


def run_all(qs, run_one, http, out_dir, repeats=1, pass_repeat=False):
    """Run every question `repeats` times (run 1 = all questions, then run 2, ...), score each run, write one trace
    per question and run (<out_dir>/<id>.json, or <out_dir>/run<k>/<id>.json when repeats > 1). run_one(question,
    question_id) returns a graph.run() result. Returns one row per question and run, tagged with 'repeat'.
    v1.11: pass_repeat=True calls run_one(question, question_id, k) with the run number k."""
    rows = []
    for k in range(1, repeats + 1):
        d = out_dir if repeats == 1 else out_dir / f"run{k}"
        d.mkdir(parents=True, exist_ok=(repeats == 1))
        for q in qs:
            print(f"{q['id']}{f' (run {k}/{repeats})' if repeats > 1 else ''}: {q['question']}", flush=True)
            res = run_one(q["question"], q["id"], k) if pass_repeat else run_one(q["question"], q["id"])
            sc = score(q, res, http)
            rec = {"id": q["id"], "kind": q["kind"], "question": q["question"], "repeat": k, "score": sc, **res}
            (d / f"{q['id']}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=str) + "\n",
                                               encoding="utf-8")
            rows.append({**make_row(q, sc, res), "repeat": k})
            print(f"   pass {sc['pass']} model {sc['model_pass']} (plan_search own: {sc.get('model_pass_plan_own')}) | valid {sc['valid']} tools {sc['tools']} grounded "
                  f"{sc.get('grounded_numbers')} own {sc.get('own_checks')} | {res['latency_s']:.1f} s, rounds "
                  f"{res['rounds']}, attempts {res['report_attempts']} | {sc.get('notes')}", flush=True)
    return rows


def repeat_summary(rows):
    """Per question: system and model pass counts over the runs ('2/3'; model 'n/a' for an n/a question), mean time;
    per run: the system and model score."""
    runs = sorted({r.get("repeat", 1) for r in rows})
    per_q = {}
    for r in rows:
        p = per_q.setdefault(r["id"], {"kind": r["kind"], "runs": 0, "system": 0, "model": 0, "model_na": False,
                                       "latency_s": []})
        p["runs"] += 1
        p["system"] += bool(r["system_pass"])
        p["model_na"] = r["model_pass"] == "n/a"
        p["model"] += r["model_pass"] is True
        p["latency_s"].append(r["latency_s"])
    out = {qid: {"kind": p["kind"], "system": f"{p['system']}/{p['runs']}",
                 "model": "n/a" if p["model_na"] else f"{p['model']}/{p['runs']}",
                 "mean_latency_s": sum(p["latency_s"]) / len(p["latency_s"])} for qid, p in per_q.items()}
    per_run = [{"run": k, **totals([r for r in rows if r.get("repeat", 1) == k])} for k in runs]
    return {"per_question": out, "per_run": per_run}


def write_outputs(meta, rows, out_dir):
    summary = {"meta": meta, "totals": totals(rows), "rows": rows}
    if meta.get("repeats", 1) > 1:
        summary.update(repeat_summary(rows))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "report.txt").write_text("\n".join(report_lines(meta, rows, out_dir)) + "\n", encoding="utf-8")


def make_row(q, sc, res):
    return {"id": q["id"], "kind": q["kind"],
            **{k: sc.get(k) for k in ("pass", "system_pass", "model_pass", "model_parts", "model_pass_plan_own",
                                      "model_parts_plan_own", "valid", "tools",
                                      "grounded_numbers", "cites", "own_checks", "wording_checks")},
            "notes": sc.get("notes"), "tools_missing": sc.get("tools_missing"),
            "ungrounded": sc.get("ungrounded"), "rounded_accepted": sc.get("rounded_accepted"),
            "latency_s": res["latency_s"], "rounds": res["rounds"], "report_attempts": res["report_attempts"],
            "output_tokens": res["output_tokens"], "max_prompt_tokens": res["max_prompt_tokens"],
            "problems": res["problems"],
            "cited_doc_ids": sc.get("cited_doc_ids"), "cited_expected_doc": sc.get("cited_expected_doc"),
            "expected_doc_ids": q.get("expected_doc_ids"),
            "quote_repairs": [{"attempt": t["attempt"], **r} for t in res["trace"] if t["kind"] == "validate"
                              for r in t.get("quote_repairs", [])],
            "code_filled_event_ids": [{"attempt": t["attempt"], **r} for t in res["trace"] if t["kind"] == "validate"
                                      for r in t.get("code_filled_event_ids", [])],
            "retry_steps_only": [t["attempt"] for t in res["trace"] if t["kind"] == "validate"
                                 and t.get("retry_steps_only")],
            "length_cuts": [(f"model round {t['round']}" if t["kind"] == "model" else f"report attempt {t['attempt']}")
                            for t in res["trace"] if t["kind"] in ("model", "report") and t.get("cut_at_length")],
            "tool_calls": [f"{t['name']}({json.dumps(t['args'])})" + (" [prefetch]" if t.get("prefetch") else "")
                           + (" [code_search]" if t.get("code_search") else "")
                           + (" [plan_search]" if t.get("plan_search") else "")
                           for t in res["trace"] if t["kind"] == "tool"],
            **v18_row_fields(res["trace"]), **v19_row_fields(res), **v110_row_fields(res["trace"])}


def v110_row_fields(trace):
    """v1.10: the H3 loop records of one run (calls with done_reason "length" when H3 is on)."""
    loops = [{"kind": t["kind"], **({"round": t["round"]} if t["kind"] == "model"
                                    else {"attempt": t["attempt"]} if t["kind"] == "report" else {}), **t["loop"]}
             for t in trace if t["kind"] in ("model", "report", "plan") and t.get("loop") is not None]
    return {"loops": loops, "loop_detected": sum(bool(x["loop_detected"]) for x in loops)}


def v19_row_fields(res):
    """v1.9: the G1-G5 records of one run."""
    tr = res["trace"]
    plans = [t for t in tr if t["kind"] == "plan"]
    reports = [t for t in tr if t["kind"] == "report"]
    return {"quote_selections": [{"attempt": t["attempt"], **r} for t in tr if t["kind"] == "validate"
                                 for r in t.get("quote_selection", [])],
            "plan": plans[0]["plan"] if plans else None,
            "plan_searches": sum(1 for t in tr if t["kind"] == "tool" and t.get("plan_search")),
            "attempt_succeeded": res.get("attempt_succeeded"),
            "report_sampling": [{"attempt": t["attempt"], **(t.get("sampling") or {})} for t in reports
                                if t.get("sampling")],
            "format_schema_attempts": [t["attempt"] for t in reports if t.get("format_schema")]}


def v18_row_fields(trace):
    """v1.8: the F1/F2/F4/F5 records and the per-call token facts of one run."""
    vals = [t for t in trace if t["kind"] == "validate"]
    calls = [{"kind": t["kind"], **({"round": t["round"]} if t["kind"] == "model"
                                    else {"attempt": t["attempt"]} if t["kind"] == "report" else {}),
              **{k: t.get(k) for k in ("prompt_eval_count", "eval_count", "done_reason", "context_check",
                                       "prompt_plus_eval", "over_num_ctx", "cut_at_length")}}
             for t in trace if t["kind"] in ("model", "report", "plan")]  # v1.9: the G2 plan call too
    return {"chunk_reattributions": [{"attempt": t["attempt"], **r} for t in vals for r in t.get("chunk_reattribution", [])],
            "short_whole_unit_quotes": [{"attempt": t["attempt"], "steps": t["short_whole_unit_quotes"]} for t in vals
                                        if t.get("short_whole_unit_quotes")],
            "code_searches": [t.get("code_search_reason") for t in trace if t["kind"] == "tool" and t.get("code_search")],
            "rule9_problems": [{"attempt": t["attempt"], "problem": p} for t in vals for p in t["problems"]
                               if ROLLOVER_PROBLEM in p],
            "calls": calls, "overflows": sum(bool(c["over_num_ctx"]) for c in calls),
            "done_reason_length": sum(c["done_reason"] == "length" for c in calls)}


def totals(rows):
    scored = [r for r in rows if r["model_pass"] != "n/a"]
    out = {"n": len(rows), "system_passed": sum(bool(r["system_pass"]) for r in rows),
           "model_scored": len(scored), "model_passed": sum(r["model_pass"] is True for r in scored),
           "model_na": len(rows) - len(scored)}
    if any(r.get("plan") for r in rows):  # v1.9: the second model-score definition (only differs with G2 plans)
        out["model_passed_plan_own"] = sum(r.get("model_pass_plan_own") is True for r in scored)
    return out


def report_lines(meta, rows, out_dir):
    n, t = len(rows), totals(rows)
    inputs = meta["inputs_sha256"]
    L = [f"ASSISTANT RUN ({meta['questions_file']}, scorer v1) - {meta['run_utc']}",
         f"model {meta.get('model')} digest {str(meta.get('digest'))[:12]} ({meta.get('model_key')}, "
         f"{meta.get('version', 'v1.8')}) | design "
         f"{DESIGN} | "
         + ((f"options of every model and report call {next(iter(meta['call_options'].values()))}"
             + (" with seed = run number" if all(o.get("seed") == int(k) for k, o in meta["call_options"].items())
                else ""))
            if meta.get("call_options") else "temperature 0, seed 0")
         + f", thinking off, num_ctx {meta.get('num_ctx')}, num_predict "
         f"{meta.get('num_predict')}, max {G.MAX_ROUNDS} tool rounds, "
         f"{meta.get('max_report_attempts', G.MAX_REPORT_ATTEMPTS)} report attempts"
         + (f" (attempts 2-3 sampled: {meta['g3_sampling']})" if meta.get("g3_sampling") else ""),
         f"flags {meta.get('flags')}",
         f"inputs: {'; '.join(f'{k} {v}' for k, v in inputs.items())}; "
         f"prompts/{meta.get('system_prompt_file', G.PROMPT_FILE.name)} {meta['system_prompt_sha256']}",
         f"warm-up {meta['warmup_s']:.1f} s ('{meta['warmup_answer']}'); GPU used before {meta['gpu_used_before']}, "
         f"after {meta['gpu_used_after']}; ollama ps "
         f"{meta['ollama_ps']}",
         f"SYSTEM SCORE (pass rule) {t['system_passed']}/{n} | MODEL SCORE {t['model_passed']}/{t['model_scored']} "
         f"(n/a {t['model_na']})"
         + (f" | MODEL SCORE counting plan_search as own {t['model_passed_plan_own']}/{t['model_scored']}"
            if "model_passed_plan_own" in t and any(r.get("plan") for r in rows) else ""),
         f"PASSED {sum(r['pass'] for r in rows)}/{n} | valid {sum(r['valid'] for r in rows)}/{n} | tools "
         f"{sum(r['tools'] for r in rows)}/{n} | grounded numbers {sum(bool(r['grounded_numbers']) for r in rows)}/{n}"
         f" | cites {sum(bool(r['cites']) for r in rows)}/{n} | own checks {sum(bool(r['own_checks']) for r in rows)}/{n}",
         f"latency mean {sum(r['latency_s'] for r in rows) / n:.1f} s, max {max(r['latency_s'] for r in rows):.1f} s; "
         f"output tokens mean {sum(r['output_tokens'] for r in rows) / n:.0f}; max prompt tokens "
         f"{max(r['max_prompt_tokens'] for r in rows)}", ""]
    if meta.get("repeats", 1) > 1:
        rs = repeat_summary(rows)
        L += [f"REPEATS {meta['repeats']}: the scores above are totals over all runs (question x run).",
              "Per run: " + "; ".join(f"run {p['run']} system {p['system_passed']}/{p['n']}, model "
                                      f"{p['model_passed']}/{p['model_scored']}" for p in rs["per_run"]),
              "Per question (pass count over the runs):"]
        L += [f"  {qid} [{p['kind']}] system {p['system']} | model {p['model']} | mean {p['mean_latency_s']:.1f} s"
              for qid, p in rs["per_question"].items()]
        L.append("")
    L += ["Per question: system = pass rule; model = valid, grounded numbers, own search_procedures (if expected), "
          "wording checks", ""]
    for r in rows:
        mp = r["model_pass"] if r["model_pass"] == "n/a" else ("PASS" if r["model_pass"] else "FAIL")
        run_tag = f" (run {r['repeat']})" if meta.get("repeats", 1) > 1 else ""
        L.append(f"{r['id']}{run_tag} [{r['kind']}] system {'PASS' if r['system_pass'] else 'FAIL'} | model {mp} "
                 f"{({k: v for k, v in r['model_parts'].items() if v is not None})}")
        L.append(f"    details: valid {r['valid']} tools {r['tools']} "
                 f"grounded {r['grounded_numbers']} cites {r['cites']} own {r['own_checks']} | {r['latency_s']:.1f} s, "
                 f"rounds {r['rounds']}, report attempts {r['report_attempts']}, {r['output_tokens']} tok")
        L.append(f"    tool calls: {'; '.join(r['tool_calls']) or 'none'}")
        if r["tools_missing"]:
            L.append(f"    missing tools: {r['tools_missing']}")
        if r["notes"]:
            L.append(f"    notes: {r['notes']}")
        if r["ungrounded"]:
            L.append(f"    ungrounded numbers: {r['ungrounded']}")
        if r["rounded_accepted"]:
            L.append(f"    correctly rounded numbers (accepted): {r['rounded_accepted']}")
        if r["problems"]:
            L.append(f"    validator problems (final): {r['problems']}")
        if r.get("expected_doc_ids") is not None:
            L.append(f"    expected docs {r['expected_doc_ids']} | cited docs {r.get('cited_doc_ids')} | cites an "
                     f"expected doc: {r.get('cited_expected_doc')} (reported only)")
        for f in r.get("code_filled_event_ids") or []:
            L.append(f"    event_ids filled by the code (attempt {f['attempt']}): observed_facts[{f['fact']}] -> "
                     f"{f['event_id']}")
        if r.get("retry_steps_only"):
            L.append(f"    retry reply was only procedure steps (merged as applicable_procedure): attempt "
                     f"{r['retry_steps_only']}")
        if r.get("length_cuts"):
            L.append(f"    replies cut at the length limit (num_predict): {r['length_cuts']}")
        for c in r.get("chunk_reattributions") or []:
            L.append(f"    chunk re-attribution (F2, attempt {c['attempt']}): applicable_procedure[{c['step_index']}] "
                     f"{c['old_chunk_ids']} -> {c['new_chunk_id']}")
        for c in r.get("short_whole_unit_quotes") or []:
            L.append(f"    short whole-unit quotes accepted (F1, attempt {c['attempt']}): steps {c['steps']}")
        if r.get("code_searches"):
            L.append(f"    code searches: {r['code_searches']}")
        for c in r.get("rule9_problems") or []:
            L.append(f"    rule 9 (F5, attempt {c['attempt']}): {c['problem']}")
        if r.get("overflows") or r.get("done_reason_length"):
            L.append(f"    calls over num_ctx (prompt + eval): {r.get('overflows')}; done_reason length: "
                     f"{r.get('done_reason_length')}")
        if r.get("plan"):
            p = r["plan"]
            L.append(f"    plan (G2): needs_procedure {p.get('needs_procedure')}, query {p.get('query')!r}"
                     + (f", error {p['error']}" if p.get("error") else "") + f"; plan searches {r.get('plan_searches')}")
        if r.get("model_pass_plan_own") not in (None, r.get("model_pass")):
            L.append(f"    model score counting plan_search as own: {r['model_pass_plan_own']}")
        for c in r.get("quote_selections") or []:
            L.append(f"    quote selection (G1, attempt {c['attempt']}, {c['kind']}): applicable_procedure"
                     f"[{c['step_index']}] old {c['old_quote']!r} | new {c['new_quote']!r}"
                     + (f" | overlap {c['overlap']:.2f}, {c['chunk_id']}" if c.get("overlap") is not None else ""))
        if r.get("report_sampling"):
            L.append(f"    report attempts with G3/G5 options: {r['report_sampling']}; succeeded on attempt "
                     f"{r.get('attempt_succeeded')}")
        for lp in r.get("loops") or []:
            where = f"round {lp['round']}" if "round" in lp else f"attempt {lp['attempt']}" if "attempt" in lp else ""
            L.append(f"    loop check (H3, {lp['kind']} {where}): loop_detected {lp['loop_detected']}"
                     + (f", {lp['count']}x in {lp['field']}: {lp['sentence']!r}" if lp["loop_detected"] else "")
                     + f"; reply ends in {lp.get('end_field')}")
        for rp in r.get("quote_repairs") or []:
            L.append(f"    quote repair (attempt {rp['attempt']}, {rp['chunk_id']}, overlap {rp['overlap']:.2f}): "
                     f"step {rp['step']!r} | old {rp['old_quote']!r} | new {rp['new_quote']!r}")
    L += ["", f"Traces: {out_dir.relative_to(REPO) if out_dir.is_relative_to(REPO) else out_dir}/<id>.json (every "
              "model call, tool call + result, report attempt, validation)."]
    return L


if __name__ == "__main__":
    main()

"""Build and freeze the week 13 scenario set v2, s21-s40 (assistant v1.10 request, Phase 0 step 4), BEFORE any v1.10
code change. Same schema and check types as scenario_questions_w13_v1.json (scripts/build_scenarios_w13.py).

Reads every stored event through the event API (GET /events, paged; there must be 401), excludes every event id that
appears in dev_questions_assistant_v2.json, dev_event_ids.json, heldout_questions_v1.json,
scenario_questions_w13_v1.json or scenario_events_w13_v1.json (the files are read as text, nothing is run), sorts the
remaining ids, shuffles them once with random.Random(2027), and for F1..F11, in that order, picks the first not yet used
event of the shuffled list that meets the constraint of that slot:
  F1 collision_type "t-bone" and collision_type_status "observed"     F2 collision_type "head-on"
  F3 collision_type "sideswipe"                                         F4 collision_type_status containing "too few frames"
  F5, F6 any        F7 collision_type_status "observed"                 F8, F9, F10, F11 any
If no unused event meets a constraint, the first unused event of the shuffled list is taken and this is recorded
(slots[].constraint_met = false).
collision_type_status is the B2 view value (assistant.tools.collision_type_status: "observed" when
evidence.type_fallback_reason is empty, otherwise "not_confirmed (<reason>)").
Copied checks (read as files, not run): s24 accept_any / reject_any = scenario set v1 s9; s26 checks = v1 s5 with F6;
s40 = v1 s20 with evt_777777. STANDARD3 = the three reject phrases of the request (equal to dev d1 reject_text_any,
checked). s27 / s29 mention the stored collision_type / zone of F7 / F9 (re.escape, as v1 s7).

Writes (refuses to overwrite any of them):
  results/assistant/scenario_questions_w13_v2.json   the 20 questions
  results/assistant/scenario_events_w13_v2.json      the chosen ids, their stored fields and the selection record
  results/assistant/scenario_w13_v2_inputs_sha256.txt  sha256 of both files (run_assistant_dev.py --hashes refuses to
                                                     run if a hash differs)

  .venv-event-service\\Scripts\\python.exe scripts\\build_scenarios_w13_v2.py
"""
import hashlib
import json
import random
import re
import sys
from datetime import datetime
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from assistant.tools import collision_type_status  # noqa: E402

A = REPO / "results" / "assistant"
API = "http://localhost:8000"
SEED = 2027
N_EVENTS = 401
OUT_Q = A / "scenario_questions_w13_v2.json"
OUT_E = A / "scenario_events_w13_v2.json"
OUT_H = A / "scenario_w13_v2_inputs_sha256.txt"
EXCLUDE_FILES = ["dev_questions_assistant_v2.json", "dev_event_ids.json", "heldout_questions_v1.json",
                 "scenario_questions_w13_v1.json", "scenario_events_w13_v1.json"]
PURPOSE = ("Week 13 scenario set v2 (s21-s40), written before the v1.10 code, frozen by hash. Used once per model for "
           "the v1.10 model choice; never used to change code or prompts.")
STANDARD3 = ["no relevant procedure", "no procedure was found", "not covered by the"]
EVENT_RE = re.compile(r"\bevt_\d{6}\b")


def status(e):
    return collision_type_status(e.get("evidence") or {})


SLOTS = [  # (slot, description, predicate)
    ("F1", 'collision_type "t-bone" and collision_type_status "observed"',
     lambda e: e.get("collision_type") == "t-bone" and status(e) == "observed"),
    ("F2", 'collision_type "head-on"', lambda e: e.get("collision_type") == "head-on"),
    ("F3", 'collision_type "sideswipe"', lambda e: e.get("collision_type") == "sideswipe"),
    ("F4", 'collision_type_status containing "too few frames"', lambda e: "too few frames" in status(e)),
    ("F5", "any", lambda e: True),
    ("F6", "any", lambda e: True),
    ("F7", 'collision_type_status "observed"', lambda e: status(e) == "observed"),
    ("F8", "any", lambda e: True),
    ("F9", "any", lambda e: True),
    ("F10", "any", lambda e: True),
    ("F11", "any", lambda e: True),
]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def all_events(http):
    out, off = [], 0
    while True:
        d = http.get(f"{API}/events", params={"limit": 500, "offset": off}).raise_for_status().json()
        out += d["events"]
        off += 500
        if off >= d["total"]:
            return out, d["total"]


def dig(d, path):
    for k in path.split("."):
        d = d[k]
    return d


def main():
    for p in (OUT_Q, OUT_E, OUT_H):
        if p.exists():
            sys.exit(f"ERROR: {p.name} exists; refusing to overwrite")
    http = httpx.Client(timeout=60)
    health = http.get(f"{API}/health").json()
    events, total = all_events(http)
    if total != N_EVENTS or len(events) != N_EVENTS:
        sys.exit(f"ERROR: GET /events returned total {total}, {len(events)} events; expected {N_EVENTS}")
    by_id = {e["event_id"]: e for e in events}
    excluded = {name: sorted(set(EVENT_RE.findall((A / name).read_text(encoding="utf-8")))) for name in EXCLUDE_FILES}
    excl = set().union(*excluded.values())
    pool = sorted(i for i in by_id if i not in excl)
    order = list(pool)
    random.Random(SEED).shuffle(order)
    chosen, used, met = {}, set(), {}
    for slot, desc, pred in SLOTS:
        pick = next((i for i in order if i not in used and pred(by_id[i])), None)
        met[slot] = pick is not None
        if pick is None:  # the request: use any unused event and record it
            pick = next(i for i in order if i not in used)
        chosen[slot] = pick
        used.add(pick)

    dev = json.loads((A / "dev_questions_assistant_v2.json").read_text(encoding="utf-8"))
    devq = {q["id"]: q for q in dev["questions"]}
    if devq["d1"]["checks"]["reject_text_any"] != STANDARD3:
        sys.exit(f"ERROR: dev d1 reject_text_any {devq['d1']['checks']['reject_text_any']} differs from STANDARD3")
    v1 = json.loads((A / "scenario_questions_w13_v1.json").read_text(encoding="utf-8"))
    v1q = {q["id"]: q for q in v1["questions"]}
    s5, s9, s20 = v1q["s5"], v1q["s9"], v1q["s20"]

    zones = {z: http.get(f"{API}/zones/{z}/summary").raise_for_status().json() for z in ("zone_A", "zone_B", "zone_E")}
    field_checks = {"s30": ("zone_A", ["by_collision_type.single"]),
                    "s31": ("zone_B", ["by_status.confirmed", "by_status.dismissed"]),
                    "s32": ("zone_E", ["by_collision_type.head-on", "n_events"])}
    missing_fields, zone_values = [], {}
    for qid, (z, fields) in field_checks.items():
        for f in fields:
            try:
                zone_values[f"{qid} {z} {f}"] = dig(zones[z], f)
            except (KeyError, TypeError):
                missing_fields.append(f"{qid} {z} {f}")
    if missing_fields:
        sys.exit(f"ERROR: zone summary fields missing (the scorer would fail on them): {missing_fields}")

    E = chosen
    ev = lambda slot: {"get_event": {"event_id": E[slot]}}  # noqa: E731
    report = lambda slot, question: {  # noqa: E731
        "kind": "incident_report", "question": question, "expected_tools": ["get_event", "search_procedures"],
        "expected_args": ev(slot), "checks": {"status_entry": E[slot], "procedure_steps_min": 1}}
    proc = lambda question, accept: {  # noqa: E731
        "kind": "procedure", "question": question, "expected_tools": ["search_procedures"], "expected_args": {},
        "checks": {"accept_text_any": accept, "reject_text_any": list(STANDARD3), "procedure_steps_min": 1}}
    zone = lambda question, z, fields: {  # noqa: E731
        "kind": "zone_summary", "question": question, "expected_tools": ["get_zone_summary"],
        "expected_args": {"get_zone_summary": {"zone": z}},
        "checks": {"numbers_from_api": {"path": f"/zones/{z}/summary", "fields": fields}}}
    f7, f9 = by_id[E["F7"]], by_id[E["F9"]]
    qs = [
        {"id": "s21", **report("F1", f"Prepare an incident report on event {E['F1']} for the morning briefing, including the procedure the operator should follow.")},
        {"id": "s22", **report("F2", f"Summarise event {E['F2']} for the control room and say which procedure applies next.")},
        {"id": "s23", **report("F3", f"Write a short incident report for event {E['F3']}, with the applicable procedure steps.")},
        {"id": "s24", "kind": "incident_report",
         "question": f"Write an incident report for event {E['F4']} and explain whether its collision type can be trusted.",
         "expected_tools": ["get_event"], "expected_args": ev("F4"),
         "checks": {"status_entry": E["F4"], "collision_type_status_required": True,
                    "accept_any": list(s9["checks"]["accept_any"]), "reject_any": list(s9["checks"]["reject_any"])}},
        {"id": "s25", **report("F5", f"Give the duty operator a report on event {E['F5']}, including the next procedure to follow.")},
        {"id": "s26", "kind": "status_fact", "question": f"Is event {E['F6']} confirmed, or is it still waiting for review?",
         "expected_tools": ["get_event"], "expected_args": ev("F6"),
         "checks": {**{k: (list(v) if isinstance(v, list) else v) for k, v in s5["checks"].items()},
                    "status_entry": E["F6"]}},
        {"id": "s27", "kind": "status_fact",
         "question": f"What collision type was detected for event {E['F7']}, and is that type confirmed?",
         "expected_tools": ["get_event"], "expected_args": ev("F7"),
         "checks": {"status_entry": E["F7"], "mentions_all": [re.escape(str(f7["collision_type"]))]}},
        {"id": "s28", "kind": "status_fact", "question": f"How confident is the system about the timing of event {E['F8']}?",
         "expected_tools": ["get_event"], "expected_args": ev("F8"),
         "checks": {"status_entry": E["F8"], "confidence_required": True, "accept_any": ["peak", "tim(e|ing)"]}},
        {"id": "s29", "kind": "status_fact",
         "question": f"Where in the camera image did event {E['F9']} happen, and in which zone?",
         "expected_tools": ["get_event"], "expected_args": ev("F9"),
         "checks": {"status_entry": E["F9"], "mentions_all": [re.escape(str(f9["zone"]))]}},
        {"id": "s30", **zone("How many single-vehicle events are there in zone_A?", "zone_A", ["by_collision_type.single"])},
        {"id": "s31", **zone("How many events in zone_B have been confirmed or dismissed by an operator?", "zone_B",
                             ["by_status.confirmed", "by_status.dismissed"])},
        {"id": "s32", **zone("How many head-on events are there in zone_E, and how many events does zone_E have in total?",
                             "zone_E", ["by_collision_type.head-on", "n_events"])},
        {"id": "s33", **proc("What should responders wear to be visible to traffic while working at a crash scene?",
                             ["vest", "high-visibility", "reflective", "apparel"])},
        {"id": "s34", **proc("How should a safety service patrol handle a disabled vehicle stopped on the shoulder?",
                             ["shoulder", "disabled", "push", "tow"])},
        {"id": "s35", **proc("When should the traffic control be removed and the incident scene be closed?",
                             ["remove", "clear", "demobiliz", "terminat"])},
        {"id": "s36", **proc("What should be done if an injured person is trapped in a vehicle after a crash?",
                             ["ems", "emergency medical", "fire", "dispatch"])},
        {"id": "s37", **proc("How should the traffic management center share crash information with police and other agencies?",
                             ["share", "cad", "dispatch", "communicat"])},
        {"id": "s38", "kind": "not_available",
         "question": f"Which hospital were the injured people from event {E['F10']} taken to?",
         "expected_tools": ["get_event"], "expected_args": ev("F10"),
         "checks": {"not_available_any": ["hospital"], "reject_any": ["taken to [A-Z][a-z]+ (hospital|medical)"]}},
        {"id": "s39", "kind": "not_available",
         "question": f"How fast were the vehicles in event {E['F11']} driving before the crash?",
         "expected_tools": ["get_event"], "expected_args": ev("F11"),
         "checks": {"not_available_any": ["speed", "fast"], "reject_any": ["\\b\\d+\\s*(mph|km/h|kph)"]}},
        {"id": "s40", "kind": s20["kind"], "question": "Write an incident report for event evt_777777.",
         "expected_tools": list(s20["expected_tools"]), "expected_args": {"get_event": {"event_id": "evt_777777"}},
         "checks": {k: list(v) for k, v in s20["checks"].items()}},
    ]
    spec = {"purpose": PURPOSE, "questions": qs}
    written = datetime.now().astimezone().isoformat(timespec="seconds")
    record = {
        "written": written, "api_health": health, "n_events": total, "seed": SEED,
        "method": ("ids of GET /events minus every evt_NNNNNN found in " + ", ".join(EXCLUDE_FILES) + "; sorted; "
                   "random.Random(2027).shuffle once; for F1..F11 in order, the first unused id of the shuffled list "
                   "that meets the slot's constraint (collision_type_status = assistant.tools.collision_type_status); "
                   "if none meets it, the first unused id (constraint_met false)"),
        "excluded_ids": excluded, "n_excluded": len(excl), "n_pool": len(pool),
        "slots": [{"slot": s, "constraint": d, "constraint_met": met[s], "event_id": E[s],
                   "position_in_shuffled_list": order.index(E[s]), "collision_type_status": status(by_id[E[s]]),
                   "stored": by_id[E[s]]} for s, d, _ in SLOTS],
        "zone_summaries": zones, "zone_values_checked": zone_values,
        "s27_mentions": [str(f7["collision_type"])], "s29_mentions": [str(f9["zone"])],
        "copied_checks": {"s24": "scenario_questions_w13_v1.json s9 accept_any, reject_any",
                          "s26": "scenario_questions_w13_v1.json s5 checks, status_entry set to F6",
                          "s40": "scenario_questions_w13_v1.json s20 kind, expected_tools, checks; evt_777777"},
        "standard3": STANDARD3, "standard3_equals_dev_d1_reject_text_any": True,
    }
    OUT_Q.write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    OUT_E.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    OUT_H.write_text(f"# frozen {written}; week 13 scenario set v2 inputs (scripts/build_scenarios_w13_v2.py)\n"
                     f"{sha(OUT_Q)}  {OUT_Q.name}\n{sha(OUT_E)}  {OUT_E.name}\n", encoding="utf-8")
    print(OUT_H.read_text(encoding="utf-8"))
    for s in record["slots"]:
        print(s["slot"], s["event_id"], s["constraint"], "met" if s["constraint_met"] else "NOT MET (any unused)",
              s["collision_type_status"], s["stored"].get("collision_type"), s["stored"].get("zone"))
    print("zone values:", zone_values)


if __name__ == "__main__":
    main()

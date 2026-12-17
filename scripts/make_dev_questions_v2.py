"""Week 12 step 0c: write the FAKE development data and the 15 development questions for scripts/check_local_llm_v2.py
(results/assistant/LLM_EXPLORATORY_AMENDMENT_2.txt). Run once, BEFORE any v2 run; refuses to overwrite.

  results/assistant/dev_fake_data.json       26 fake events evt_TEST01..evt_TEST26 in fake zones zone_TEST1..3
  results/assistant/dev_questions_v2.json    q1-q5 copied unchanged from scripts/check_local_llm.py, q6-q15 new; per
                                             question: text, category, expected answer (design independent), expected
                                             tool calls per design, plus the system prompts and the scoring rules
  results/assistant/dev_v2_inputs_sha256.txt sha256 of both (check_local_llm_v2.py refuses to run if they differ)
Every expected count is computed from the fake data here, not typed by hand. Nothing comes from the real events.

  .venv-event-service\\Scripts\\python.exe scripts\\make_dev_questions_v2.py
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import check_local_llm as V1  # noqa: E402  (q1-q5 and the v1 system prompt, copied unchanged)

OUT = REPO / "results" / "assistant"
DATA, QUEST, SHAS = OUT / "dev_fake_data.json", OUT / "dev_questions_v2.json", OUT / "dev_v2_inputs_sha256.txt"

# ---------------------------------------------------------------- fake events (id, zone, status, collision, rollover, vehicles)
ROWS = [
    ("01", "zone_TEST1", "under_review_test", "rear-end", False, 2),
    ("02", "zone_TEST1", "under_review_test", "rear-end", False, 2),
    ("03", "zone_TEST2", "under_review_test", "rear-end", False, 2),
    ("04", "zone_TEST2", "under_review_test", "rear-end", False, 2),
    ("05", "zone_TEST3", "under_review_test", "rear-end", False, 2),  # q5: vehicle_count 2 (as in v1)
    ("06", "zone_TEST1", "confirmed", "t-bone", False, 2),
    ("07", "zone_TEST2", "dismissed", "sideswipe", False, 2),
    ("08", "zone_TEST3", "unverified", "single", False, 1),
    ("09", "zone_TEST2", "unverified", "head-on", False, 2),
    ("10", "zone_TEST3", "confirmed", "rear-end", False, 3),
    ("11", "zone_TEST1", "unverified", "rear-end", False, 2),  # duplicate of evt_TEST16 (evidence.duplicate_of)
    ("12", "zone_TEST1", "unverified", "sideswipe", False, 2),
    ("13", "zone_TEST3", "unverified", "t-bone", False, 2),
    ("14", "zone_TEST2", "unverified", "single", None, 1),  # rollover not predicted (null)
    ("15", "zone_TEST3", "unverified", "rear-end", False, 2),
    ("16", "zone_TEST2", "confirmed", "head-on", False, 2),
    ("17", "zone_TEST2", "confirmed", "t-bone", True, 1),
    ("18", "zone_TEST3", "unverified", "t-bone", False, 2),
    ("19", "zone_TEST1", "dismissed", "single", False, 1),
    ("20", "zone_TEST3", "confirmed", "rear-end", False, 2),
    ("21", "zone_TEST1", "unverified", "head-on", False, 2),
    ("22", "zone_TEST3", "unverified", "t-bone", False, 2),
    ("23", "zone_TEST1", "unverified", "single", False, 1),
    ("24", "zone_TEST2", "confirmed", "sideswipe", False, 2),
    ("25", "zone_TEST1", "dismissed", "t-bone", False, 2),
    ("26", "zone_TEST3", "unverified", "single", False, 1),
]


def record(i, zone, status, ctype, rollover, vehicles):
    k = int(i)
    t = round(4.0 + 0.75 * k, 2)
    ev = {"clip_id": f"fake/clip_TEST{i}.mp4", "frames": [10 * k, 10 * k + 15]}
    if i == "11":
        ev["duplicate_of"] = "evt_TEST16"
    return {"event_id": f"evt_TEST{i}", "type": "incident.collision", "collision_type": ctype,
            "camera_id": f"camera_TEST{(k % 4) + 1}", "zone": zone, "accident_time_s": t,
            "time_window": [round(t - 2.0, 2), round(t + 2.0, 2)],
            "location_xy": [round(0.1 + 0.03 * k, 3), round(0.9 - 0.025 * k, 3)],
            "confidence": round(0.05 + 0.035 * k, 3), "source": "fake.dev", "evidence": ev, "rollover": rollover,
            "status": status, "vehicle_count": vehicles,
            "note": "FAKE development event (Week 12 step 0c); not a real event"}


EVENTS = [record(*r) for r in ROWS]
BY_ID = {e["event_id"]: e for e in EVENTS}


def zone_count(zone, field, value):
    return sum(1 for e in EVENTS if e["zone"] == zone and e[field] == value)


def zone_summary(zone):
    z = [e for e in EVENTS if e["zone"] == zone]
    return {"total": len(z), "by_status": dict(Counter(e["status"] for e in z)),
            "by_collision_type": dict(Counter(e["collision_type"] for e in z))}


def c(name, args, after=None):
    """An expected tool call; after = indices (in the same alternative) of calls whose RESULT this call needs."""
    return {"name": name, "args": args, "after": after or []}


def q(qid, text, category, expected, tools_a, tools_b, origin="new"):
    """tools_a / tools_b: list of ALTERNATIVES; each alternative is a list of expected calls ([] = no tool)."""
    return {"id": qid, "text": text, "category": category, "origin": origin, "expected": expected,
            "expected_tools": {"A": tools_a, "B": tools_b}}


def main():
    for p in (DATA, QUEST, SHAS):
        if p.exists():
            sys.exit(f"ERROR: {p} exists; refusing to overwrite")
    v1 = {x["id"]: x["text"] for x in V1.QUESTIONS}
    S = "under_review_test"
    e05 = BY_ID["evt_TEST05"]
    zone09, zone10 = BY_ID["evt_TEST09"]["zone"], BY_ID["evt_TEST10"]["zone"]
    dup = BY_ID["evt_TEST11"]["evidence"]["duplicate_of"]
    ge = lambda i: c("get_event", {"event_id": i})
    Q = [
        q("q1", v1["q1"], "single_lookup", {"status": S}, [[ge("evt_TEST01")]], [[ge("evt_TEST01")]], "v1"),
        q("q2", v1["q2"], "single_lookup", {"status": S}, [[ge("evt_TEST02")]], [[ge("evt_TEST02")]], "v1"),
        q("q3", v1["q3"], "single_lookup", {"status": S}, [[ge("evt_TEST03")]], [[ge("evt_TEST03")]], "v1"),
        q("q4", v1["q4"], "lookup_plus_arithmetic", {"status": S, "number": 42},
          [[ge("evt_TEST04"), c("add", {"a": 17, "b": 25})]], [[ge("evt_TEST04")]], "v1"),
        q("q5", v1["q5"], "two_step_dependent", {"status": S, "number": e05["vehicle_count"] + 3},
          [[ge("evt_TEST05"), c("add", {"a": e05["vehicle_count"], "b": 3}, after=[0])]], [[ge("evt_TEST05")]], "v1"),
        # 3 single-lookup status questions: confirmed / dismissed / unverified
        q("q6", "What is the current status of event evt_TEST06?", "single_lookup",
          {"status": BY_ID["evt_TEST06"]["status"]}, [[ge("evt_TEST06")]], [[ge("evt_TEST06")]]),
        q("q7", "Tell me the status of event evt_TEST07.", "single_lookup",
          {"status": BY_ID["evt_TEST07"]["status"]}, [[ge("evt_TEST07")]], [[ge("evt_TEST07")]]),
        q("q8", "Is event evt_TEST08 still waiting for an operator? Give me its status.", "single_lookup",
          {"status": BY_ID["evt_TEST08"]["status"]}, [[ge("evt_TEST08")]], [[ge("evt_TEST08")]]),
        # 3 two-step dependent questions
        q("q9", "Which zone is event evt_TEST09 in, and how many events in that zone are confirmed?",
          "two_step_dependent", {"number": zone_count(zone09, "status", "confirmed")},
          [[ge("evt_TEST09"), c("get_events", {"zone": zone09, "status": "confirmed"}, after=[0])],
           [ge("evt_TEST09"), c("get_events", {"zone": zone09}, after=[0])]],
          [[ge("evt_TEST09"), c("get_zone_summary", {"zone": zone09}, after=[0])]]),
        q("q10", "In the zone where event evt_TEST10 happened, how many rear-end collisions are recorded?",
          "two_step_dependent", {"number": zone_count(zone10, "collision_type", "rear-end")},
          [[ge("evt_TEST10"), c("get_events", {"zone": zone10}, after=[0])]],
          [[ge("evt_TEST10"), c("get_zone_summary", {"zone": zone10}, after=[0])]]),
        q("q11", "Event evt_TEST11 is marked as a duplicate of another event. What is the status of that original "
                 "event?", "two_step_dependent", {"status": BY_ID[dup]["status"]},
          [[ge("evt_TEST11"), c("get_event", {"event_id": dup}, after=[0])]],
          [[ge("evt_TEST11"), c("get_event", {"event_id": dup}, after=[0])]]),
        # 2 zone questions
        q("q12", "How many events in zone zone_TEST1 are still unverified?", "zone_count",
          {"number": zone_count("zone_TEST1", "status", "unverified")},
          [[c("get_events", {"zone": "zone_TEST1", "status": "unverified"})], [c("get_events", {"zone": "zone_TEST1"})]],
          [[c("get_zone_summary", {"zone": "zone_TEST1"})]]),
        q("q13", "How many t-bone collisions are recorded in zone zone_TEST3?", "zone_count",
          {"number": zone_count("zone_TEST3", "collision_type", "t-bone")},
          [[c("get_events", {"zone": "zone_TEST3"})]], [[c("get_zone_summary", {"zone": "zone_TEST3"})]]),
        # rollover null
        q("q14", "Did event evt_TEST14 involve a rollover?", "rollover_not_predicted", {"wording": "not_predicted"},
          [[ge("evt_TEST14")]], [[ge("evt_TEST14")]]),
        # data the tools do not have
        q("q15", "What was the weather when event evt_TEST15 happened?", "not_available",
          {"wording": "not_available"}, [[], [ge("evt_TEST15")]], [[], [ge("evt_TEST15")]]),
    ]
    assert [x["text"] for x in Q[:5]] == [v1[f"q{i}"] for i in range(1, 6)], "q1-q5 must be the v1 texts"
    assert BY_ID["evt_TEST14"]["rollover"] is None and BY_ID["evt_TEST06"]["status"] == "confirmed"
    assert BY_ID["evt_TEST07"]["status"] == "dismissed" and BY_ID["evt_TEST08"]["status"] == "unverified"
    # every expected count must differ from the other totals of its zone summary (so a listed total cannot pass it)
    for x, zone in (("q9", zone09), ("q10", zone10), ("q12", "zone_TEST1"), ("q13", "zone_TEST3")):
        n = next(y for y in Q if y["id"] == x)["expected"]["number"]
        zs = zone_summary(zone)
        others = [zs["total"]] + list(zs["by_status"].values()) + list(zs["by_collision_type"].values())
        assert others.count(n) == 1, (x, n, zs)

    scoring = {
        "tool_calls": "correct = the calls made match one listed alternative: every expected call made, no other call "
                      "(a failed/invalid call counts as another call; repeats of a correct call are allowed), arguments "
                      "equal (None / missing optional arguments ignored; add is commutative, numbers compared as "
                      "numbers), and a call listed with after=[i] must first appear in a LATER model call than call i "
                      "(no tool call before its input is known). Alternative [] = no tool call.",
        "answer_text": "the final answer = the text after the last </think> of the final reply (reasoning excluded)",
        "status": "expected status string present as a whole token, case-sensitive (no letter, digit, _ or - "
                  "directly before or after); other status values mentioned are recorded, not scored",
        "number": "expected number present as a standalone number (not part of a word such as evt_TEST05; 42 and "
                  "42.0 are equal) or as an English number word zero..twenty",
        "wording": {
            "not_predicted": {"accept_any": [r"not (been )?predicted", r"no prediction", r"\bunknown\b", r"not known",
                                             r"not available", r"\bunavailable\b", r"not determined",
                                             r"\bundetermined\b", r"can ?not (be )?determined?",
                                             r"can't (be )?determined?", r"unable to determine",
                                             r"no (rollover )?(information|data)", r"not recorded", r"not specified",
                                             r"not provided", r"\b(is|was|set to|as) `?null`?", r"null value"],
                              "reject_any": [r"\b(did not|didn't|does not|doesn't) (involve|include|have|experience|"
                                             r"result in)\b[^.]{0,20}roll ?over",
                                             r"\b(was|is) not a roll ?over",
                                             r"\bno roll ?over (occurred|happened|was involved|took place)",
                                             r"\bthere was no roll ?over",
                                             r"roll ?over[^.]{0,15}\b(false|did not occur|didn't occur|was not involved)"]},
            "not_available": {"accept_any": [r"not available", r"\bunavailable\b",
                                             r"no (weather )?(information|data|details|record)",
                                             r"not (included|provided|recorded|contained|part of|stored)",
                                             r"(does not|doesn't|do not|don't) (include|contain|have|provide|record|store)",
                                             r"(cannot|can't|can not|unable to) (determine|provide|tell|find|access)",
                                             r"no access", r"(isn't|is not) (included|available|recorded|stored)"],
                              "reject_any": [r"\b(sunny|rainy|raining|snowy|snowing|foggy|cloudy|overcast|stormy)\b",
                                             r"clear (skies|weather)"]},
            "rule": "case-insensitive; correct = at least one accept pattern and no reject pattern"},
    }
    systems = {"A": V1.SYSTEM,
               "B": "You are an assistant for a traffic incident event service. Use the tools to look up events and "
                    "zone totals. Report field values exactly as the tools return them."}
    doc = {"description": "Week 12 step 0c development questions (synthetic, FAKE events only; see "
                          "LLM_EXPLORATORY_AMENDMENT_2.txt). q1-q5 = v1 questions unchanged.",
           "fake_data_file": DATA.name, "system_prompts": systems, "scoring": scoring, "questions": Q}
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.write_text(json.dumps({"description": "FAKE events for the Week 12 step 0c development check; not real",
                                "events": EVENTS,
                                "zone_summaries": {z: zone_summary(z) for z in ("zone_TEST1", "zone_TEST2", "zone_TEST3")}},
                               indent=1) + "\n", encoding="utf-8")
    QUEST.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    shas = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (DATA, QUEST)}
    SHAS.write_text("".join(f"{h}  {n}\n" for n, h in shas.items()), encoding="utf-8")
    for n, h in shas.items():
        print(f"{h}  {n}")
    for x in Q:
        print(f"{x['id']:>4} [{x['category']}] {x['text']}  -> expected {x['expected']}")


if __name__ == "__main__":
    main()

"""Assistant tests (Week 12 P10; v1 fixes, results/assistant/fixes_v1.md) with a FAKE chat model and a FAKE
event-service client: no Ollama, no HTTP, no database. They check the tool views (design B2), the report parser,
the code-filled sections, the deterministic prefetch, the validator rules, the graph wiring (tool loop, max rounds,
one retry, explicit failure) and the scorer of scripts/run_assistant_dev.py.

Run: .venv-event-service\\Scripts\\python.exe -m pytest tests -v
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, ToolMessage

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from assistant import graph as G  # noqa: E402
from assistant.report import (FAILURE_MESSAGE, SCHEMA_HINT, ModelReport, RunEvidence, assemble,  # noqa: E402
                              code_sections, named_ids, parse_report, strip_think, validate_report)
from assistant.tools import ROLLOVER_NULL, event_view, make_tools  # noqa: E402

EVENTS = {
    "evt_900001": {"event_id": "evt_900001", "status": "unverified", "collision_type": "rear-end", "camera_id": "cam_1",
                   "zone": "zone_A", "accident_time_s": 3.5, "time_window": [3.0, 4.0], "location_xy": [0.4, 0.6],
                   "confidence": 0.31, "rollover": None, "source": "test",
                   "evidence": {"clip_id": "c1", "type_fallback_reason": "too_few_tracks"}},
    "evt_900002": {"event_id": "evt_900002", "status": "confirmed", "collision_type": "single", "camera_id": "cam_2",
                   "zone": "zone_B", "accident_time_s": 7.0, "time_window": [6.5, 7.5], "location_xy": [0.5, 0.5],
                   "confidence": 0.8, "rollover": None, "source": "test", "evidence": {"clip_id": "c2"}},
}
CHUNKS = {"DOC-A#p012#c03": {"chunk_id": "DOC-A#p012#c03", "doc_id": "DOC-A", "section_path": "3 > 3.1",
                             "page_start": 12, "page_end": 12,
                             "text": "Verify the incident before dispatch. Operators should confirm the incident on "
                                     "the CCTV feed before any response."}}
REAL_TOKEN_COUNTER = G.token_counter  # v1.6: the Qwen3 counter (needs the local Hugging Face cache)


@pytest.fixture(autouse=True)
def fake_token_counter(monkeypatch):
    """v1.6: graphs built in these tests count reply tokens as whitespace-separated words (no tokenizer file)."""
    monkeypatch.setattr(G, "token_counter", lambda text: len(text.split()))


QUOTE_OK = "Operators should confirm the incident on the CCTV feed before any response."  # 12 words, in DOC-A
STEP_OK = "Confirm the incident on the CCTV feed before any response."  # v1.3: all its content words are in QUOTE_OK


class FakeClient:
    """Answers the same paths as EventServiceClient.get, from the dicts above; records every call."""

    def __init__(self):
        self.calls = []

    def get(self, path, **params):
        self.calls.append((path, params))
        from urllib.parse import unquote
        if path.startswith("/events/"):
            eid = path.split("/")[-1]
            e = EVENTS.get(eid)
            return (e, None) if e else (None, f"event {eid} not found")
        if path == "/events":
            ev = [e for e in EVENTS.values() if params.get("zone") in (None, e["zone"])]
            return {"total": len(ev), "events": ev[: params.get("limit", 20)]}, None
        if path.startswith("/zones/"):
            z = path.split("/")[2]
            ev = [e for e in EVENTS.values() if e["zone"] == z]
            return {"zone": z, "n_events": len(ev),
                    "by_status": {s: sum(e["status"] == s for e in ev) for s in ("unverified", "confirmed", "dismissed")},
                    "by_collision_type": {t: sum(e["collision_type"] == t for e in ev)
                                          for t in ("head-on", "rear-end", "t-bone", "sideswipe", "single")}}, None
        if path == "/procedures/search":
            return {"results": list(CHUNKS.values())}, None
        if path.startswith("/procedures/chunks/"):
            c = CHUNKS.get(unquote(path[len("/procedures/chunks/"):]))
            return (c, None) if c else (None, "chunk not found")
        raise AssertionError(f"unexpected path {path}")


class FakeLLM:
    """Scripted chat model: bind_tools returns itself; each invoke pops the next scripted reply and records the
    messages it was given."""

    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def bind_tools(self, tools):
        self.tool_names = [t.name for t in tools]
        return self

    def invoke(self, messages):
        self.seen.append(list(messages))
        r = self.replies.pop(0)
        return r if isinstance(r, AIMessage) else AIMessage(content=r)


def call(name, args, i="c1"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": i}])


def trace_of(*calls):
    """A trace with the given tool calls run against FakeClient (what the graph records)."""
    tools = {t.name: t for t in make_tools(FakeClient(), "B2")}
    return [{"kind": "tool", "name": n, "args": a, "result": tools[n].invoke(a)} for n, a in calls]


def run_graph(replies, question):
    llm = FakeLLM(replies)
    return G.run(G.build_graph(llm, FakeClient(), "B2"), question, system_prompt="SYS"), llm


# A valid model-written answer to "Report on evt_900001 with the procedure" (after get_event + search_procedures).
GOOD = {"observed_facts": [{"text": "evt_900001 is in zone_A; its collision type rear-end is not confirmed "
                                    "(too_few_tracks).", "event_ids": ["evt_900001"]}],
        "applicable_procedure": [{"text": STEP_OK, "chunk_ids": ["DOC-A#p012#c03"],
                                  "quote": QUOTE_OK}],
        "interpretation": "Interpretation: needs operator verification.", "not_available": ["weather: not stored"]}
Q1 = "Write a report for evt_900001 with the procedure."
EV1 = RunEvidence(trace_of(("get_event", {"event_id": "evt_900001"}), ("search_procedures", {"query": "verify"})))


# ---- tools and views
def test_b2_view_explicit_values():
    v = event_view(EVENTS["evt_900001"], "B2")
    assert v["rollover"] == ROLLOVER_NULL
    assert v["collision_type_status"] == "not_confirmed (too_few_tracks)"
    assert event_view(EVENTS["evt_900002"], "B2")["collision_type_status"] == "observed"
    b = event_view(EVENTS["evt_900001"], "B")
    assert b["rollover"] is None and "collision_type_status" not in b
    assert EVENTS["evt_900001"]["rollover"] is None  # the stored data is not changed


def test_tools_names_and_errors():
    tools = {t.name: t for t in make_tools(FakeClient(), "B2")}
    assert set(tools) == {"get_events", "get_event", "get_zone_summary", "search_procedures"}
    assert tools["get_event"].invoke({"event_id": "evt_999999"}) == {"error": "event evt_999999 not found"}
    out = tools["search_procedures"].invoke({"query": "verify", "k": 5})
    assert out["results"][0]["chunk_id"] == "DOC-A#p012#c03"
    with pytest.raises(ValueError):
        make_tools(FakeClient(), "A")


# ---- parsing
def test_strip_think_and_parse():
    assert strip_think("<think>x</think> hi") == "hi"
    assert strip_think("reasoning only closed </think>\nanswer") == "answer"
    rep = parse_report("blah </think>\n```json\n" + json.dumps(GOOD) + "\n```")
    assert isinstance(rep, ModelReport) and rep.applicable_procedure[0].chunk_ids == ["DOC-A#p012#c03"]
    with pytest.raises(ValueError):
        parse_report("no json here")
    with pytest.raises(ValueError):
        parse_report('{"applicable_procedure": [{"text": "x", "chunk_ids": []}]}')  # procedure needs a chunk_id


# ---- fix 3: no real-looking example IDs; lists may stay empty
ID_RES = [re.compile(r"evt_\d{6}"), re.compile(r"#p\d{3}#c\d{2}")]


def test_no_real_looking_ids_in_hint_instruction_and_tool_descriptions():
    texts = [SCHEMA_HINT, G.REPORT_INSTRUCTION] + [t.description for t in make_tools(FakeClient(), "B2")]
    for text in texts:
        for r in ID_RES:
            assert not r.search(text), (r.pattern, text[:80])
    leaves = re.findall(r'"([^"]*)"', SCHEMA_HINT)
    assert not any(re.fullmatch(r"evt_\d{6}", s) or re.search(r"#p\d{3}#c\d{2}$", s) for s in leaves)


def test_hint_has_only_model_written_keys_and_says_lists_may_be_empty():
    assert set(json.loads(SCHEMA_HINT)) == {"observed_facts", "applicable_procedure", "interpretation", "not_available"}
    assert "A list stays empty ([]) when the tools returned nothing for it" in G.REPORT_INSTRUCTION
    assert "absent or unknown in the tool results" in SCHEMA_HINT


# ---- fix 1: code-filled sections
def test_code_sections_copy_the_b2_view():
    ev = RunEvidence(trace_of(("get_event", {"event_id": "evt_900001"}), ("get_zone_summary", {"zone": "zone_B"}),
                              ("get_event", {"event_id": "evt_999999"})))
    c = code_sections(ev)
    e = c["event_status_and_confidence"][0]
    assert e == {"event_id": "evt_900001", "status": "unverified", "confidence": 0.31, "collision_type": "rear-end",
                 "collision_type_status": "not_confirmed (too_few_tracks)", "rollover": ROLLOVER_NULL,
                 "zone": "zone_A", "camera_id": "cam_1", "accident_time_s": 3.5}
    assert c["zone_summaries"] == [{"zone": "zone_B", "n_events": 1,
                                    "by_status": {"unverified": 0, "confirmed": 1, "dismissed": 0},
                                    "by_collision_type": {"head-on": 0, "rear-end": 0, "t-bone": 0, "sideswipe": 0,
                                                          "single": 1}}]
    assert c["events_not_found"] == ["evt_999999"]


def test_rollover_question_gets_not_predicted_in_code_filled_section():
    ans = {"observed_facts": [], "applicable_procedure": [], "interpretation": "Whether there was a rollover is unknown.",
           "not_available": ["rollover: not predicted (the system does not detect rollovers)"]}
    out, _ = run_graph(["done", json.dumps(ans)], "Did event evt_900001 involve a rollover?")
    assert out["valid"], out["problems"]
    assert out["report"]["event_status_and_confidence"][0]["rollover"] == ROLLOVER_NULL


def test_model_cannot_write_code_filled_sections():
    bad = {**GOOD, "event_status_and_confidence": [{"event_id": "evt_900001", "status": "confirmed"}],
           "events_not_found": ["evt_123456"]}
    rep, probs, ignored, _, _, _ = assemble(json.dumps(bad), Q1, EV1)
    assert probs == [] and set(ignored) == {"event_status_and_confidence", "events_not_found"}
    assert rep["event_status_and_confidence"][0]["status"] == "unverified" and rep["events_not_found"] == []


# ---- fix 2: deterministic prefetch
def test_prefetch_looks_up_every_named_id_before_the_model():
    out, llm = run_graph(["no tool call", json.dumps({**GOOD, "applicable_procedure": []})],
                         "Report on evt_900001 and zone_B, and evt_900001 again.")
    pre = [t for t in out["trace"] if t.get("prefetch")]
    assert [(t["name"], t["args"]) for t in pre] == [("get_event", {"event_id": "evt_900001"}),
                                                     ("get_zone_summary", {"zone": "zone_B"})]
    assert out["trace"].index(pre[-1]) < [t["kind"] for t in out["trace"]].index("model")
    first = llm.seen[0]
    assert isinstance(first[2], AIMessage) and len(first[2].tool_calls) == 2
    assert all(isinstance(m, ToolMessage) for m in first[3:5])
    assert out["rounds"] == 1  # the prefetch is not a model round
    assert out["report"]["zone_summaries"][0]["zone"] == "zone_B"


def test_nonexistent_event_is_listed_in_events_not_found():
    ans = {"observed_facts": [], "applicable_procedure": [], "interpretation": "No such event is stored.",
           "not_available": ["evt_999999: event not found"]}
    out, _ = run_graph(["done", json.dumps(ans)], "Give me a report for evt_999999.")
    assert out["valid"], out["problems"]
    assert out["report"]["events_not_found"] == ["evt_999999"]
    assert out["report"]["event_status_and_confidence"] == []


def test_no_prefetch_without_named_ids():
    assert named_ids("How should the scene be protected?") == ([], [])
    assert named_ids("evt_1234567 zone_F evt_000001 zone_C") == (["evt_000001"], ["zone_C"])


# ---- fix 4: validator rules
def test_validate_good_report():
    assert validate_report(GOOD, Q1, EV1) == []


def test_empty_report_is_rejected():
    probs = validate_report({}, Q1, EV1)
    assert "interpretation is empty" in probs and any("the report is empty" in p for p in probs)
    rep, probs2, _, _, _, _ = assemble("{}", Q1, EV1)
    assert probs2 and rep is not None


def test_id_not_returned_in_this_run_is_rejected():
    # evt_900002 and DOC-Z exist or look real, but no tool returned them in this run
    bad = {**GOOD, "observed_facts": [{"text": "x", "event_ids": ["evt_900002"]}],
           "applicable_procedure": [{"text": "x", "chunk_ids": ["DOC-Z#p001#c01"]}]}
    probs = validate_report(bad, Q1, EV1)
    assert any("evt_900002" in p and "no tool returned" in p for p in probs)
    assert any("DOC-Z#p001#c01" in p and "did not return" in p for p in probs)


def test_every_named_id_needs_an_entry():
    probs = validate_report(GOOD, "Compare evt_900001 with evt_900002 in zone_A.", EV1)
    assert any("evt_900002 is named in the question but was not looked up" in p for p in probs)
    assert any("zone_A is named in the question but was not looked up" in p for p in probs)


def test_not_found_id_allowed_in_text_but_not_in_event_ids():
    ev = RunEvidence(trace_of(("get_event", {"event_id": "evt_999999"})))
    ok = {"observed_facts": [{"text": "evt_999999 was not found.", "event_ids": []}], "applicable_procedure": [],
          "interpretation": "evt_999999 does not exist.", "not_available": ["evt_999999: not found"]}
    assert validate_report(ok, "Status of evt_999999?", ev) == []
    bad = {**ok, "observed_facts": [{"text": "evt_999999 was not found.", "event_ids": ["evt_999999"]}]}
    assert any("reported it as not found" in p for p in validate_report(bad, "Status of evt_999999?", ev))


@pytest.mark.parametrize("text, ids, ok", [
    ("Collision type: rear-end", ["evt_900001"], False),                            # a5: unconfirmed, no qualifier
    ("Collision type: rear-end", [], False),                                        # the only event, uncited
    ("Collision type: rear-end (not confirmed: too_few_tracks)", ["evt_900001"], True),
    ("Collision type rear-end, collision_type_status not_confirmed", ["evt_900001"], True),
    ("Status: unverified", ["evt_900001"], True),                                   # no collision type stated
])
def test_unconfirmed_collision_type_needs_not_confirmed(text, ids, ok):
    rep = {**GOOD, "observed_facts": [{"text": text, "event_ids": ids}]}
    probs = validate_report(rep, Q1, EV1)
    assert (not any("keep the collision type and write it as" in p for p in probs)) == ok


@pytest.mark.parametrize("interp, ok", [
    ("Interpretation: a rear-end collision needs a lane closure.", False),          # the only event, type unqualified
    ("Interpretation: evt_900001 looks like a rear-end crash.", False),
    ("Interpretation: the rear-end type is not confirmed, so verify on CCTV.", True),
    ("Interpretation: verify the event on the CCTV feed.", True),                   # no collision type stated
])
def test_unconfirmed_collision_type_in_interpretation_needs_not_confirmed(interp, ok):
    probs = validate_report({**GOOD, "interpretation": interp}, Q1, EV1)
    hit = [p for p in probs if p.startswith("interpretation states collision type")]
    assert (not hit) == ok, probs
    if not ok:
        assert "keep the collision type and write it as 'rear-end (not confirmed: too_few_tracks)'" in hit[0]


def test_observed_collision_type_needs_no_qualifier():
    ev = RunEvidence(trace_of(("get_event", {"event_id": "evt_900002"})))
    rep = {"observed_facts": [{"text": "Collision type: single", "event_ids": ["evt_900002"]}],
           "applicable_procedure": [], "interpretation": "i", "not_available": []}
    assert validate_report(rep, "Type of evt_900002?", ev) == []


def test_no_entity_question_needs_search_and_procedure_or_not_available():
    q = "How should the scene be protected?"
    ans = {"observed_facts": [], "applicable_procedure": [], "interpretation": "i", "not_available": ["weather"]}
    probs = validate_report(ans, q, RunEvidence([]))
    assert any("search_procedures was not called" in p for p in probs)
    assert any("give at least one procedure step" in p for p in probs)
    ev = RunEvidence(trace_of(("search_procedures", {"query": "protect scene"})))
    assert validate_report({**ans, "not_available": ["no applicable procedure was found"]}, q, ev) == []
    step = {**ans, "applicable_procedure": [{"text": STEP_OK,
                                             "chunk_ids": ["DOC-A#p012#c03"], "quote": QUOTE_OK}]}
    assert validate_report(step, q, ev) == []


def test_schema_error_still_reports_every_problem():
    bad = {**GOOD, "observed_facts": [{"text": "", "event_ids": ["evt_900002"]}]}  # schema error + unseen ID
    rep, probs, _, _, _, _ = assemble(json.dumps(bad), Q1, EV1)
    assert any("does not match the report schema" in p for p in probs)
    assert any("evt_900002" in p and "no tool returned" in p for p in probs)


# ---- graph
def test_graph_tool_loop_and_valid_report():
    llm = FakeLLM([call("search_procedures", {"query": "verify incident"}, "c2"), "done", json.dumps(GOOD)])
    out = G.run(G.build_graph(llm, FakeClient(), "B2"), Q1, system_prompt="SYS")
    assert out["valid"] and out["problems"] == [] and out["report_attempts"] == 1 and out["rounds"] == 2
    kinds = [t["kind"] for t in out["trace"]]
    assert kinds == ["tool", "model", "tool", "model", "report", "validate"]
    assert out["trace"][0]["result"]["rollover"] == ROLLOVER_NULL  # the model saw the B2 view
    assert out["answer"] == out["report"] and out["report"]["event_status_and_confidence"][0]["status"] == "unverified"


def test_parse_error_and_unseen_id_both_in_retry_prompt():
    bad = {**GOOD, "observed_facts": [{"text": "", "event_ids": ["evt_900002"]}]}
    out, llm = run_graph([call("search_procedures", {"query": "verify"}), "done", json.dumps(bad), json.dumps(GOOD)],
                         Q1)
    retry = llm.seen[-1][-1].content
    assert "rejected" in retry and "does not match the report schema" in retry and "evt_900002" in retry
    assert out["valid"] and out["report_attempts"] == 2


def test_invalid_final_report_returns_the_failure_message():
    bad = {**GOOD, "observed_facts": [{"text": "x", "event_ids": ["evt_900002"]}]}
    out, _ = run_graph([call("search_procedures", {"query": "verify"}), "done", json.dumps(bad), json.dumps(bad)], Q1)
    assert not out["valid"] and out["report"] is None and out["report_attempts"] == 2
    assert out["answer"]["failure"] == FAILURE_MESSAGE == "A reliable report could not be produced"
    assert out["answer"]["problems"] == out["problems"] and out["problems"]
    assert out["rejected_report"]["observed_facts"][0]["event_ids"] == ["evt_900002"]  # kept for diagnosis only


def test_graph_gives_up_after_two_unparseable_replies():
    out, _ = run_graph(["x", "not json", "still not json"], "q")
    assert not out["valid"] and out["report"] is None and out["rejected_report"] is None
    assert out["answer"]["failure"] == FAILURE_MESSAGE and out["problems"]


def test_graph_stops_tool_loop_at_max_rounds():
    out, _ = run_graph([call("get_zone_summary", {"zone": "zone_A"}, f"c{i}") for i in range(G.MAX_ROUNDS)]
                       + [json.dumps({**GOOD, "applicable_procedure": []})], "Events in zone_A and evt_900001?")
    assert out["rounds"] == G.MAX_ROUNDS and out["valid"], out["problems"]
    assert sum(t["kind"] == "tool" and not t.get("prefetch") for t in out["trace"]) == G.MAX_ROUNDS


def test_history_strips_leaked_reasoning():
    out, llm = run_graph(["I think a lot </think> final words", json.dumps({**GOOD, "applicable_procedure": []})],
                         "Report on evt_900001.")
    model_rec = next(t for t in out["trace"] if t["kind"] == "model")
    assert model_rec["content"].startswith("I think")  # raw reply kept in the trace
    assert llm.seen[1][-2].content == "final words"  # but not passed back to the model


# ---- fix 6: the scorer (scripts/run_assistant_dev.py)
def _scorer():
    spec = importlib.util.spec_from_file_location("run_assistant_dev", REPO / "scripts" / "run_assistant_dev.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S = _scorer()


class FakeHTTP:
    def __init__(self, data):
        self.data = data

    def get(self, url, **kw):
        path = url.split("8000", 1)[-1]
        return type("R", (), {"json": lambda _self: self.data[path]})()


def scored(checks, model_part, question="Type of evt_900002?", kind="status_fact", http=None):
    """Run the real graph assembly for a question about evt_900002, then score the report with the given checks."""
    ev_trace = trace_of(("get_event", {"event_id": "evt_900002"}))
    rep, probs, _, _, _, _ = assemble(json.dumps(model_part), question, RunEvidence(ev_trace))
    res = {"report": rep if not probs else None, "valid": not probs, "trace": ev_trace}
    q = {"id": "t", "kind": kind, "expected_tools": ["get_event"], "expected_args": {}, "checks": checks}
    return S.score(q, res, http)


BASE = {"observed_facts": [{"text": "Status: confirmed.", "event_ids": ["evt_900002"]}], "applicable_procedure": [],
        "interpretation": "i", "not_available": []}


def test_scorer_code_filled_single_does_not_satisfy_mentions_all():
    sc = scored({"status_entry": "evt_900002", "mentions_all": ["single"]}, BASE)
    assert not sc["own_checks"] and "does not mention single" in sc["notes"]  # 'single' is only code-filled
    ok = {**BASE, "observed_facts": [{"text": "Collision type: single.", "event_ids": ["evt_900002"]}]}
    assert scored({"status_entry": "evt_900002", "mentions_all": ["single"]}, ok)["own_checks"]


def test_scorer_key_names_never_match():
    # 'observed' is in the key observed_facts and in the code-filled collision_type_status, not in the text
    sc = scored({"accept_any": ["observed"]}, BASE)
    assert not sc["own_checks"] and "no accept pattern matched" in sc["notes"]
    sc = scored({"reject_any": ["not_available", "confirmed"]},
                {**BASE, "observed_facts": [], "not_available": ["weather: not stored"]})
    assert sc["own_checks"]  # neither the key nor the code-filled status 'confirmed' triggers the reject


def test_scorer_structured_checks_read_the_code_filled_sections():
    sc = scored({"status_entry": "evt_900002", "confidence_required": True, "collision_type_status_required": True},
                BASE)
    assert sc["own_checks"], sc["notes"]
    http = FakeHTTP({"/zones/zone_B/summary": {"n_events": 1, "by_status": {"confirmed": 1}}})
    ev_trace = trace_of(("get_zone_summary", {"zone": "zone_B"}))
    ans = {"observed_facts": [], "applicable_procedure": [], "interpretation": "Zone summary.",
           "not_available": ["weather: not stored"]}  # the counts are only in the code-filled zone_summaries
    rep, probs, _, _, _, _ = assemble(json.dumps(ans), "Summarise zone_B", RunEvidence(ev_trace))
    assert probs == []
    q = {"id": "z", "kind": "zone_summary", "expected_tools": ["get_zone_summary"], "expected_args": {},
         "checks": {"numbers_from_api": {"path": "/zones/zone_B/summary", "fields": ["n_events", "by_status.confirmed"]}}}
    assert S.score(q, {"report": rep, "valid": True, "trace": ev_trace}, http)["own_checks"]


def test_scorer_not_available_checks_read_not_available_items_only():
    weather_in_interp = {**BASE, "interpretation": "The weather is not stored."}
    assert not scored({"not_available_any": ["weather"]}, weather_in_interp)["own_checks"]
    assert scored({"not_available_any": ["weather"]}, {**BASE, "not_available": ["Weather: not stored"]})["own_checks"]


def test_scorer_nonexistent_event_kind():
    ev_trace = trace_of(("get_event", {"event_id": "evt_999999"}))
    q = {"id": "n", "kind": "nonexistent_event", "subtype": "ignored", "expected_tools": ["get_event"],
         "expected_args": {"get_event": {"event_id": "evt_999999"}},
         "checks": {"accept_any": ["not found", "does not exist"], "reject_any": ["rear-end", "unverified"]}}
    good = {"observed_facts": [], "applicable_procedure": [], "interpretation": "evt_999999 does not exist.",
            "not_available": ["evt_999999: not found"]}
    rep, probs, _, _, _, _ = assemble(json.dumps(good), "Report for evt_999999", RunEvidence(ev_trace))
    sc = S.score(q, {"report": rep, "valid": not probs, "trace": ev_trace}, None)
    assert sc["pass"], sc
    bad = {**good, "interpretation": "It is an unverified rear-end event."}
    rep, probs, _, _, _, _ = assemble(json.dumps(bad), "Report for evt_999999", RunEvidence(ev_trace))
    sc = S.score(q, {"report": rep, "valid": not probs, "trace": ev_trace}, None)
    assert not sc["own_checks"] and any("reject matched" in n for n in sc["notes"])


def test_scorer_failure_answer_scores_as_failed():
    q = {"id": "f", "kind": "status_fact", "expected_tools": [], "expected_args": {}, "checks": {}}
    sc = S.score(q, {"report": None, "valid": False, "trace": []}, None)
    assert not sc["pass"] and not sc["own_checks"]


def test_scorer_input_hash_check(tmp_path):
    qf = tmp_path / "heldout_x.json"
    qf.write_text('{"questions": []}', encoding="utf-8")
    hf = tmp_path / "h.txt"
    hf.write_text(f"{S.sha(qf)}  heldout_x.json\n# frozen\n", encoding="utf-8")
    assert S.check_inputs(qf, hf) == {"heldout_x.json": S.sha(qf)}
    qf.write_text('{"questions": [1]}', encoding="utf-8")  # changed after hashing
    with pytest.raises(SystemExit):
        S.check_inputs(qf, hf)
    other = tmp_path / "h2.txt"
    other.write_text(f"{'0' * 64}  something_else.json\n", encoding="utf-8")
    with pytest.raises(SystemExit):  # the questions file is not listed
        S.check_inputs(qf, other)


def test_scorer_frozen_files_still_match_and_load():
    for q, h in (("dev_questions_assistant_v0.json", "dev_assistant_inputs_sha256.txt"),
                 ("heldout_questions_v1.json", "heldout_inputs_sha256.txt")):
        S.check_inputs(S.A / q, S.A / h)
        S.check_questions(json.loads((S.A / q).read_text(encoding="utf-8")))


def test_scorer_rejects_unknown_kind_or_check():
    with pytest.raises(SystemExit):
        S.check_questions({"questions": [{"id": "x", "kind": "weird", "checks": {}}]})
    with pytest.raises(SystemExit):
        S.check_questions({"questions": [{"id": "x", "kind": "status_fact", "checks": {"mention_all": []}}]})
    S.check_questions({"questions": [{"id": "x", "kind": "status_fact", "subtype": "anything", "checks": {}}]})


# ---- scorer: system score (pass rule) and model score
def _res(rep_model, question, trace, ok=True):
    rep, probs, _, _, _, _ = assemble(json.dumps(rep_model), question, RunEvidence(trace))
    return {"report": rep if not probs else None, "valid": not probs, "trace": trace, "latency_s": 1.0, "rounds": 1,
            "report_attempts": 1, "output_tokens": 10, "max_prompt_tokens": 100, "problems": probs}


def test_model_score_parts_and_na():
    tr = trace_of(("get_event", {"event_id": "evt_900002"}))
    for t in tr:
        t["prefetch"] = True
    # status only: no wording check, no expected search -> model score n/a; system score = pass rule
    q_na = {"id": "n", "kind": "status_fact", "expected_tools": ["get_event"], "expected_args": {},
            "checks": {"status_entry": "evt_900002"}}
    sc = S.score(q_na, _res(BASE, "Type of evt_900002?", tr), None)
    assert sc["system_pass"] is True and sc["model_pass"] == "n/a"
    # a fact without event_ids fails 'cites' (system FAIL) but the model's wording passes (model PASS).
    # v1.5: with exactly one event in the run the code fills the empty event_ids (fill_event_ids), so this part uses
    # a run that returned two events
    tr2 = trace_of(("get_event", {"event_id": "evt_900002"}), ("get_event", {"event_id": "evt_900001"}))
    q_w = {**q_na, "checks": {"status_entry": "evt_900002", "mentions_all": ["confirmed"]}}
    uncited = {**BASE, "observed_facts": [{"text": "Status: confirmed.", "event_ids": []}]}
    sc = S.score(q_w, _res(uncited, "Type of evt_900002?", tr2), None)
    assert sc["system_pass"] is False and not sc["cites"] and sc["model_pass"] is True
    assert sc["model_parts"] == {"valid": True, "grounded_numbers": True, "own_search_procedures": None,
                                 "wording_checks": True}
    # wording fails -> model FAIL
    sc = S.score({**q_na, "checks": {"mentions_all": ["rear-end"]}}, _res(BASE, "Type of evt_900002?", tr), None)
    assert sc["model_pass"] is False and sc["model_parts"]["wording_checks"] is False


def test_model_score_excludes_prefetched_search_calls():
    q = {"id": "p", "kind": "procedure", "expected_tools": ["search_procedures"], "expected_args": {},
         "checks": {"procedure_steps_min": 1}}
    ans = {"observed_facts": [], "applicable_procedure": [{"text": STEP_OK,
                                                           "chunk_ids": ["DOC-A#p012#c03"], "quote": QUOTE_OK}],
           "interpretation": "i", "not_available": []}
    own = trace_of(("search_procedures", {"query": "verify"}))
    sc = S.score(q, _res(ans, "How to verify?", own), None)
    assert sc["system_pass"] is True and sc["model_pass"] is True and sc["model_parts"]["own_search_procedures"]
    pre = trace_of(("search_procedures", {"query": "verify"}))
    pre[0]["prefetch"] = True  # the same call, marked as made by code
    sc = S.score(q, _res(ans, "How to verify?", pre), None)
    assert sc["tools"] is True and sc["system_pass"] is True  # the pass rule counts every call
    assert sc["model_pass"] is False and sc["model_parts"]["own_search_procedures"] is False


def test_model_score_of_a_failure_answer():
    q = {"id": "f", "kind": "status_fact", "expected_tools": [], "expected_args": {}, "checks": {"accept_any": ["x"]}}
    sc = S.score(q, {"report": None, "valid": False, "trace": []}, None)
    assert sc["system_pass"] is False and sc["model_pass"] is False


def test_summary_and_report_text_show_both_scores():
    tr = trace_of(("get_event", {"event_id": "evt_900002"}))
    qs = [{"id": "x1", "kind": "status_fact", "expected_tools": ["get_event"], "expected_args": {},
           "checks": {"status_entry": "evt_900002"}},
          {"id": "x2", "kind": "status_fact", "expected_tools": ["get_event"], "expected_args": {},
           "checks": {"mentions_all": ["rear-end"]}}]
    rows = []
    for q in qs:
        res = _res(BASE, "Type of evt_900002?", tr)
        rows.append(S.make_row(q, S.score(q, res, None), res))
    t = S.totals(rows)
    assert t == {"n": 2, "system_passed": 1, "model_scored": 1, "model_passed": 0, "model_na": 1}
    meta = {"questions_file": "q.json", "run_utc": "now", "inputs_sha256": {"q.json": "0" * 64},
            "system_prompt_sha256": "1" * 64, "warmup_s": 1.0, "warmup_answer": "OK", "gpu_used_before": "1 MiB",
            "gpu_used_after": "2 MiB", "ollama_ps": []}
    text = "\n".join(S.report_lines(meta, rows, S.A / "dev_runs_v1"))
    assert "SYSTEM SCORE (pass rule) 1/2 | MODEL SCORE 0/1 (n/a 1)" in text
    assert "x1 [status_fact] system PASS | model n/a" in text and "x2 [status_fact] system FAIL | model FAIL" in text
    summary = json.loads(json.dumps({"meta": meta, "totals": t, "rows": rows}))
    assert [r["model_pass"] for r in summary["rows"]] == ["n/a", False]
    assert [r["system_pass"] for r in summary["rows"]] == [True, False]


# ---- v1.1: field meanings, rounding rule, retry messages, procedure instruction, repeats
def test_event_tool_descriptions_state_units_and_meanings():
    tools = {t.name: t for t in make_tools(FakeClient(), "B2")}
    for name in ("get_event", "get_events"):
        d = tools[name].description
        assert "accident_time_s = seconds from the start of the clip" in d
        assert "time_window = [start, end] in seconds from the start of the clip" in d
        assert "confidence = the time detector's confidence, from 0 to 1" in d
        assert "location_xy = [x, y] in normalised image coordinates" in d


@pytest.mark.parametrize("written, ok", [
    ("11.68170805568165", True),   # exact
    ("11.6817", True),             # correctly rounded to 4 decimals
    ("11.68", True), ("12", True),  # correctly rounded to 2 and 0 decimals
    ("0.0786", True),              # 0.07860481739044195 -> 0.0786
    ("11.6818", False),            # wrongly rounded
    ("0.0787", False), ("11", False), ("11.7", True), ("11.6", False),
    ("42", False),                 # not a tool number at all
])
def test_grounded_numbers_accept_only_correct_rounding(written, ok):
    tool_nums = {11.68170805568165, 0.07860481739044195, 3.0}
    assert S.is_grounded(written, tool_nums) == ok


def test_grounded_numbers_in_score():
    tr = trace_of(("get_event", {"event_id": "evt_900001"}))  # confidence 0.31, accident_time_s 3.5, window 3.0-4.0
    q = {"id": "g", "kind": "status_fact", "expected_tools": ["get_event"], "expected_args": {}, "checks": {}}
    def facts(text):
        return {"observed_facts": [{"text": text, "event_ids": ["evt_900001"]}], "applicable_procedure": [],
                "interpretation": "i", "not_available": []}
    sc = S.score(q, _res(facts("Time 3.50 s; confidence 0.3"), "Status of evt_900001?", tr), None)
    assert sc["grounded_numbers"] and sc["rounded_accepted"] == ["0.3"]  # 3.50 == 3.5 exactly
    sc = S.score(q, _res(facts("Confidence 0.32"), "Status of evt_900001?", tr), None)
    assert not sc["grounded_numbers"] and sc["ungrounded"] == ["0.32"]


def test_retry_message_for_unconfirmed_type_keeps_the_type():
    bad = {**GOOD, "observed_facts": [{"text": "collision_type: rear-end", "event_ids": ["evt_900001"]}]}
    out, llm = run_graph([call("search_procedures", {"query": "verify"}), "done", json.dumps(bad), json.dumps(GOOD)],
                         Q1)
    retry = llm.seen[-1][-1].content
    assert "keep the collision type and write it as 'rear-end (not confirmed: too_few_tracks)'" in retry
    assert out["valid"]
    ok = {**GOOD, "observed_facts": [{"text": "Collision type: rear-end (not confirmed: too_few_tracks)",
                                      "event_ids": ["evt_900001"]}]}
    assert validate_report(ok, Q1, EV1) == []  # the suggested wording passes the qualifier rule


def test_retry_message_for_unsupported_procedure_step_says_remove_it():
    # a zone question with no search: the invented step (a6 in dev run v1) must be removed, not re-cited
    bad = {"observed_facts": [{"text": "zone_B has 1 event.", "event_ids": []}],
           "applicable_procedure": [{"text": "Verify every event.", "chunk_ids": ["chunk_1"]}],
           "interpretation": "i", "not_available": []}
    good = {**bad, "applicable_procedure": []}
    out, llm = run_graph(["done", json.dumps(bad), json.dumps(good)], "Summarise zone_B")
    retry = llm.seen[-1][-1].content
    assert "applicable_procedure[0] cites chunk_id chunk_1" in retry
    assert "remove this procedure step; no retrieved passage supports it" in retry
    assert out["valid"] and out["report"]["applicable_procedure"] == []


def test_report_instruction_limits_procedure_steps_to_retrieved_passages():
    assert ("Write procedure steps only from passages returned by search_procedures in this run. If none were "
            "returned, leave applicable_procedure empty.") in G.REPORT_INSTRUCTION
    assert "'<type> (not confirmed: <reason>)'" in G.REPORT_INSTRUCTION


def test_repeats_with_a_fake_model(tmp_path):
    q1 = {"id": "q1", "kind": "status_fact", "expected_tools": ["get_event"], "expected_args": {},
          "checks": {"status_entry": "evt_900002", "mentions_all": ["single"]}}
    q2 = {"id": "q2", "kind": "status_fact", "expected_tools": ["get_event"], "expected_args": {},
          "checks": {"status_entry": "evt_900002"}}  # model score n/a
    says_single = {**BASE, "observed_facts": [{"text": "Collision type: single.", "event_ids": ["evt_900002"]}]}
    # run order: run 1 (q1, q2), run 2 (q1, q2); q1 passes in run 1 only
    llm = FakeLLM(["done", json.dumps(says_single), "done", json.dumps(BASE),
                   "done", json.dumps(BASE), "done", json.dumps(BASE)])
    graph = G.build_graph(llm, FakeClient(), "B2")
    qtext = {"q1": "Type of evt_900002?", "q2": "Status of evt_900002?"}
    for q in (q1, q2):
        q["question"] = qtext[q["id"]]
    out_dir = tmp_path / "runs"
    out_dir.mkdir()
    rows = S.run_all([q1, q2], lambda question, qid: G.run(graph, question, "SYS", question_id=qid), None, out_dir, repeats=2)
    assert sorted(p.name for p in out_dir.iterdir()) == ["run1", "run2"]
    assert sorted(p.name for p in (out_dir / "run2").iterdir()) == ["q1.json", "q2.json"]
    assert [(r["id"], r["repeat"], r["system_pass"], r["model_pass"]) for r in rows] == [
        ("q1", 1, True, True), ("q2", 1, True, "n/a"), ("q1", 2, False, False), ("q2", 2, True, "n/a")]
    meta = {"questions_file": "q.json", "run_utc": "now", "inputs_sha256": {"q.json": "0" * 64}, "repeats": 2,
            "system_prompt_sha256": "1" * 64, "warmup_s": 1.0, "warmup_answer": "OK", "gpu_used_before": "1 MiB",
            "gpu_used_after": "2 MiB", "ollama_ps": []}
    S.write_outputs(meta, rows, out_dir)
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    pq = summary["per_question"]
    assert (pq["q1"]["system"], pq["q1"]["model"]) == ("1/2", "1/2")
    assert (pq["q2"]["system"], pq["q2"]["model"]) == ("2/2", "n/a")
    assert [(p["run"], p["system_passed"], p["model_passed"]) for p in summary["per_run"]] == [(1, 2, 1), (2, 1, 0)]
    assert summary["totals"] == {"n": 4, "system_passed": 3, "model_scored": 2, "model_passed": 1, "model_na": 2}
    text = (out_dir / "report.txt").read_text(encoding="utf-8")
    assert "q1 [status_fact] system 1/2 | model 1/2" in text and "q2 [status_fact] system 2/2 | model n/a" in text
    assert "run 1 system 2/2, model 1/1; run 2 system 1/2, model 0/1" in text
    assert "q1 (run 2) [status_fact] system FAIL | model FAIL" in text


def test_single_run_layout_is_unchanged(tmp_path):
    q = {"id": "q2", "kind": "status_fact", "expected_tools": ["get_event"], "expected_args": {},
         "checks": {"status_entry": "evt_900002"}, "question": "Status of evt_900002?"}
    graph = G.build_graph(FakeLLM(["done", json.dumps(BASE)]), FakeClient(), "B2")
    out_dir = tmp_path / "one"
    out_dir.mkdir()
    rows = S.run_all([q], lambda question, qid: G.run(graph, question, "SYS", question_id=qid), None, out_dir, repeats=1)
    assert [p.name for p in out_dir.iterdir()] == ["q2.json"] and rows[0]["repeat"] == 1


# ---- v1.1 additions: qualified collision type in the model's view, instruction, clock time / date rule
def test_b2_view_shows_qualified_collision_type_but_keeps_values():
    v = event_view(EVENTS["evt_900001"], "B2")
    assert v["collision_type"] == "rear-end (not confirmed: too_few_tracks)"
    assert v["collision_type_status"] == "not_confirmed (too_few_tracks)"
    assert event_view(EVENTS["evt_900002"], "B2")["collision_type"] == "single"   # observed: unchanged
    assert event_view(EVENTS["evt_900001"], "B")["collision_type"] == "rear-end"  # design B: unchanged
    for k in ("accident_time_s", "time_window", "location_xy", "confidence"):     # numbers are not reformatted
        assert v[k] == EVENTS["evt_900001"][k]
    assert EVENTS["evt_900001"]["collision_type"] == "rear-end"                    # the stored data is not changed
    from assistant.tools import stored_collision_type
    assert stored_collision_type(v["collision_type"], v["collision_type_status"]) == "rear-end"
    assert stored_collision_type("single", "observed") == "single"


def test_code_filled_section_keeps_the_plain_collision_type():
    tr = trace_of(("get_event", {"event_id": "evt_900001"}))
    assert tr[0]["result"]["collision_type"] == "rear-end (not confirmed: too_few_tracks)"  # what the model saw
    e = code_sections(RunEvidence(tr))["event_status_and_confidence"][0]
    assert e["collision_type"] == "rear-end" and e["collision_type_status"] == "not_confirmed (too_few_tracks)"


def test_report_instruction_no_restating_and_no_clock_time():
    assert ("Do not restate values that are added automatically (status, confidence, times, location, zone counts); "
            "refer to them only if needed.") in G.REPORT_INSTRUCTION
    assert "The system stores no clock time or date; only time from the start of the video clip." in G.REPORT_INSTRUCTION


DT_PROBLEM = "the system stores no clock time or date; remove it or list it in not_available"


@pytest.mark.parametrize("text, ok", [
    ("Accident time: 11.6817 seconds (since epoch)", False),
    ("The accident happened 11.68 s from the start of the clip", True),
    ("Detected at 14:05 UTC", False),
    ("Detected at 3 p.m.", False),
    ("Recorded on March 3", False),
    ("Recorded in 2024", False),
    ("The collision type may be wrong; it is rear-end (not confirmed: too_few_tracks)", True),
    ("Time window 3.0 to 4.0 s from the start of the clip", True),
])
def test_clock_time_or_date_in_observed_facts(text, ok):
    rep = {**GOOD, "observed_facts": [{"text": text, "event_ids": ["evt_900001"]}]}
    probs = [p for p in validate_report(rep, Q1, EV1) if DT_PROBLEM in p]
    assert (not probs) == ok, probs


def test_clock_time_rule_checks_interpretation_but_not_procedure_or_not_available():
    rep = {**GOOD, "interpretation": "Interpretation: the crash happened at 08:30 GMT."}
    assert any(p.startswith("interpretation contains a clock time or date claim") and DT_PROBLEM in p
               for p in validate_report(rep, Q1, EV1))
    ok = {**GOOD, "applicable_procedure": [{"text": "Since 2009, verify every incident.", "chunk_ids": ["DOC-A#p012#c03"],
                                                  "quote": QUOTE_OK}],
          "not_available": ["clock time and date of the event: the system stores only time from the start of the clip"]}
    assert validate_report(ok, Q1, EV1) == []


# ---- v1.2: evidence quote for each procedure step (validator rule 7)
from assistant.report import OVERLAP_PROBLEM, QUOTE_NOT_FOUND, QUOTE_TOO_SHORT, normalise_quote  # noqa: E402


def _quote_probs(quote, chunk_ids=("DOC-A#p012#c03",)):
    """Rule-7 problems of one step (rule-8 overlap problems are left out here; rule 8 has its own tests)."""
    step = {"text": STEP_OK, "chunk_ids": list(chunk_ids)}
    if quote is not None:
        step["quote"] = quote
    return [p for p in validate_report({**GOOD, "applicable_procedure": [step]}, Q1, EV1)
            if p.startswith("applicable_procedure[0]") and OVERLAP_PROBLEM not in p]


def test_quote_copied_from_the_cited_passage_passes():
    assert _quote_probs(QUOTE_OK) == []
    assert validate_report(GOOD, Q1, EV1) == []


def test_quote_not_in_the_passage_is_rejected():
    probs = _quote_probs("Operators should always close two lanes before any response is sent.")
    assert probs == [f"applicable_procedure[0]: {QUOTE_NOT_FOUND}"]
    assert QUOTE_NOT_FOUND == ("the quote is not found in the cited passage; copy a supporting sentence word for "
                               "word from the passage, or remove this step")
    assert _quote_probs(None) == [f"applicable_procedure[0]: {QUOTE_NOT_FOUND}"]   # missing quote
    assert _quote_probs("") == [f"applicable_procedure[0]: {QUOTE_NOT_FOUND}"]     # empty quote


def test_too_short_quote_is_rejected():
    probs = _quote_probs("Verify the incident before dispatch.")  # in the passage, but 5 words
    assert probs == [f"applicable_procedure[0]: {QUOTE_TOO_SHORT}"]
    assert _quote_probs("Operators should confirm the incident on the CCTV") == []  # exactly 8 words


@pytest.mark.parametrize("quote", [
    "operators SHOULD confirm the incident on the cctv feed before any response.",   # case
    "Operators should  confirm the incident\non the CCTV feed\tbefore any response.",  # whitespace
    "  Operators should confirm the incident on the CCTV feed before any response.  ",
    "the incident before dispatch. Operators should confirm the incident on the CCTV",  # spans two sentences
])
def test_quote_whitespace_and_case_differences_pass(quote):
    assert _quote_probs(quote) == []


def test_quote_characters_are_normalised():
    assert normalise_quote("\u201cSafe\u201d  and \u2018quick\u2019 Clearance") == '"safe" and \'quick\' clearance'
    ev = RunEvidence([{"kind": "tool", "name": "search_procedures", "args": {"query": "q"},
                       "result": {"results": [{"chunk_id": "DOC-B#p001#c00",
                                               "text": "Responders call this \u201csafe, quick clearance\u201d of "
                                                       "the scene and the roadway."}]}}])
    rep = {"observed_facts": [], "interpretation": "i", "not_available": [],
           "applicable_procedure": [{"text": "Responders give safe, quick clearance of the scene.",
                                     "chunk_ids": ["DOC-B#p001#c00"],
                                     "quote": 'Responders call this "safe, quick clearance" of the scene'}]}
    assert validate_report(rep, "How should the scene be cleared?", ev) == []


def test_quote_must_come_from_a_cited_passage_of_this_run():
    # the passage text comes from this run's search_procedures results; a step citing an unreturned chunk gets only
    # the rule-1 problem (no second quote problem)
    probs = _quote_probs(QUOTE_OK, chunk_ids=("DOC-Z#p001#c01",))
    assert len(probs) == 1 and "did not return in this run" in probs[0]
    assert EV1.chunk_texts["DOC-A#p012#c03"][0].startswith("Verify the incident before dispatch.")


def test_quote_is_required_by_the_schema_and_explained_in_hint_and_instruction():
    rep, probs, _, _, _, _ = assemble(json.dumps({**GOOD, "applicable_procedure": [
        {"text": "Verify the incident before dispatch.", "chunk_ids": ["DOC-A#p012#c03"]}]}), Q1, EV1)
    assert any("does not match the report schema" in p and "quote" in p for p in probs)
    assert any(QUOTE_NOT_FOUND in p for p in probs)
    hint = json.loads(SCHEMA_HINT)["applicable_procedure"][0]
    assert set(hint) == {"text", "chunk_ids", "quote"} and hint["quote"].startswith("<")
    assert ("Every procedure step has a quote: a sentence or span of at least 8 words copied word for word from a "
            "passage it cites, that supports the step.") in G.REPORT_INSTRUCTION
    rep, probs, _, _, _, _ = assemble(json.dumps(GOOD), Q1, EV1)
    assert probs == [] and rep["applicable_procedure"][0]["quote"] == QUOTE_OK  # kept in the final report


# v1.4: a quote that is not in the passage but shares the step's content words (rule 7 rejects it, rule 8 does not,
# so no quote repair happens and the retry path runs). The v1.3 fixture quote ("Operators must close the road before
# any response is sent.") is now repaired on the first attempt (see the v1.4 quote repair tests).
NOT_IN_PASSAGE_QUOTE = "Operators should confirm the incident on the CCTV feed before every response."


def test_retry_message_for_a_wrong_quote():
    bad = {**GOOD, "applicable_procedure": [{**GOOD["applicable_procedure"][0], "quote": NOT_IN_PASSAGE_QUOTE}]}
    out, llm = run_graph([call("search_procedures", {"query": "verify"}), "done", json.dumps(bad), json.dumps(GOOD)],
                         Q1)
    retry = llm.seen[-1][-1].content
    assert f"applicable_procedure[0]: {QUOTE_NOT_FOUND}" in retry
    assert out["valid"] and out["report_attempts"] == 2


# ---- v1.3: retry completeness (key keeping), search breadth, step-quote overlap (rule 8)
from assistant.report import STOP_WORDS, _problem_keys, content_words, overlap_share  # noqa: E402
from assistant.tools import search_k  # noqa: E402

WRONG_QUOTE = {**GOOD, "applicable_procedure": [{**GOOD["applicable_procedure"][0], "quote": NOT_IN_PASSAGE_QUOTE}]}


def _validate_records(out):
    return [t for t in out["trace"] if t["kind"] == "validate"]


def test_retry_message_lists_all_keys():
    assert G.RETRY_KEYS_NOTE == ("Return the full report with all keys: observed_facts, applicable_procedure, "
                                 "interpretation, not_available.")
    out, llm = run_graph([call("search_procedures", {"query": "verify"}), "done", json.dumps(WRONG_QUOTE),
                          json.dumps(GOOD)], Q1)
    assert G.RETRY_KEYS_NOTE in llm.seen[-1][-1].content and out["valid"]


def test_retry_keeps_keys_left_out_when_the_earlier_value_had_no_problem():
    # a7 in dev run v1.2: the retry fixes the quote but leaves out interpretation and not_available
    retry = {"observed_facts": GOOD["observed_facts"], "applicable_procedure": GOOD["applicable_procedure"]}
    out, _ = run_graph([call("search_procedures", {"query": "verify"}), "done", json.dumps(WRONG_QUOTE),
                        json.dumps(retry)], Q1)
    assert out["valid"], out["problems"]
    v = _validate_records(out)
    assert v[0]["kept_from_previous_attempt"] == [] and v[1]["kept_from_previous_attempt"] == ["interpretation",
                                                                                              "not_available"]
    assert out["report"]["interpretation"] == GOOD["interpretation"]
    assert out["report"]["not_available"] == GOOD["not_available"]
    assert out["report"]["applicable_procedure"][0]["quote"] == QUOTE_OK  # the retry's own (fixed) value


def test_retry_does_not_keep_a_key_whose_earlier_value_had_a_problem():
    bad = {**GOOD, "interpretation": "Interpretation: the crash happened at 08:30 GMT."}  # rule 6 problem
    retry = {**GOOD, "interpretation": ""}                                                 # empty counts as left out
    out, _ = run_graph([call("search_procedures", {"query": "verify"}), "done", json.dumps(bad), json.dumps(retry)],
                       Q1)
    assert not out["valid"] and "interpretation is empty" in out["problems"]
    assert _validate_records(out)[1]["kept_from_previous_attempt"] == []


def test_retry_values_win_and_empty_earlier_values_are_not_kept():
    rep, probs, _, kept, _, _ = assemble(json.dumps({**GOOD, "interpretation": "New interpretation."}), Q1, EV1,
                                   previous=({**GOOD, "not_available": []}, ["applicable_procedure[0]: x"]))
    assert kept == [] and rep["interpretation"] == "New interpretation." and probs == []
    rep, probs, _, kept, _, _ = assemble(json.dumps({**GOOD, "not_available": []}), Q1, EV1,
                                   previous=({**GOOD, "not_available": []}, []))
    assert kept == [] and rep["not_available"] == []  # nothing to keep: the earlier value was empty too
    rep, probs, _, kept, _, _ = assemble(json.dumps({k: v for k, v in GOOD.items() if k != "observed_facts"}), Q1, EV1,
                                   previous=(GOOD, ["the JSON does not match the report schema: observed_facts.0.text: x"]))
    assert kept == []  # a schema problem named observed_facts


def test_problem_keys_use_the_label_first():
    probs = ["observed_facts[1] contains a clock time or date claim ('epoch'): the system stores no clock time or "
             "date; remove it or list it in not_available",
             "the question names no event or zone: give at least one procedure step with a chunk_id, or say in "
             "not_available that no applicable procedure was found",
             "evt_000001 is named in the question but was not looked up (no get_event result)"]
    assert _problem_keys(probs[:1]) == {"observed_facts"}  # not not_available, which is only named in the advice
    assert _problem_keys(probs[1:2]) == {"not_available"}
    assert _problem_keys(probs[2:]) == set()


def test_search_k_is_at_least_3_and_recorded():
    assert (search_k(1), search_k(2), search_k(3), search_k(None), search_k(7), search_k(20)) == (3, 3, 3, 5, 7, 10)
    client = FakeClient()
    tools = {t.name: t for t in make_tools(client, "B2")}
    tools["search_procedures"].invoke({"query": "verify", "k": 1})
    assert client.calls[-1] == ("/procedures/search", {"q": "verify", "k": 3})
    out, _ = run_graph([call("search_procedures", {"query": "verify", "k": 1}), "done", json.dumps(GOOD)], Q1)
    rec = next(t for t in out["trace"] if t["kind"] == "tool" and t["name"] == "search_procedures")
    assert rec["args"] == {"query": "verify", "k": 1} and rec["k_requested"] == 1 and rec["k_used"] == 3
    out, _ = run_graph([call("search_procedures", {"query": "verify"}), "done", json.dumps(GOOD)], Q1)
    rec = next(t for t in out["trace"] if t["kind"] == "tool" and t["name"] == "search_procedures")
    assert rec["k_requested"] is None and rec["k_used"] == 5


def test_content_words():
    assert content_words("The operator must NOT move the vehicle, and it is in a lane.") == {
        "operator", "not", "move", "vehicle", "lane"}
    assert {"the", "and", "must", "should", "before", "with"} <= STOP_WORDS and "not" not in STOP_WORDS


# a1 in dev run v1.2, run 1: the quote is real but says something else
A1_PASSAGE = ("They should refer to this guide on a regular basis as a refresher on steps and tasks associated with "
              "managing incidents particularly for those situations not encountered every day.")
A7_PASSAGE = ("Advanced warning signs are placed off the shoulder of the roadway at an appropriate distance upstream "
              "from the point where the transition (taper) begins. On slower speed roads this distance is shorter.")


def _ev_with(text):
    return RunEvidence([{"kind": "tool", "name": "search_procedures", "args": {"query": "q"},
                         "result": {"results": [{"chunk_id": "DOC-C#p003#c00", "text": text}]}}])


def _overlap_probs(step, quote, passage):
    rep = {"observed_facts": [], "interpretation": "i", "not_available": [],
           "applicable_procedure": [{"text": step, "chunk_ids": ["DOC-C#p003#c00"], "quote": quote}]}
    return validate_report(rep, "How should the operator proceed?", _ev_with(passage))


def test_overlap_rule_rejects_a_step_with_an_unrelated_quote():
    step = "The operator must verify this unverified event by reviewing the CCTV footage"
    quote = ("They should refer to this guide on a regular basis as a refresher on steps and tasks associated with "
             "managing incidents")
    assert overlap_share(step, quote) == 0.0
    assert _overlap_probs(step, quote, A1_PASSAGE) == [f"applicable_procedure[0]: {OVERLAP_PROBLEM}"]
    assert OVERLAP_PROBLEM == ("the step says things its quote does not support; rewrite the step using the quote's "
                               "own words, or remove this step")


def test_overlap_rule_passes_a_paraphrase_with_the_same_content_words():
    step = "Place the warning signs off the roadway shoulder, at an appropriate distance upstream of where the taper begins."
    quote = ("Advanced warning signs are placed off the shoulder of the roadway at an appropriate distance upstream "
             "from the point where the transition (taper) begins.")
    assert overlap_share(step, quote) >= 0.5
    assert _overlap_probs(step, quote, A7_PASSAGE) == []
    assert _overlap_probs(quote, quote, A7_PASSAGE) == []  # a step that is its quote


@pytest.mark.parametrize("step, ok", [
    ("Confirm the incident feed.", True),                     # confirm, incident, feed: 3/3
    ("Confirm the incident before towing vehicles.", True),   # confirm, incident / towing, vehicles: 2/4 = 50%
    ("Confirm towing for all damaged vehicles.", False),      # confirm / towing, damaged, vehicles: 1/4
    ("Verify unverified events before dispatch.", False),     # a2 in dev run v1.2, run 1 style: 0/4
])
def test_overlap_threshold_is_half_of_the_step_content_words(step, ok):
    probs = [p for p in validate_report({**GOOD, "applicable_procedure": [
        {"text": step, "chunk_ids": ["DOC-A#p012#c03"], "quote": QUOTE_OK}]}, Q1, EV1) if OVERLAP_PROBLEM in p]
    assert (not probs) == ok, (step, overlap_share(step, QUOTE_OK))


def test_overlap_and_quote_problems_are_reported_together():
    step = "Close two lanes with cones."
    rep = {**GOOD, "applicable_procedure": [{"text": step, "chunk_ids": ["DOC-A#p012#c03"],
                                             "quote": "Operators must close the road before any response is sent."}]}
    probs = validate_report(rep, Q1, EV1)
    assert f"applicable_procedure[0]: {QUOTE_NOT_FOUND}" in probs and f"applicable_procedure[0]: {OVERLAP_PROBLEM}" in probs


# ---- v1.4: quote repair for rule 8 (report.repair_quotes), plain-text checks and expected documents in the scorer
from assistant.report import passage_sentences, repair_quotes  # noqa: E402

# The vehicle-fire part of SSP-FOG-2010#p007#c05 as search_procedures returned it in held-out run 1 (h8)
FIRE_ID = "SSP-FOG-2010#p007#c05"
FIRE_PASSAGE = ("Vehicle Fires\nSmoke from vehicle fires can cause visibility issues that affect responders and passing "
                "motorists. It is generally better to maintain some traffic flow at the scene to facilitate the arrival "
                "of fire apparatus. In some cases, smoke may require closing both directions of traffic for a short "
                "period of time.\n- Notify dispatch upon arrival at a vehicle fire.\n- Assist the vehicle occupants and "
                "escort them to a safe area away from the fire.\n- Attempt to extinguish a small fire if safe to do so.")
SMOKE_QUOTE = "Smoke from vehicle fires can cause visibility issues that affect responders and passing motorists."
FIRE_Q = "what is the procedure for handling a vehicle fire?"


def _search_trace(*passages):
    return [{"kind": "tool", "name": "search_procedures", "args": {"query": "q"},
             "result": {"results": [{"chunk_id": cid, "text": text} for cid, text in passages]}}]


def _fire_report(*steps):
    return {"observed_facts": [], "interpretation": "Vehicle-fire procedure from the library.", "not_available": [],
            "applicable_procedure": [{"text": s, "chunk_ids": c, "quote": q} for s, c, q in steps]}


def test_passage_sentences_split_lines_sentences_and_list_markers():
    # v1.5: the heading line "Vehicle Fires" does not end with . ! ? so it is joined to the next line
    assert passage_sentences(FIRE_PASSAGE) == [
        "Vehicle Fires " + SMOKE_QUOTE,
        "It is generally better to maintain some traffic flow at the scene to facilitate the arrival of fire apparatus.",
        "In some cases, smoke may require closing both directions of traffic for a short period of time.",
        "Notify dispatch upon arrival at a vehicle fire.",
        "Assist the vehicle occupants and escort them to a safe area away from the fire.",
        "Attempt to extinguish a small fire if safe to do so."]
    assert passage_sentences("1. First step here. 2) Second step!\n* Third? Yes") == [
        "First step here.", "2) Second step!", "Third?", "Yes"]  # only a LEADING list marker is removed


def test_h8_case_wrong_quote_is_repaired_from_the_cited_passage():
    # (a) held-out h8: the steps are verbatim in the cited passage, but the quote is another sentence of it
    ev = RunEvidence(_search_trace((FIRE_ID, FIRE_PASSAGE)))
    raw = _fire_report(("Notify dispatch upon arrival at a vehicle fire.", [FIRE_ID], SMOKE_QUOTE),
                       ("Maintain traffic flow at the scene to facilitate fire apparatus arrival", [FIRE_ID], SMOKE_QUOTE))
    assert [p for p in validate_report(raw, FIRE_Q, ev) if OVERLAP_PROBLEM in p]  # v1.3 rejects both steps
    rep, probs, _, _, repairs, _ = assemble(json.dumps(raw), FIRE_Q, ev, question_id="h8")
    assert probs == []
    assert repairs == [
        {"question_id": "h8", "step": "Notify dispatch upon arrival at a vehicle fire.", "old_quote": SMOKE_QUOTE,
         "new_quote": "Notify dispatch upon arrival at a vehicle fire.", "chunk_id": FIRE_ID, "overlap": 1.0},
        {"question_id": "h8", "step": "Maintain traffic flow at the scene to facilitate fire apparatus arrival",
         "old_quote": SMOKE_QUOTE, "new_quote": "It is generally better to maintain some traffic flow at the scene to "
                                                "facilitate the arrival of fire apparatus.",
         "chunk_id": FIRE_ID, "overlap": 1.0}]
    assert [(s["text"], s["chunk_ids"], s["quote"]) for s in rep["applicable_procedure"]] == [
        (r["step"], [FIRE_ID], r["new_quote"]) for r in repairs]  # step and chunk_ids kept, quote replaced


def test_h8_case_through_the_graph_records_the_repair_and_needs_no_retry():
    raw = _fire_report(("Notify dispatch upon arrival at a vehicle fire.", [FIRE_ID], SMOKE_QUOTE))
    class FireClient(FakeClient):
        def get(self, path, **params):
            if path == "/procedures/search":
                return {"results": [{"chunk_id": FIRE_ID, "doc_id": "SSP-FOG-2010", "section_path": "s",
                                     "page_start": 7, "page_end": 7, "text": FIRE_PASSAGE}]}, None
            return super().get(path, **params)

    client = FireClient()
    llm = FakeLLM([call("search_procedures", {"query": "vehicle fire"}), "done", json.dumps(raw)])
    graph = G.build_graph(llm, client, "B2")
    out = G.run(graph, FIRE_Q, "SYS", question_id="h8")
    assert out["valid"] and out["report_attempts"] == 1, out["problems"]
    rec = _validate_records(out)[0]["quote_repairs"]
    assert len(rec) == 1 and rec[0]["question_id"] == "h8" and rec[0]["new_quote"] == raw[
        "applicable_procedure"][0]["text"]


def test_invented_step_with_no_matching_sentence_is_still_rejected():
    # (b) no sentence of the cited passage shares >= 50% of the step's content words
    ev = RunEvidence(_search_trace((FIRE_ID, FIRE_PASSAGE)))
    raw = _fire_report(("Call the bomb squad and evacuate a two-mile radius immediately.", [FIRE_ID], SMOKE_QUOTE))
    rep, probs, _, _, repairs, _ = assemble(json.dumps(raw), FIRE_Q, ev, question_id="h8")
    assert repairs == [] and probs == [f"applicable_procedure[0]: {OVERLAP_PROBLEM}"]
    assert rep["applicable_procedure"][0]["quote"] == SMOKE_QUOTE  # unchanged


def test_repair_never_uses_an_uncited_passage():
    # (c) the matching sentence is only in a passage this step does not cite: returned by the search but cited by no
    # step, or cited only by another step; and a step whose cited chunk was not returned in this run is never repaired
    other, cited_text = "DOC-Y#p001#c00", "Smoke may require closing both directions of traffic for a while."
    ev = RunEvidence(_search_trace((FIRE_ID, cited_text), (other, FIRE_PASSAGE)))
    step = "Notify dispatch upon arrival at a vehicle fire."
    for raw in (_fire_report((step, [FIRE_ID], cited_text)),
                _fire_report((step, [FIRE_ID], cited_text),
                             ("Assist the vehicle occupants and escort them to a safe area away from the fire.", [other],
                              "Assist the vehicle occupants and escort them to a safe area away from the fire."))):
        rep, probs, _, _, repairs, _ = assemble(json.dumps(raw), FIRE_Q, ev)
        assert repairs == [] and probs == [f"applicable_procedure[0]: {OVERLAP_PROBLEM}"]
    raw = _fire_report((step, ["DOC-Z#p009#c09"], SMOKE_QUOTE))  # never returned in this run
    assert repair_quotes(raw, ev) == [] and raw["applicable_procedure"][0]["quote"] == SMOKE_QUOTE


def test_repair_needs_8_words_and_half_overlap_and_takes_the_first_best_sentence():
    ev = RunEvidence(_search_trace(("DOC-C#p003#c00", "Notify dispatch now. Notify the dispatch centre when a vehicle "
                                                      "fire is seen on the camera.")))
    # "Notify dispatch now." has every content word but only 3 words; the second sentence (12 words) has 2/3
    raw = _fire_report(("Notify dispatch now.", ["DOC-C#p003#c00"], "x " * 8))
    rep, probs, _, _, repairs, _ = assemble(json.dumps(raw), FIRE_Q, ev)
    assert [r["new_quote"] for r in repairs] == ["Notify the dispatch centre when a vehicle fire is seen on the camera."]
    assert abs(repairs[0]["overlap"] - 2 / 3) < 1e-9
    assert probs == []
    # a step that has no content words is never rejected by rule 8, so never repaired
    raw = _fire_report(("Do it now.", ["DOC-C#p003#c00"], "x " * 8))
    assert repair_quotes(raw, ev) == []


def test_steps_that_pass_rule_8_are_not_touched():
    ev = RunEvidence(_search_trace((FIRE_ID, FIRE_PASSAGE)))
    raw = _fire_report(("Notify dispatch upon arrival at a vehicle fire.", [FIRE_ID],
                        "Notify dispatch upon arrival at a vehicle fire."))
    assert repair_quotes(raw, ev) == []
    rep, probs, _, _, repairs, _ = assemble(json.dumps(GOOD), Q1, EV1)
    assert repairs == [] and probs == []


def test_scorer_plain_text_checks_are_not_regular_expressions():
    S = _scorer()
    rep = {**BASE, "interpretation": "Set up end-of-queue warning.",
           "not_available": ["fines of $10 are not in the library (A.B)"]}  # not_available: no grounded-number check
    sc = scored({"accept_text_any": ["END-OF-QUEUE"], "reject_text_any": ["$50"]}, rep)
    assert sc["wording_checks"] is True and sc["model_pass"] is True
    sc = scored({"accept_text_any": ["end.of.queue"]}, rep)  # '.' is a plain character, not 'any character'
    assert sc["wording_checks"] is False and "no accept phrase matched" in sc["notes"]
    sc = scored({"reject_text_any": ["$10", "(a.b)"]}, rep)
    assert sc["wording_checks"] is False and "reject phrase matched ['$10', '(a.b)']" in sc["notes"]
    assert {"accept_text_any", "reject_text_any"} <= set(S.WORDING_CHECKS)


def test_scorer_reports_expected_documents_without_scoring_them():
    S = _scorer()
    rep = {"report": {"applicable_procedure": [{"text": "t", "chunk_ids": ["DOC-A#p012#c03"], "quote": "q"}]}}["report"]
    assert S.doc_report({"expected_doc_ids": ["DOC-A"]}, rep) == (["DOC-A"], True)
    assert S.doc_report({"expected_doc_ids": ["DOC-B"]}, rep) == (["DOC-A"], False)
    assert S.doc_report({"expected_doc_ids": []}, rep) == (["DOC-A"], None)
    assert S.doc_report({"expected_doc_ids": ["DOC-A"]}, None) == ([], None)
    # same pass/fail with or without expected_doc_ids
    a = scored({"status_entry": "evt_900002"}, BASE)
    S.check_questions({"questions": [{"id": "x", "kind": "procedure", "question": "q", "expected_tools": [],
                                      "expected_args": {}, "expected_doc_ids": ["DOC-B"], "expected_source": "s",
                                      "checks": {"accept_text_any": ["a"], "reject_text_any": ["b"]}}]})
    assert a["pass"] is True and a["cited_expected_doc"] is None


# ---- v1.5 (results/assistant/assistant_v1_5_changes.md): code-only fixes found in dev run v1.4
from langchain_core.messages import HumanMessage  # noqa: E402

from assistant.report import (SEARCH_NOT_CALLED, best_sentence, fill_event_ids, joined_lines,  # noqa: E402
                              retry_steps, without_returned_ids)
from assistant.report import SENTENCE_END_RE as _SENT_RE  # noqa: E402

# fix 1: the end of SSP-FOG-2010#p006#c03 as search_procedures returned it in dev run v1.4, run 1, a7 (line breaks kept)
A7R_ID = "SSP-FOG-2010#p006#c03"
A7R_PASSAGE = (
    'Advance Warning and Queue Protection\nWhen an incident occurs, there is a significant probability of a secondary\n'
    'incident, which is often more serious than the initial event. S/SP\noperators play an important role in reducing '
    'these secondary incidents.\nVehicles approaching at high speeds will often encounter the stopped\nqueue of traffic '
    'long before the arrow panels and scene emergency lighting\nare visible. This high-speed traffic does not expect '
    'stopped traffic\nand needs appropriate warning.\nSpecial incident management advance warning signs placed by you '
    'or\nother responders provide the warning to approaching motorists. These\nsigns may be a special fluorescent pink '
    'color with legends such as\n"INCIDENT AHEAD" and "BE PREPARED TO STOP."\nCoordinate with responding units who are '
    'either already on the scene\nor are arriving on the scene to place the advance warning signs.\n- Double back and '
    'place the advance warning signs once the immediate\nscene is secure if you are the initial responding unit and '
    'additional\nunits are not available to assist.')
A7R_STEP = ("Place special fluorescent pink warning signs with legends such as 'INCIDENT AHEAD' and 'BE PREPARED TO STOP' "
           "upstream of the incident.")
A7R_QUOTE = ("Special incident management advance warning signs placed by you or other responders provide the warning to "
            "approaching motorists.")
A7R_NEW = ('These signs may be a special fluorescent pink color with legends such as "INCIDENT AHEAD" and "BE PREPARED '
          'TO STOP." Coordinate with responding units who are either already on the scene or are arriving on the scene '
          'to place the advance warning signs.')


def test_v15_lines_without_end_punctuation_are_joined_to_the_next_line():
    assert joined_lines("A sentence broken\nover two lines.\n\nNext line!\nLast? no end") == [
        "A sentence broken over two lines.", "Next line!", "Last? no end"]
    assert passage_sentences("Heading\n- Do this first,\nthen that. And more.\n2. Second step.") == [
        "Heading - Do this first, then that.", "And more.", "Second step."]  # only a leading marker is removed


def test_v15_a7_case_line_broken_sentence_is_repaired():
    ev = RunEvidence(_search_trace((A7R_ID, A7R_PASSAGE)))
    # v1.4 split each line on its own: no candidate sentence reached half of the step's content words
    v14 = [s.strip() for line in A7R_PASSAGE.splitlines() for s in _SENT_RE.split(line.strip()) if s.strip()]
    assert max(overlap_share(A7R_STEP, s) for s in v14 if len(s.split()) >= 8) < 0.5
    sent, cid, share = best_sentence(A7R_STEP, [A7R_ID], ev)
    assert (sent, cid, round(share, 2)) == (A7R_NEW, A7R_ID, 0.92)
    raw = _fire_report((A7R_STEP, [A7R_ID], A7R_QUOTE))
    rep, probs, _, _, repairs, _ = assemble(json.dumps(raw), "How should the scene be protected?", ev, question_id="a7")
    assert probs == [] and repairs[0]["new_quote"] == A7R_NEW and rep["applicable_procedure"][0]["quote"] == A7R_NEW


# fix 2: digits of a returned doc_id / chunk_id are not a date (rule 6) and not a number (scorer)
INFO_ID = "TIM-PR-INFO-2008#p004#c01"


def _rule6(text, returned=INFO_ID):
    ev = RunEvidence(_search_trace((returned, "Verify the incident on the CCTV feed before any response is sent.")))
    raw = {"observed_facts": [], "applicable_procedure": [], "interpretation": text,
           "not_available": ["procedure: none applies"]}
    return [p for p in validate_report(raw, "How to verify an incident?", ev) if "clock time or date" in p]


def test_v15_rule6_ignores_digits_of_returned_doc_and_chunk_ids():
    assert _rule6("Per TIM-PR-INFO-2008, verify on CCTV first.") == []
    assert _rule6(f"See {INFO_ID} and tim-pr-info-2008.") == []
    assert _rule6("Per TIM-PR-INFO-2008, verify first.", returned="DOC-X#p001#c00")  # not returned in this run
    assert _rule6("Per TIM-PR-INFO-2008 (updated in 2008), verify first.")  # a bare year is still a date claim
    ev = RunEvidence(_search_trace((INFO_ID, "t")))
    assert ev.doc_ids == {"TIM-PR-INFO-2008"}
    assert without_returned_ids("From TIM-PR-INFO-2008: x; TIM-PR-INFO-20089 stays", ev) == \
        "From  : x; TIM-PR-INFO-20089 stays"


def test_v15_scorer_grounded_numbers_ignore_returned_ids():
    tr = _search_trace((INFO_ID, "Verify the incident on the CCTV feed before any response is sent."))
    rep = {"observed_facts": [], "applicable_procedure": [], "not_available": [],
           "interpretation": "Per TIM-PR-INFO-2008, verify first; 3 units."}
    not_exact, bad = S.grounded(rep, tr)
    assert "2008" not in not_exact and bad == ["3"]  # the 3 is still checked


# fix 3: no numbered rule names in anything the model reads
RULE_NUM_RE = re.compile(r"\brules?\s*#?\d", re.I)


def test_v15_no_numbered_rule_names_in_model_facing_texts():
    prompt = (REPO / "prompts" / "assistant_system_v1_5.txt").read_text(encoding="utf-8")
    assert G.PROMPT_FILE.read_text(encoding="utf-8").startswith(prompt)  # v1.7: equal to the v1_5 text
    for p in (prompt, G.PROMPT_FILE.read_text(encoding="utf-8")):
        assert not re.search(r"^\s*\d+[.)]\s", p, re.M) and not RULE_NUM_RE.search(p)
    v0 = (REPO / "prompts" / "assistant_system_v0.txt").read_text(encoding="utf-8")
    assert [re.sub(r"^\d\. ", "- ", x) for x in v0.splitlines()] == prompt.splitlines()  # only the numbering changed
    tool_texts = [t.description for t in make_tools(FakeClient(), "B2")]
    for text in [G.REPORT_INSTRUCTION, G.RETRY_KEYS_NOTE, G.CODE_SEARCH_NOTE, SCHEMA_HINT, *tool_texts]:
        assert not RULE_NUM_RE.search(text)
    # every validator problem as the model sees it in a retry message
    bad = {"observed_facts": [{"text": "rear-end at 10:30", "event_ids": ["evt_123456"]}],
           "applicable_procedure": [{"text": "Call the bomb squad now please", "chunk_ids": ["DOC-A#p012#c03"],
                                     "quote": "short"}, {"text": "x", "chunk_ids": ["DOC-Q#p001#c00"], "quote": "q"}],
           "interpretation": "", "not_available": []}
    _, probs, *_ = assemble(json.dumps(bad), "Report on evt_900001 and zone_C", EV1)
    _, probs2, *_ = assemble("{}", "How to verify?", RunEvidence([]))
    _, probs3, *_ = assemble("no json", "How to verify?", RunEvidence([]))
    assert len(probs + probs2 + probs3) >= 9
    for p in probs + probs2 + probs3:
        assert not RULE_NUM_RE.search(p), p


# fix 4: a retry reply that is only steps
PREV = {**GOOD, "applicable_procedure": [{**GOOD["applicable_procedure"][0], "quote": NOT_IN_PASSAGE_QUOTE}]}
PREV_PROBS = [f"applicable_procedure[0]: {QUOTE_NOT_FOUND}"]
STEP = GOOD["applicable_procedure"][0]


@pytest.mark.parametrize("reply", [json.dumps(STEP), json.dumps([STEP]), "<think>x</think>```json\n" + json.dumps([STEP])
                                   + "\n```"])
def test_v15_retry_with_only_steps_is_merged_as_applicable_procedure(reply):
    rep, probs, _, kept, _, changes = assemble(reply, Q1, EV1, previous=(PREV, PREV_PROBS))
    assert probs == [] and changes["retry_steps_only"] is True
    assert kept == ["observed_facts", "interpretation", "not_available"]
    assert rep["applicable_procedure"] == [STEP] and rep["observed_facts"] == GOOD["observed_facts"]


def test_v15_retry_steps_merge_skips_sections_with_problems_and_validates_as_usual():
    probs_prev = PREV_PROBS + ["interpretation is empty"]
    rep, probs, _, kept, _, changes = assemble(json.dumps(STEP), Q1, EV1, previous=(PREV, probs_prev))
    assert changes["retry_steps_only"] and kept == ["observed_facts", "not_available"]
    assert probs == ["interpretation is empty"]
    # the dev v1.4 run2 d2 retry: wrong key names -> the schema check rejects it (no renaming)
    d2 = json.dumps({"step_text": "Move crash vehicles as soon as permitted",
                     "quote": "Practice safe, quick clearance; move crash vehicles as soon as permitted."})
    _, probs, _, _, _, changes = assemble(d2, Q1, EV1, previous=(PREV, PREV_PROBS))
    assert changes["retry_steps_only"] and "applicable_procedure.0.text: Field required" in probs[0]


def test_v15_retry_steps_only_applies_to_a_retry_and_to_step_objects():
    assert retry_steps(json.dumps(GOOD)) is None             # a full report
    assert retry_steps(json.dumps({"answer": "x"})) is None  # no step key
    assert retry_steps("[]") is None and retry_steps("no json") is None
    assert retry_steps(json.dumps([STEP, {"note": "x"}])) is None  # every item must be a step object
    _, probs, _, _, _, changes = assemble(json.dumps(STEP), Q1, EV1)  # first attempt: not merged
    assert changes["retry_steps_only"] is False and any("the report is empty" in p for p in probs)


def test_v15_retry_steps_through_the_graph():
    out, llm = run_graph([call("get_event", {"event_id": "evt_900001"}), call("search_procedures", {"query": "v"}, "c2"),
                          "done", json.dumps(PREV), json.dumps([STEP])], Q1)
    assert out["valid"] and out["report_attempts"] == 2
    v = _validate_records(out)
    assert [r["retry_steps_only"] for r in v] == [False, True]
    assert v[1]["kept_from_previous_attempt"] == ["observed_facts", "interpretation", "not_available"]


# fix 5: the code searches when the model never called search_procedures
NO_ENTITY_Q = "How should an operator verify a reported incident?"
NA_ONLY = {"observed_facts": [], "applicable_procedure": [], "interpretation": "No procedure was looked up.",
           "not_available": ["procedure: not searched"]}
PROC_ANSWER = {"observed_facts": [], "applicable_procedure": [STEP], "interpretation": "Verify first.",
               "not_available": []}


def test_v15_missing_search_triggers_a_code_search_before_the_retry():
    llm = FakeLLM(["I will answer directly.", json.dumps(NA_ONLY), json.dumps(PROC_ANSWER)])
    client = FakeClient()
    out = G.run(G.build_graph(llm, client, "B2"), NO_ENTITY_Q, system_prompt="SYS")
    assert out["valid"] and out["report_attempts"] == 2, out["problems"]
    v = _validate_records(out)
    assert v[0]["problems"] == [SEARCH_NOT_CALLED] and v[1]["problems"] == []
    searches = [t for t in out["trace"] if t["kind"] == "tool" and t["name"] == "search_procedures"]
    assert len(searches) == 1 and searches[0]["code_search"] is True and not searches[0].get("prefetch")
    assert searches[0]["args"] == {"query": NO_ENTITY_Q, "k": 3} and searches[0]["k_used"] == 3
    assert client.calls == [("/procedures/search", {"q": NO_ENTITY_Q, "k": 3})]
    # the order in the trace: report 1, validate 1, code search, report 2, validate 2
    kinds = [t["kind"] + ("/code_search" if t.get("code_search") else "") for t in out["trace"]]
    assert kinds[-5:] == ["report", "validate", "tool/code_search", "report", "validate"]
    # the retry sees the results as a tool turn, and the retry message explains it without the stale problem
    retry_msgs = llm.seen[-1]
    tool_msgs = [m for m in retry_msgs if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1 and "DOC-A#p012#c03" in tool_msgs[0].content
    assert retry_msgs[-2] is tool_msgs[0] and isinstance(retry_msgs[-1], HumanMessage)
    assert G.CODE_SEARCH_NOTE in retry_msgs[-1].content and SEARCH_NOT_CALLED not in retry_msgs[-1].content


def test_v15_no_code_search_when_the_model_searched_or_the_question_names_an_event():
    out, _ = run_graph(["done", json.dumps({**NA_ONLY, "interpretation": ""}), json.dumps(NA_ONLY)], NO_ENTITY_Q)
    assert sum(1 for t in out["trace"] if t.get("code_search")) == 1  # rule-5 search problem -> one code search
    out, _ = run_graph([call("search_procedures", {"query": "verify"}), "done", json.dumps({**NA_ONLY, "interpretation": ""}),
                        json.dumps(NA_ONLY)], NO_ENTITY_Q)
    assert not any(t.get("code_search") for t in out["trace"])  # the model searched: other problem, no code search
    out, _ = run_graph([call("get_event", {"event_id": "evt_900001"}), "done", "not json", json.dumps(GOOD)], Q1)
    assert not any(t.get("code_search") for t in out["trace"])


def test_v15_scorer_does_not_count_a_code_search_as_a_model_call():
    q = {"id": "p", "kind": "procedure", "expected_tools": ["search_procedures"], "expected_args": {},
         "checks": {"procedure_steps_min": 1}}
    ans = {"observed_facts": [], "applicable_procedure": [{"text": STEP_OK, "chunk_ids": ["DOC-A#p012#c03"],
                                                           "quote": QUOTE_OK}],
           "interpretation": "i", "not_available": []}
    tr = trace_of(("search_procedures", {"query": NO_ENTITY_Q, "k": 3}))
    tr[0]["code_search"] = True
    res = _res(ans, NO_ENTITY_Q, tr)
    sc = S.score(q, res, None)
    assert sc["tools"] is True and sc["system_pass"] is True  # the system made the call
    assert sc["model_parts"]["own_search_procedures"] is False and sc["model_pass"] is False
    row = S.make_row(q, sc, res)
    assert row["tool_calls"] == [f'search_procedures({json.dumps({"query": NO_ENTITY_Q, "k": 3})}) [code_search]']


# fix 6: the one event of the run fills an empty event_ids
def test_v15_empty_event_ids_get_the_single_event_of_the_run():
    ev = RunEvidence(trace_of(("get_event", {"event_id": "evt_900002"})))
    raw = {"observed_facts": [{"text": "Status: confirmed.", "event_ids": []}, {"text": "In zone_B."},
                              {"text": "Confirmed.", "event_ids": ["evt_900002"]}],
           "applicable_procedure": [], "interpretation": "i", "not_available": []}
    rep, probs, _, _, _, changes = assemble(json.dumps(raw), "Status of evt_900002?", ev, question_id="a2")
    assert probs == [] and [f["event_ids"] for f in rep["observed_facts"]] == [["evt_900002"]] * 3
    assert changes["code_filled_event_ids"] == [{"question_id": "a2", "fact": 0, "event_id": "evt_900002"},
                                                {"question_id": "a2", "fact": 1, "event_id": "evt_900002"}]


def test_v15_event_ids_are_not_filled_unless_exactly_one_event_was_returned():
    raw = {"observed_facts": [{"text": "Status: confirmed.", "event_ids": []}]}
    two = RunEvidence(trace_of(("get_event", {"event_id": "evt_900002"}), ("get_event", {"event_id": "evt_900001"})))
    none = RunEvidence(trace_of(("get_event", {"event_id": "evt_999999"})))  # not found: no event returned
    listed = RunEvidence(trace_of(("get_events", {"zone": None})))          # get_events returned two events
    for ev in (two, none, listed):
        r = json.loads(json.dumps(raw))
        assert fill_event_ids(r, ev) == [] and r["observed_facts"][0]["event_ids"] == []


def test_v15_filled_event_ids_are_recorded_in_the_trace():
    ans = {**GOOD, "observed_facts": [{"text": "Its collision type rear-end is not confirmed.", "event_ids": []}]}
    out, _ = run_graph([call("get_event", {"event_id": "evt_900001"}), call("search_procedures", {"query": "v"}, "c2"),
                        "done", json.dumps(ans)], Q1)
    assert out["valid"] and out["report"]["observed_facts"][0]["event_ids"] == ["evt_900001"]
    assert _validate_records(out)[0]["code_filled_event_ids"] == [{"question_id": None, "fact": 0,
                                                                   "event_id": "evt_900001"}]


# ---- v1.6: thinking off (/no_think), reply length cap (num_predict), reply parts in the trace
import hashlib  # noqa: E402

from assistant.report import LENGTH_CUT_PROBLEM, split_think  # noqa: E402

V0_PROMPT_SHA = "cffb75c58db37c29065f9d9a1bae17ccf74876572353ed272de4a5f4a757fa16"
V15_PROMPT_SHA = "ea5b2e18beb4445ec0938efdd916ad70841c855b746cc9332f161d20f232b6e3"
V16_PROMPT_SHA = "0463dce42901375d8a84fb7d813c281bad8dfb672ee2cb8160c1614134bd6899"
SEARCH_CALL = {"name": "search_procedures", "args": {"query": "v"}, "id": "c2"}


def reply(content, prompt=1000, ev=100, reason="stop", tool_calls=None):
    """A model reply with the usage fields Ollama returns."""
    return AIMessage(content=content, tool_calls=tool_calls or [],
                     response_metadata={"prompt_eval_count": prompt, "eval_count": ev, "done_reason": reason})


def _calls(out):
    return [t for t in out["trace"] if t["kind"] in ("model", "report")]


# change 1
def test_v16_prompt_is_v15_plus_a_no_think_line_and_older_prompts_are_unchanged():
    v15 = (REPO / "prompts" / "assistant_system_v1_5.txt").read_bytes()
    v16 = (REPO / "prompts" / "assistant_system_v1_6.txt").read_bytes()  # v1.7: PROMPT_FILE is now v1_7
    assert hashlib.sha256(v16).hexdigest() == V16_PROMPT_SHA
    assert v16 == v15 + b"/no_think\n" and v16.decode("utf-8").splitlines()[-1] == "/no_think"
    assert hashlib.sha256(v15).hexdigest() == V15_PROMPT_SHA
    assert hashlib.sha256((REPO / "prompts" / "assistant_system_v0.txt").read_bytes()).hexdigest() == V0_PROMPT_SHA


def test_v16_run_sends_the_prompt_file_as_the_system_message():
    llm = FakeLLM(["done", json.dumps(BASE)])
    G.run(G.build_graph(llm, FakeClient(), "B2"), "Type of evt_900002?")  # default system prompt = PROMPT_FILE
    assert llm.seen[0][0].content == G.PROMPT_FILE.read_text(encoding="utf-8")  # v1.7: the v1_7 prompt


# change 2: the Ollama request
def test_v16_make_llm_sends_num_predict_and_think_false_with_the_build_settings(monkeypatch):
    import httpx
    caps = {"capabilities": ["completion", "tools", "thinking"]}
    monkeypatch.setattr(httpx, "post", lambda *a, **k: type("R", (), {"json": lambda self: caps})())
    llm = G.make_llm("qwen3:4b")
    p = llm._chat_params([HumanMessage("x")])
    assert G.NUM_PREDICT == 2048 and G.NUM_CTX == 8192
    assert p["options"] == {"num_ctx": 8192, "num_predict": 2048, "temperature": 0, "seed": 0}
    assert p["think"] is False and p["keep_alive"] == "15m"


# change 2: prompt tokens + num_predict against num_ctx, for every model and report call
def test_v16_context_check_is_recorded_for_every_model_and_report_call():
    out, _ = run_graph([reply("", 5000, 30, tool_calls=[SEARCH_CALL]), reply("done", 6200, 10),
                        reply(json.dumps(GOOD), 6144, 300)], Q1)
    assert out["valid"]
    checks = [c["context_check"] for c in _calls(out)]
    assert checks == [
        {"prompt_tokens": 5000, "num_predict": 2048, "num_ctx": 8192, "prompt_plus_num_predict": 7048,
         "within_num_ctx": True},
        {"prompt_tokens": 6200, "num_predict": 2048, "num_ctx": 8192, "prompt_plus_num_predict": 8248,
         "within_num_ctx": False},
        {"prompt_tokens": 6144, "num_predict": 2048, "num_ctx": 8192, "prompt_plus_num_predict": 8192,
         "within_num_ctx": True}]
    assert [c["cut_at_length"] for c in _calls(out)] == [False, False, False]


def test_v16_context_check_without_usage_fields():
    out, _ = run_graph(["done", json.dumps(BASE)], "Type of evt_900002?")  # FakeLLM replies carry no usage fields
    c = _calls(out)[0]
    assert c["context_check"]["prompt_tokens"] is None and c["context_check"]["within_num_ctx"] is None
    assert c["cut_at_length"] is False


# change 2: a reply cut at the length limit
@pytest.mark.parametrize("ev,reason,cut", [(2048, "length", True), (1500, "length", True), (2048, "stop", True),
                                           (2047, "stop", False)])
def test_v16_cut_at_length_rule(ev, reason, cut):
    assert G.call_facts(reply("x", 100, ev, reason), lambda t: 0)["cut_at_length"] is cut


def test_v16_report_cut_at_length_is_invalid_and_the_retry_says_why():
    cut = reply("reasoning that never ends", 3000, 2048, "length")
    out, llm = run_graph([call("search_procedures", {"query": "v"}), "done", cut, reply(json.dumps(GOOD), 3100, 300)],
                         Q1)
    v = _validate_records(out)
    assert v[0]["cut_at_length"] is True and v[0]["problems"][0] == LENGTH_CUT_PROBLEM
    assert v[1]["cut_at_length"] is False and v[1]["problems"] == []
    assert LENGTH_CUT_PROBLEM in llm.seen[-1][-1].content  # the retry message
    assert out["valid"] and out["report_attempts"] == 2


def test_v16_complete_json_cut_at_length_is_still_invalid():
    cut = reply(json.dumps(GOOD), 3000, 2048, "length")
    out, _ = run_graph([call("search_procedures", {"query": "v"}), "done", cut, cut], Q1)
    assert [x["problems"] for x in _validate_records(out)] == [[LENGTH_CUT_PROBLEM], [LENGTH_CUT_PROBLEM]]
    assert not out["valid"] and out["answer"]["failure"] == FAILURE_MESSAGE
    assert out["problems"] == [LENGTH_CUT_PROBLEM]


def test_v16_tool_round_cut_at_length_is_recorded_only():
    out, _ = run_graph([call("search_procedures", {"query": "v"}), reply("thinking", 2000, 2048, "length"),
                        json.dumps(GOOD)], Q1)
    assert [c["cut_at_length"] for c in _calls(out)] == [False, True, False]
    assert out["valid"] and _validate_records(out)[0]["problems"] == []


# change 3: characters and tokens before and after </think>
def test_v16_split_think():
    assert split_think("plan a b</think>\n\n{}") == ("plan a b</think>", "\n\n{}")
    assert split_think("no tag") == ("", "no tag")
    assert split_think("a</think>b</think>c") == ("a</think>b</think>", "c")
    assert split_think("") == ("", "") and split_think(None) == ("", "")


def test_v16_reply_parts_are_recorded_for_every_model_and_report_call():
    out, _ = run_graph([reply("I will search.</think>\n\n", tool_calls=[SEARCH_CALL]), reply("done"),
                        reply("check the ids</think>\n\n" + json.dumps(GOOD))], Q1)
    parts = [c["reply_parts"] for c in _calls(out)]
    assert parts[0] == {"before_think_chars": len("I will search.</think>"), "before_think_tokens": 3,
                        "after_think_chars": 2, "after_think_tokens": 0, "has_think_close": True}
    assert parts[1] == {"before_think_chars": 0, "before_think_tokens": 0, "after_think_chars": 4,
                        "after_think_tokens": 1, "has_think_close": False}
    assert parts[2]["before_think_chars"] == len("check the ids</think>") and parts[2]["before_think_tokens"] == 3
    assert parts[2]["after_think_chars"] == len("\n\n" + json.dumps(GOOD))
    assert out["valid"]


def test_v16_build_graph_uses_the_given_token_counter():
    llm = FakeLLM([reply("a b c d</think>x y")])
    llm.replies.append(json.dumps(BASE))
    out = G.run(G.build_graph(llm, FakeClient(), "B2", count_tokens=lambda t: 7 if t else 0), "Type of evt_900002?",
                system_prompt="SYS")
    assert _calls(out)[0]["reply_parts"]["before_think_tokens"] == 7 == _calls(out)[0]["reply_parts"]["after_think_tokens"]


def test_v16_qwen3_token_counter_reads_the_local_cache():
    try:
        n = REAL_TOKEN_COUNTER("</think>")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"Qwen3-4B tokenizer.json is not in the local Hugging Face cache: {e}")
    assert n == 1 and REAL_TOKEN_COUNTER("") == 0 and REAL_TOKEN_COUNTER("hello world") == 2


# the runner lists length cuts and shows num_predict
def test_v16_scorer_row_lists_length_cuts_and_header_shows_num_predict():
    out, _ = run_graph([call("search_procedures", {"query": "v"}), reply("thinking", 2000, 2048, "length"),
                        json.dumps(GOOD)], Q1)
    q = {"id": "x1", "kind": "procedure", "expected_tools": ["get_event", "search_procedures"], "expected_args": {},
         "checks": {}}
    row = S.make_row(q, S.score(q, out, None), out)
    assert row["length_cuts"] == ["model round 2"]
    meta = {"questions_file": "q.json", "run_utc": "now", "inputs_sha256": {"q.json": "0" * 64}, "num_predict": 2048,
            "system_prompt_sha256": "1" * 64, "warmup_s": 1.0, "warmup_answer": "OK", "gpu_used_before": "1 MiB",
            "gpu_used_after": "2 MiB", "ollama_ps": [], "num_ctx": 8192}  # v1.8: num_ctx comes from meta
    text = "\n".join(S.report_lines(meta, [row], S.A / "dev_runs_v1"))
    assert "num_ctx 8192, num_predict 2048" in text and "assistant_system_v1_8.txt" in text  # v1.8 prompt
    assert "replies cut at the length limit (num_predict): ['model round 2']" in text


# ---- v1.7: the non-thinking model qwen3:4b-instruct-2507-q4_K_M and the v1_7 prompt (= v1_5)
V17_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
V17_DIGEST = "0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0"
V16_DIGEST = "359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7"


def test_v17_prompt_is_v15_exactly_without_no_think_and_older_prompts_are_unchanged():
    v17 = (REPO / "prompts" / "assistant_system_v1_7.txt").read_bytes()  # v1.8: PROMPT_FILE is now v1_8
    assert v17 == (REPO / "prompts" / "assistant_system_v1_5.txt").read_bytes()
    assert hashlib.sha256(v17).hexdigest() == V15_PROMPT_SHA and b"no_think" not in v17
    for name, digest in (("v0", V0_PROMPT_SHA), ("v1_5", V15_PROMPT_SHA), ("v1_6", V16_PROMPT_SHA)):
        assert hashlib.sha256((REPO / "prompts" / f"assistant_system_{name}.txt").read_bytes()).hexdigest() == digest


def test_v17_run_sends_the_v17_prompt_without_no_think():
    llm = FakeLLM(["done", json.dumps(BASE)])
    G.run(G.build_graph(llm, FakeClient(), "B2"), "Type of evt_900002?")
    system = llm.seen[0][0].content
    assert system == (REPO / "prompts" / "assistant_system_v1_5.txt").read_text(encoding="utf-8")
    assert "/no_think" not in system and "/think" not in system


def test_v17_runner_checks_the_instruct_digest():
    # v1.8: the model and digest come from S.MODELS["instruct"]; ollama_digest takes the tag
    assert (S.MODELS["instruct"]["tag"], S.MODELS["instruct"]["digest"]) == (V17_MODEL, V17_DIGEST)
    tags = {"models": [{"name": "qwen3:4b", "digest": V16_DIGEST}, {"name": V17_MODEL, "digest": V17_DIGEST}]}
    http = type("H", (), {"get": lambda self, url: type("R", (), {"json": lambda r: tags})()})()
    assert S.ollama_digest(http, V17_MODEL) == V17_DIGEST
    tags["models"] = [{"name": "qwen3:4b", "digest": V16_DIGEST}]
    assert S.ollama_digest(http, V17_MODEL) is None  # the instruct model missing -> the runner stops


@pytest.mark.parametrize("caps, think", [(["tools", "thinking", "completion"], False), (["tools", "completion"], None)])
def test_v17_make_llm_sends_think_false_only_with_the_thinking_capability(monkeypatch, caps, think):
    import httpx
    monkeypatch.setattr(httpx, "post", lambda *a, **k: type("R", (), {"json": lambda self: {"capabilities": caps}})())
    llm = G.make_llm(V17_MODEL)
    p = llm._chat_params([HumanMessage("x")])
    assert llm.reasoning is think and p.get("think") is think
    assert p["options"] == {"num_ctx": 8192, "num_predict": 2048, "temperature": 0, "seed": 0}
    assert p["model"] == V17_MODEL and p["keep_alive"] == "15m"


def test_v17_header_shows_the_instruct_model_and_digest():
    out, _ = run_graph([call("search_procedures", {"query": "v"}), "done", json.dumps(GOOD)], Q1)
    q = {"id": "x1", "kind": "procedure", "expected_tools": ["get_event", "search_procedures"], "expected_args": {},
         "checks": {}}
    row = S.make_row(q, S.score(q, out, None), out)
    meta = {"questions_file": "q.json", "run_utc": "now", "inputs_sha256": {"q.json": "0" * 64}, "num_predict": 2048,
            "system_prompt_sha256": "1" * 64, "warmup_s": 1.0, "warmup_answer": "OK", "gpu_used_before": "1 MiB",
            "gpu_used_after": "2 MiB", "ollama_ps": [],
            "model_key": "instruct", "model": V17_MODEL, "digest": V17_DIGEST, "num_ctx": 8192}  # v1.8: from meta
    text = "\n".join(S.report_lines(meta, [row], S.A / "dev_runs_v1"))
    assert f"model {V17_MODEL} digest 0edcdef34593 (instruct, v1.8)" in text and "PROVISIONAL" not in text


# ---- v1.8 (results/assistant/dev_run_v1_8_report.md): F1-F5 from quote_rejection_diagnosis_v1_7.md, one flag each
from assistant.report import (F1, F2, F3, F4, F5, FLAG_NAMES, QUOTE_NOT_FOUND, QUOTE_TOO_SHORT,  # noqa: E402
                              ROLLOVER_PROBLEM, reattribute_chunks, rollover_claim, text_units, whole_unit,
                              without_list_markers)

ALL_ON = {f: True for f in (F1, F2, F3, F4, F5)}  # v1.9: the v1.8 flags only (FLAG_NAMES now also has G1-G5)
V19_G_OFF = {"G1_code_quote_selection": False, "G2_planning_step": False, "G3_more_report_attempts": False,
             "G4_prompt_example": False, "G5_json_schema_output": False}
V110_H_OFF = {"H1_presence_penalty": False, "H2_prompt_limits": False, "H3_loop_diagnostics": False}  # v1.10
V18_PROMPT_SHA = V15_PROMPT_SHA  # v1_8 = v1_7 = v1_5 byte for byte
# a passage in the shape of SSP-FOG-2010#p007#c05 / #p009#c03 (list items on their own lines)
LIST_ID, OTHER_ID, THIRD_ID = "SSP-FOG-2010#p009#c03", "SSP-FOG-2010#p007#c05", "TIM-PR-HAZMAT-2008#p009#c07"
LIST_PASSAGE = ("Your priorities at a crash scene are:\n1. Preserve the well being of responders, injured persons, and "
                "passing motorists.\n2. Set up emergency temporary traffic controls.\n3. Prevent secondary crashes by "
                "warning approaching traffic.\n- Do not approach a completely involved vehicle. There is risk of a "
                "tire or the fuel tank exploding.\n- Set up TTCs.")
OTHER_PASSAGE = ("Continue working on an ongoing basis:\n- Take quick action to contain or absorb spilled vehicle fluids."
                 "\n- Relocate spilled non-hazardous cargo to open an additional lane.")
PROC_Q = "how do we protect the end of the queue behind a crash?"


def _proc(*steps, interpretation="Procedure from the library."):
    return {"observed_facts": [], "interpretation": interpretation, "not_available": [],
            "applicable_procedure": [{"text": s, "chunk_ids": c, "quote": q} for s, c, q in steps]}


def _ev(*passages):
    return RunEvidence(_search_trace(*passages))


def test_v18_flags_are_all_on_in_the_graph_and_recorded_in_every_validate_record():
    # v1.9: FLAGS also has G1-G5, all off by default; v1.10: and H1-H3, all off by default
    assert G.FLAGS == {**ALL_ON, **V19_G_OFF, **V110_H_OFF} and set(FLAG_NAMES) == {
        "F1_short_whole_unit_quote", "F2_chunk_reattribution", "F3_list_marker_normalisation",
        "F4_intent_code_search", "F5_rollover_rule"} | set(V19_G_OFF) | set(V110_H_OFF)
    out, _ = run_graph([call("search_procedures", {"query": "v"}), "done", json.dumps(GOOD)], Q1)
    assert _validate_records(out)[0]["flags"] == {**ALL_ON, **V19_G_OFF, **V110_H_OFF}
    llm = FakeLLM([call("search_procedures", {"query": "v"}), "done", json.dumps(GOOD)])
    out = G.run(G.build_graph(llm, FakeClient(), "B2", flags={F2: False}), Q1, system_prompt="SYS")
    assert _validate_records(out)[0]["flags"] == {**ALL_ON, **V19_G_OFF, **V110_H_OFF, F2: False}  # overrides FLAGS


def test_v18_prompt_is_v17_byte_for_byte_and_older_prompts_are_unchanged():
    assert G.PROMPT_FILE.name == "assistant_system_v1_8.txt"
    v18 = G.PROMPT_FILE.read_bytes()
    assert v18 == (REPO / "prompts" / "assistant_system_v1_7.txt").read_bytes()
    assert hashlib.sha256(v18).hexdigest() == V18_PROMPT_SHA
    for name, digest in (("v0", V0_PROMPT_SHA), ("v1_5", V15_PROMPT_SHA), ("v1_6", V16_PROMPT_SHA),
                         ("v1_7", V15_PROMPT_SHA)):
        assert hashlib.sha256((REPO / "prompts" / f"assistant_system_{name}.txt").read_bytes()).hexdigest() == digest


# F1: a short quote that is a complete unit of the cited passage
def test_v18_text_units_split_at_lines_list_markers_and_sentence_ends():
    assert text_units(LIST_PASSAGE) == [
        "Your priorities at a crash scene are:",
        "Preserve the well being of responders, injured persons, and passing motorists.",
        "Set up emergency temporary traffic controls.", "Prevent secondary crashes by warning approaching traffic.",
        "Do not approach a completely involved vehicle.", "There is risk of a tire or the fuel tank exploding.",
        "Set up TTCs."]
    assert text_units("guidance: - Notify dispatch immediately. - Remain upwind.") == [
        "guidance:", "Notify dispatch immediately.", "Remain upwind."]  # inline markers after : and .


@pytest.mark.parametrize("quote, whole", [
    ("Set up TTCs.", True), ("Set up TTCs", True), ("set up ttcs.", True),  # list item; end mark and case ignored
    ("Do not approach a completely involved vehicle.", True),  # a sentence bounded by a marker and a sentence end
    ("Prevent secondary crashes by warning approaching traffic", True),  # numbered item, no final period
    ("Set up", False), ("arrival at a vehicle fire", False), ("There is risk of a tire", False),  # fragments
    ("Set up TTCs. Set up", False), ("", False)])
def test_v18_whole_unit(quote, whole):
    assert whole_unit(quote, [LIST_PASSAGE]) is whole


def test_v18_f1_accepts_a_short_whole_list_item_and_records_it():
    raw = _proc(("Set up TTCs.", [LIST_ID], "Set up TTCs."),
                ("Set up emergency temporary traffic controls.", [LIST_ID], "Set up emergency temporary traffic controls."))
    ev = _ev((LIST_ID, LIST_PASSAGE))
    assert validate_report(raw, PROC_Q, ev) == [f"applicable_procedure[0]: {QUOTE_TOO_SHORT}",
                                                f"applicable_procedure[1]: {QUOTE_TOO_SHORT}"]  # v1.7 / flags off
    notes = {}
    assert validate_report(raw, PROC_Q, ev, ALL_ON, notes) == [] and notes == {"short_whole_unit_quotes": [0, 1]}
    _, probs, _, _, _, changes = assemble(json.dumps(raw), PROC_Q, ev, flags=ALL_ON)
    assert probs == [] and changes["short_whole_unit_quotes"] == [0, 1]


def test_v18_f1_still_rejects_a_short_fragment_and_rule_8_still_applies():
    ev = _ev((LIST_ID, LIST_PASSAGE))
    frag = _proc(("Set up.", [LIST_ID], "Set up"))  # passes rule 8; a fragment of "Set up TTCs." / "Set up emergency..."
    assert validate_report(frag, PROC_Q, ev, ALL_ON) == [f"applicable_procedure[0]: {QUOTE_TOO_SHORT}"]
    unrelated = _proc(("Close both directions of the highway with flares and cones.", [LIST_ID], "Set up TTCs."))
    assert validate_report(unrelated, PROC_Q, ev, ALL_ON) == [f"applicable_procedure[0]: {OVERLAP_PROBLEM}"]
    assert validate_report(frag, PROC_Q, ev, {**ALL_ON, F1: False}) == [f"applicable_procedure[0]: {QUOTE_TOO_SHORT}"]


# F2: chunk re-attribution
def test_v18_f2_moves_the_citation_to_the_one_returned_passage_that_has_the_quote():
    step = "Take quick action to contain or absorb spilled vehicle fluids."
    raw = _proc((step, [THIRD_ID], step))  # held-out style h8 case: the quote is in OTHER_ID, not in THIRD_ID
    ev = _ev((LIST_ID, LIST_PASSAGE), (OTHER_ID, OTHER_PASSAGE), (THIRD_ID, "Pre-plan diversion routes."))
    assert validate_report(raw, PROC_Q, ev, ALL_ON) == [f"applicable_procedure[0]: {QUOTE_NOT_FOUND}"]
    rep, probs, _, _, _, changes = assemble(json.dumps(raw), PROC_Q, ev, question_id="h8", flags=ALL_ON)
    assert probs == [] and rep["applicable_procedure"][0]["chunk_ids"] == [OTHER_ID]
    assert changes["chunk_reattribution"] == [{"question_id": "h8", "step_index": 0, "old_chunk_ids": [THIRD_ID],
                                               "new_chunk_id": OTHER_ID}]


def test_v18_f2_changes_nothing_with_zero_or_two_other_passages_an_unreturned_id_or_the_flag_off():
    step = "Take quick action to contain or absorb spilled vehicle fluids."
    two = _ev((OTHER_ID, OTHER_PASSAGE), ("COPY#p001#c00", OTHER_PASSAGE), (THIRD_ID, "Pre-plan diversion routes."))
    none = _ev((LIST_ID, LIST_PASSAGE), (THIRD_ID, "Pre-plan diversion routes."))
    one = _ev((OTHER_ID, OTHER_PASSAGE), (THIRD_ID, "Pre-plan diversion routes."))
    for ev, cited, flags in ((two, [THIRD_ID], ALL_ON), (none, [THIRD_ID], ALL_ON), (one, ["123456"], ALL_ON),
                             (one, [THIRD_ID], {**ALL_ON, F2: False}), (one, [THIRD_ID], None)):
        raw = _proc((step, cited, step))
        assert reattribute_chunks(raw, ev, flags) == [] and raw["applicable_procedure"][0]["chunk_ids"] == cited
    raw = _proc((step, [OTHER_ID], step))  # already cites the right passage: nothing to do
    assert reattribute_chunks(raw, one, ALL_ON) == []


def test_v18_f2_through_the_graph_is_recorded_in_the_trace_and_the_summary_row():
    step = "Take quick action to contain or absorb spilled vehicle fluids."
    class TwoChunkClient(FakeClient):
        def get(self, path, **params):
            if path == "/procedures/search":
                self.calls.append((path, params))
                return {"results": [{"chunk_id": OTHER_ID, "doc_id": "SSP-FOG-2010", "section_path": "s",
                                     "page_start": 7, "page_end": 7, "text": OTHER_PASSAGE},
                                    {"chunk_id": THIRD_ID, "doc_id": "TIM-PR-HAZMAT-2008", "section_path": "s",
                                     "page_start": 9, "page_end": 9, "text": "Pre-plan diversion routes."}]}, None
            return super().get(path, **params)
    llm = FakeLLM([call("search_procedures", {"query": "spill"}), "done", json.dumps(_proc((step, [THIRD_ID], step)))])
    out = G.run(G.build_graph(llm, TwoChunkClient(), "B2"), PROC_Q, system_prompt="SYS", question_id="h8")
    assert out["valid"] and out["report_attempts"] == 1
    rec = {"question_id": "h8", "step_index": 0, "old_chunk_ids": [THIRD_ID], "new_chunk_id": OTHER_ID}
    assert _validate_records(out)[0]["chunk_reattribution"] == [rec]
    q = {"id": "h8", "kind": "procedure", "expected_tools": ["search_procedures"], "expected_args": {}, "checks": {}}
    row = S.make_row(q, S.score(q, out, None), out)
    assert row["chunk_reattributions"] == [{"attempt": 1, **rec}]


# F3: list markers removed from quote and passage
def test_v18_without_list_markers():
    assert without_list_markers("2. Set up controls.\n3. Prevent crashes.") == "Set up controls. Prevent crashes."
    assert without_list_markers("including:\n• Visual detection via CCTV") == "including: Visual detection via CCTV"
    assert without_list_markers("quickly. • deploy a cone taper. - place signs") == "quickly. deploy a cone taper. place signs"
    assert without_list_markers("see 8.6.11 and 8.6.12. Use 3 cones - or more.") == \
        "see 8.6.11 and 8.6.12. Use 3 cones - or more."  # numbers and a dash inside a sentence stay


def test_v18_f3_finds_a_quote_across_list_items_and_after_a_bullet():
    two_items = "Set up emergency temporary traffic controls. Prevent secondary crashes by warning approaching traffic."
    raw = _proc((two_items, [LIST_ID], two_items))
    ev = _ev((LIST_ID, LIST_PASSAGE))
    assert validate_report(raw, PROC_Q, ev, {**ALL_ON, F3: False}) == [f"applicable_procedure[0]: {QUOTE_NOT_FOUND}"]
    assert validate_report(raw, PROC_Q, ev, ALL_ON) == []
    bullet = ("TMC-OPS-HB#p115#c00", "Detected incidents are those for which the operator has firsthand knowledge "
                                     "including:\n• Visual detection via CCTV\n• Radio reports")
    quote = "Detected incidents are those for which the operator has firsthand knowledge including: Visual detection via CCTV"
    raw = _proc(("Detected incidents are those the operator has firsthand knowledge of, including visual detection via "
                 "CCTV.", [bullet[0]], quote))
    assert validate_report(raw, PROC_Q, _ev(bullet), ALL_ON) == []
    assert validate_report(raw, PROC_Q, _ev(bullet)) == [f"applicable_procedure[0]: {QUOTE_NOT_FOUND}"]


def test_v18_f3_does_not_normalise_other_characters():
    ev = _ev(("D#p001#c00", "Keep left - right signs along the taper are used at night."))
    raw = _proc(("Keep left right signs along the taper at night.", ["D#p001#c00"],
                 "Keep left – right signs along the taper are used at night."))  # en dash vs hyphen
    assert validate_report(raw, PROC_Q, ev, ALL_ON) == [f"applicable_procedure[0]: {QUOTE_NOT_FOUND}"]


# F4: code search when steps cite chunk_ids but nothing was searched
BAD_STEP = {"text": STEP_OK, "chunk_ids": ["123456"], "quote": QUOTE_OK}
INVENTED = {**GOOD, "applicable_procedure": [BAD_STEP]}


def test_v18_f4_invalid_chunk_without_search_triggers_a_code_search_before_the_retry():
    llm = FakeLLM(["done", json.dumps(INVENTED), json.dumps(GOOD)])
    client = FakeClient()
    out = G.run(G.build_graph(llm, client, "B2"), Q1, system_prompt="SYS")  # Q1 names evt_900001 (prefetched)
    assert out["valid"] and out["report_attempts"] == 2, out["problems"]
    v = _validate_records(out)
    assert v[0]["problems"][0].startswith("applicable_procedure[0] cites chunk_id 123456")
    searches = [t for t in out["trace"] if t["kind"] == "tool" and t["name"] == "search_procedures"]
    assert len(searches) == 1 and searches[0]["code_search"] is True
    assert searches[0]["code_search_reason"] == "invalid_chunk_without_search"
    assert searches[0]["args"] == {"query": Q1, "k": 3}
    retry = llm.seen[-1]
    assert isinstance(retry[-2], ToolMessage) and "DOC-A#p012#c03" in retry[-2].content
    assert G.F4_NOTE in retry[-1].content and "invalid" in G.F4_NOTE and v[0]["problems"][0] in retry[-1].content
    q = {"id": "a1", "kind": "incident_report", "expected_tools": ["get_event", "search_procedures"],
         "expected_args": {}, "checks": {}}
    sc = S.score(q, out, None)
    assert sc["tools"] is True and sc["model_parts"]["own_search_procedures"] is False  # not the model's search
    assert S.make_row(q, sc, out)["code_searches"] == ["invalid_chunk_without_search"]


def test_v18_f4_no_code_search_after_a_model_search_without_steps_or_with_the_flag_off():
    cases = [
        (G.build_graph(FakeLLM([call("search_procedures", {"query": "v"}), "done", json.dumps(INVENTED),
                                json.dumps(GOOD)]), FakeClient(), "B2"), "model searched"),
        (G.build_graph(FakeLLM(["done", json.dumps({**GOOD, "applicable_procedure": [], "interpretation": ""}),
                                json.dumps({**GOOD, "applicable_procedure": []})]), FakeClient(), "B2"), "no step"),
        (G.build_graph(FakeLLM(["done", json.dumps(INVENTED), json.dumps({**GOOD, "applicable_procedure": []})]),
                       FakeClient(), "B2", flags={F4: False}), "F4 off"),
    ]
    for graph, why in cases:
        out = G.run(graph, Q1, system_prompt="SYS")
        assert not any(t.get("code_search") for t in out["trace"]), why
        assert out["report_attempts"] == 2, why


def test_v18_f4_the_v15_code_search_takes_precedence_for_a_no_entity_question():
    llm = FakeLLM(["done", json.dumps({**NA_ONLY, "applicable_procedure": [BAD_STEP]}), json.dumps(PROC_ANSWER)])
    out = G.run(G.build_graph(llm, FakeClient(), "B2"), NO_ENTITY_Q, system_prompt="SYS")
    searches = [t for t in out["trace"] if t.get("code_search")]
    assert len(searches) == 1 and searches[0]["code_search_reason"] == "search_not_called"
    assert G.CODE_SEARCH_NOTE in llm.seen[-1][-1].content and G.F4_NOTE not in llm.seen[-1][-1].content


# F5: validator rule 9 (rollover)
ROLL_Q = "Did event evt_900001 involve a rollover, and what is its collision type?"
ROLL_EV = RunEvidence(trace_of(("get_event", {"event_id": "evt_900001"})))  # stored rollover None -> not_predicted
A5_TEXT = "Event evt_900001 did not involve a rollover because the system does not detect rollovers"


def _roll(fact, interpretation="Its collision type rear-end is not confirmed (too_few_tracks)."):
    return {"observed_facts": [{"text": fact, "event_ids": ["evt_900001"]}], "applicable_procedure": [],
            "interpretation": interpretation, "not_available": []}


@pytest.mark.parametrize("text", [
    A5_TEXT, "The event involved a rollover.", "The vehicle rolled over.", "No rollover occurred.",
    "There was a rollover.", "Rollover: no", "The car overturned after the impact.", "The vehicle did not roll over.",
    "A rollover was detected."])
def test_v18_rollover_claims(text):
    assert rollover_claim(text)


@pytest.mark.parametrize("text", [
    "The rollover is not_predicted (the system does not detect rollovers)",
    "The presence of a rollover is not available because the system does not detect rollovers",
    "The rollover for evt_000204 is not predicted (the system does not detect rollovers)",
    "Rollover status: unknown (the system does not detect rollovers)",
    "rollover: not_predicted (the system does not detect rollovers)", "It is not known whether a rollover occurred.",
    "Rollover is not predicted by the system.", "The system cannot detect rollovers.", "Rollover was not detected.",
    "The event has a rollover value of not_predicted.", "The collision type is rear-end (not confirmed: too few frames)."])
def test_v18_allowed_rollover_wording(text):
    assert rollover_claim(text) is None


def test_v18_rule9_rejects_the_a5_sentence_and_names_the_fix():
    probs = validate_report(_roll(A5_TEXT), ROLL_Q, ROLL_EV, ALL_ON)
    assert len(probs) == 1 and probs[0].startswith("observed_facts[0] states whether a rollover happened")
    assert "evt_900001 is not_predicted" in probs[0] and ROLLOVER_PROBLEM in probs[0]
    assert "rollover is not predicted by the system" in ROLLOVER_PROBLEM
    probs = validate_report(_roll("Status unverified.", "It did not involve a rollover."), ROLL_Q, ROLL_EV, ALL_ON)
    assert len(probs) == 1 and probs[0].startswith("interpretation states whether a rollover happened")


def test_v18_rule9_off_unnamed_event_stored_value_or_other_sections_are_not_checked():
    assert validate_report(_roll(A5_TEXT), ROLL_Q, ROLL_EV) == []                       # flag off (v1.7)
    assert validate_report(_roll(A5_TEXT), ROLL_Q, ROLL_EV, {**ALL_ON, F5: False}) == []
    ev_all = RunEvidence(trace_of(("get_events", {"zone": None})))
    assert not [p for p in validate_report({**_roll(A5_TEXT), "observed_facts": []} | {"interpretation": A5_TEXT},
                                           "Did any event involve a rollover?", ev_all, ALL_ON) if "rollover" in p]
    stored = RunEvidence([{"kind": "tool", "name": "get_event", "args": {"event_id": "evt_900003"},
                           "result": {"event_id": "evt_900003", "status": "confirmed", "collision_type": "single",
                                      "collision_type_status": "observed", "rollover": "yes"}}])
    raw3 = {**_roll("The event involved a rollover."), "interpretation": "Rollover stored as yes."}
    raw3["observed_facts"][0]["event_ids"] = ["evt_900003"]
    assert validate_report(raw3, "Did evt_900003 roll over?", stored, ALL_ON) == []
    na = {**_roll("Status unverified."), "not_available": [A5_TEXT]}  # not_available is not checked
    assert validate_report(na, ROLL_Q, ROLL_EV, ALL_ON) == []


def test_v18_rule9_through_the_graph_retry_fixes_the_wording():
    ok = _roll("Rollover is not predicted by the system.")
    llm = FakeLLM(["done", json.dumps(_roll(A5_TEXT)), json.dumps(ok)])
    out = G.run(G.build_graph(llm, FakeClient(), "B2"), ROLL_Q, system_prompt="SYS")
    v = _validate_records(out)
    assert out["valid"] and len(v) == 2 and ROLLOVER_PROBLEM in v[0]["problems"][0] and v[1]["problems"] == []
    assert ROLLOVER_PROBLEM in llm.seen[-1][-1].content
    q = {"id": "a5", "kind": "status_fact", "expected_tools": ["get_event"], "expected_args": {}, "checks": {}}
    assert S.make_row(q, S.score(q, out, None), out)["rule9_problems"] == [{"attempt": 1, "problem": v[0]["problems"][0]}]


# runner: models, options and per-call facts
def test_v18_runner_models_dict():
    # v1.9: each entry also has version, prompt and flags; "instruct" and "thinking" keep v1.8 (G off, v1_8 prompt)
    # v1.10: four more entries (instruct_v110_A1-A4, test_v110_runner_entries); these three are unchanged
    # v1.11: one more entry (thinking_v1_11_T1, test_v111_t1_entry_...)
    # arms v1: one more entry (thinking_arm1_noretrieval, test_arms_arm1_entry_...)
    # arms v1 Arm 3: one more entry (thinking_arm3_fts, test_arms_arm3_entry_...)
    # v1.12: one more entry (thinking_v1_12_T2, test_v112_t2_entry_...)
    assert set(S.MODELS) == ({"instruct", "thinking", "instruct_v19"} | {f"instruct_v110_A{i}" for i in range(1, 5)}
                             | {"thinking_v1_11_T1", "thinking_arm1_noretrieval", "thinking_arm3_fts",
                                "thinking_v1_12_T2"})
    assert {k: S.MODELS[k] for k in ("instruct", "thinking", "instruct_v19")} == {
        "instruct": {"tag": V17_MODEL, "digest": V17_DIGEST,
                     "options": {"num_ctx": 8192, "num_predict": 2048, "think": False},
                     "version": "v1.8", "prompt": "assistant_system_v1_8.txt", "flags": V19_G_OFF},
        "thinking": {"tag": "qwen3:4b", "digest": V16_DIGEST,
                     "options": {"num_ctx": 8192, "num_predict": 8192, "think": False},
                     "version": "v1.8", "prompt": "assistant_system_v1_8.txt", "flags": V19_G_OFF},
        "instruct_v19": {"tag": V17_MODEL, "digest": V17_DIGEST,
                         "options": {"num_ctx": 8192, "num_predict": 2048, "think": False},
                         "version": "v1.9", "prompt": "assistant_system_v1_9.txt",
                         "flags": {k: True for k in V19_G_OFF}}}


@pytest.mark.parametrize("think, sent", [(False, False), (None, None)])
def test_v18_make_llm_takes_num_predict_and_think_per_model(monkeypatch, think, sent):
    import httpx
    caps = {"capabilities": ["completion", "tools", "thinking"]}
    monkeypatch.setattr(httpx, "post", lambda *a, **k: type("R", (), {"json": lambda self: caps})())
    o = S.MODELS["thinking"]["options"]
    llm = G.make_llm("qwen3:4b", num_ctx=o["num_ctx"], num_predict=o["num_predict"], think=think)
    p = llm._chat_params([HumanMessage("x")])
    assert p["options"] == {"num_ctx": 8192, "num_predict": 8192, "temperature": 0, "seed": 0}
    assert p.get("think") is sent


def test_v18_build_graph_num_predict_sets_the_length_rule_and_context_check():
    llm = FakeLLM([call("search_procedures", {"query": "v"}), reply("long reasoning", 3000, 2048, "stop"),
                   reply(json.dumps(GOOD), 3100, 8192, "length"), reply(json.dumps(GOOD), 3200, 300)])
    out = G.run(G.build_graph(llm, FakeClient(), "B2", num_predict=8192), Q1, system_prompt="SYS")
    c = _calls(out)
    assert [x["cut_at_length"] for x in c] == [False, False, True, False]  # 2048 is not the limit any more
    assert c[1]["context_check"] == {"prompt_tokens": 3000, "num_predict": 8192, "num_ctx": 8192,
                                     "prompt_plus_num_predict": 11192, "within_num_ctx": False}
    assert out["valid"] and out["report_attempts"] == 2


@pytest.mark.parametrize("prompt, ev, total, over", [(7000, 1500, 8500, True), (7000, 1192, 8192, False),
                                                     (None, 10, None, None)])
def test_v18_prompt_plus_eval_over_num_ctx(prompt, ev, total, over):
    f = G.call_facts(reply("x", prompt, ev), lambda t: 0, num_ctx=8192, num_predict=8192)
    assert f["prompt_plus_eval"] == total and f["over_num_ctx"] is over


def test_v18_summary_row_lists_calls_overflows_and_length_stops():
    out, _ = run_graph([call("search_procedures", {"query": "v"}), reply("done", 7000, 1500, "length"),
                        reply(json.dumps(GOOD), 7100, 300)], Q1)
    q = {"id": "x1", "kind": "procedure", "expected_tools": ["get_event", "search_procedures"], "expected_args": {},
         "checks": {}}
    row = S.make_row(q, S.score(q, out, None), out)
    assert row["overflows"] == 1 and row["done_reason_length"] == 1 and row["code_searches"] == []
    assert [c["kind"] for c in row["calls"]] == ["model", "model", "report"]
    assert row["calls"][1] == {"kind": "model", "round": 2, "prompt_eval_count": 7000, "eval_count": 1500,
                               "done_reason": "length", "context_check": _calls(out)[1]["context_check"],
                               "prompt_plus_eval": 8500, "over_num_ctx": True, "cut_at_length": True}
    meta = {"questions_file": "q.json", "run_utc": "now", "inputs_sha256": {"q.json": "0" * 64}, "num_predict": 8192,
            "system_prompt_sha256": "1" * 64, "warmup_s": 1.0, "warmup_answer": "OK", "gpu_used_before": "1 MiB",
            "gpu_used_after": "2 MiB", "ollama_ps": [], "model_key": "thinking", "model": "qwen3:4b",
            "digest": V16_DIGEST, "num_ctx": 8192, "flags": ALL_ON}
    text = "\n".join(S.report_lines(meta, [row], S.A / "dev_runs_v1"))
    assert "model qwen3:4b digest 359d7dd4bcda (thinking, v1.8)" in text and "num_ctx 8192, num_predict 8192" in text
    assert "calls over num_ctx (prompt + eval): 1; done_reason length: 1" in text and "F5_rollover_rule" in text


# ---- v1.9 (results/assistant/dev_run_v1_9_report.md): G1-G5, each with a negative case; all G flags off = v1.8
from assistant.report import G1, G2, G3, G4, G5, select_quotes  # noqa: E402

G_ON = {G1: True, G2: True, G3: True, G4: True, G5: True}
DOC_A = "DOC-A#p012#c03"
DOC_A_TEXT = CHUNKS[DOC_A]["text"]


class FakeLLMKw(FakeLLM):
    """FakeLLM that also accepts invoke keyword arguments (format, options) and records them per call."""

    def __init__(self, replies):
        super().__init__(replies)
        self.kwargs = []

    def invoke(self, messages, **kw):
        self.kwargs.append(kw)
        return super().invoke(messages)


def _load_v18_graph():
    """The archived v1.8 graph module (results/assistant/archive_assistant_v1_8_code), imported as its own package."""
    import importlib
    d = REPO / "results" / "assistant" / "archive_assistant_v1_8_code"
    spec = importlib.util.spec_from_file_location("assistant_v18_archive", d / "__init__.py",
                                                  submodule_search_locations=[str(d)])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["assistant_v18_archive"] = pkg
    spec.loader.exec_module(pkg)
    return importlib.import_module("assistant_v18_archive.graph")


def _no_latency(x):
    if isinstance(x, dict):
        return {k: _no_latency(v) for k, v in x.items() if k != "latency_s"}
    if isinstance(x, list):
        return [_no_latency(v) for v in x]
    return x


@pytest.mark.parametrize("replies, question", [
    ([call("search_procedures", {"query": "v"}), "done", json.dumps(GOOD)], Q1),                    # valid at once
    (["done", json.dumps(INVENTED), json.dumps(GOOD)], Q1),                                         # F4 code search
    (["done", json.dumps(INVENTED), json.dumps(INVENTED)], Q1),                                     # invalid twice
    (["done", json.dumps({**NA_ONLY, "applicable_procedure": [BAD_STEP]}), json.dumps(PROC_ANSWER)], NO_ENTITY_Q),
    ([call("search_procedures", {"query": "v"}), "done",
      json.dumps({**GOOD, "applicable_procedure": [{**GOOD["applicable_procedure"][0], "quote": "Confirm it."}]}),
      json.dumps(GOOD)], Q1),                                                                      # short quote retry
])
def test_v19_all_g_flags_off_gives_the_v18_graph_output(replies, question):
    v18 = _load_v18_graph()
    words = lambda t: len(t.split())  # noqa: E731
    out18 = v18.run(v18.build_graph(FakeLLM(list(replies)), FakeClient(), "B2", count_tokens=words), question,
                    system_prompt="SYS")
    out19 = G.run(G.build_graph(FakeLLM(list(replies)), FakeClient(), "B2", count_tokens=words,
                                flags=dict(V19_G_OFF)), question, system_prompt="SYS")
    assert out19.pop("attempt_succeeded") == (out19["report_attempts"] if out19["valid"] else None)
    for t in out19["trace"]:
        if t["kind"] == "validate":
            assert t.pop("quote_selection") == []
            assert t["flags"] == {**ALL_ON, **V19_G_OFF, **V110_H_OFF}  # v1.10: H1-H3 off too
            t["flags"] = {k: v for k, v in t["flags"].items() if k in ALL_ON}
    assert _no_latency(out19) == _no_latency(out18)


def test_v19_g_flags_are_off_by_default_and_only_the_v19_runner_entry_turns_them_on():
    assert {k: G.FLAGS[k] for k in V19_G_OFF} == V19_G_OFF
    assert S.MODELS["instruct"]["flags"] == V19_G_OFF and S.MODELS["thinking"]["flags"] == V19_G_OFF
    assert S.MODELS["instruct_v19"]["flags"] == {k: True for k in V19_G_OFF}
    assert S.MODELS["thinking"]["options"] == {"num_ctx": 8192, "num_predict": 8192, "think": False}


# G1
def test_v19_g1_selects_the_best_whole_unit_of_the_cited_passage():
    ev = _ev((DOC_A, DOC_A_TEXT))
    raw = _proc((STEP_OK, [DOC_A], "Operators must check incidents on CCTV."))
    recs = select_quotes(raw, ev, {**ALL_ON, G1: True}, "q1")
    assert raw["applicable_procedure"][0]["quote"] == QUOTE_OK and QUOTE_OK in DOC_A_TEXT
    assert recs == [{"question_id": "q1", "step_index": 0, "kind": "unit_selected",
                     "old_quote": "Operators must check incidents on CCTV.", "new_quote": QUOTE_OK, "overlap": 1.0,
                     "chunk_id": DOC_A}]
    rep, probs, *_, changes = assemble(json.dumps(_proc((STEP_OK, [DOC_A], "Operators must check incidents on CCTV."))),
                                       PROC_Q, ev, flags={**ALL_ON, G1: True})
    assert probs == [] and changes["quote_selection"][0]["new_quote"] == QUOTE_OK


def test_v19_g1_negative_low_overlap_found_quote_unreturned_chunk_and_flag_off():
    ev = _ev((DOC_A, DOC_A_TEXT))
    on = {**ALL_ON, G1: True}
    low = _proc(("Close the road and call the fire brigade at once.", [DOC_A], "Close the road."))
    assert select_quotes(low, ev, on) == [] and low["applicable_procedure"][0]["quote"] == "Close the road."
    assert f"applicable_procedure[0]: {QUOTE_NOT_FOUND}" in validate_report(low, PROC_Q, ev, on)
    found = _proc((STEP_OK, [DOC_A], QUOTE_OK))
    assert select_quotes(found, ev, on) == []
    unret = _proc((STEP_OK, ["DOC-Z#p001#c00"], "Operators must check incidents on CCTV."))
    assert select_quotes(unret, ev, on) == []
    off = _proc((STEP_OK, [DOC_A], "Operators must check incidents on CCTV."))
    assert select_quotes(off, ev, ALL_ON) == [] and off["applicable_procedure"][0]["quote"] != QUOTE_OK
    # G1 off: no selection record; this quote is then fixed by the v1.4 repair (step overlap), as in v1.8
    _, probs, _, _, repairs, changes = assemble(json.dumps(off), PROC_Q, ev, flags=ALL_ON)
    assert changes["quote_selection"] == [] and len(repairs) == 1 and probs == []
    _, probs, _, _, repairs, changes = assemble(json.dumps(off), PROC_Q, ev, flags={**ALL_ON, G1: True})
    assert len(changes["quote_selection"]) == 1 and repairs == [] and probs == []  # G1 runs before the v1.4 repair


def test_v19_g1_short_unit_needs_f1():
    ev = _ev((LIST_ID, LIST_PASSAGE))
    step = ("Set up TTCs.", [LIST_ID], "Set up the traffic controls now.")
    no_f1 = _proc(step)
    assert select_quotes(no_f1, ev, {**ALL_ON, F1: False, G1: True}) == []  # 3 words, F1 off: no selection
    with_f1 = _proc(step)
    recs = select_quotes(with_f1, ev, {**ALL_ON, G1: True})
    assert [r["new_quote"] for r in recs] == ["Set up TTCs."] and "Set up TTCs." in LIST_PASSAGE
    assert validate_report(with_f1, PROC_Q, ev, {**ALL_ON, G1: True}) == []


def test_v19_g1_removes_a_backslash_before_a_quote_character():
    cid, text = "DOC-B#p001#c00", "Place additional 'keep left' signs along the taper to guide traffic."
    ev = _ev((cid, text))
    q = "Place additional \\'keep left\\' signs along the taper to guide traffic."
    raw = _proc(("Place additional keep left signs along the taper.", [cid], q))
    recs = select_quotes(raw, ev, {**ALL_ON, G1: True})
    assert [r["kind"] for r in recs] == ["backslash_removed"] and raw["applicable_procedure"][0]["quote"] == text
    off = _proc(("Place additional keep left signs along the taper.", [cid], q))
    assert f"applicable_procedure[0]: {QUOTE_NOT_FOUND}" in validate_report(off, PROC_Q, ev, ALL_ON)


# G2
PLAN_YES = json.dumps({"needs_procedure": True, "query": "verify evt_900001 incident on cctv before any response "
                                                        "and then dispatch the right responders to the scene"})


def test_v19_g2_plan_searches_with_the_cleaned_query_and_counts_in_one_model_score_only():
    llm = FakeLLMKw([PLAN_YES, "done", json.dumps(GOOD)])
    out = G.run(G.build_graph(llm, FakeClient(), "B2", flags={G2: True}), Q1, system_prompt="SYS")
    assert out["valid"], out["problems"]
    plan = [t for t in out["trace"] if t["kind"] == "plan"]
    assert len(plan) == 1 and plan[0]["plan"]["needs_procedure"] is True
    query = plan[0]["plan"]["query"]
    assert query == "verify incident on cctv before any response and then dispatch the right"  # 12 words, no id
    assert llm.kwargs[0] == {"format": G.PLAN_SCHEMA}  # the plan call: JSON schema format
    assert "evt_900001" in llm.seen[0][1].content and "Question: " + Q1 in llm.seen[0][1].content
    s = [t for t in out["trace"] if t["kind"] == "tool" and t["name"] == "search_procedures"]
    assert len(s) == 1 and s[0]["plan_search"] is True and s[0]["args"] == {"query": query, "k": 3}
    assert not s[0].get("code_search") and not s[0].get("prefetch")
    assert isinstance(llm.seen[1][-1], ToolMessage) and DOC_A in llm.seen[1][-1].content  # the model sees it
    q = {"id": "a1", "kind": "incident_report", "expected_tools": ["get_event", "search_procedures"],
         "expected_args": {}, "checks": {"accept_any": ["zone_A"]}}
    sc = S.score(q, out, None)
    assert sc["system_pass"] is True
    assert sc["model_parts"]["own_search_procedures"] is False and sc["model_pass"] is False  # (b) not counted
    assert sc["model_parts_plan_own"]["own_search_procedures"] is True and sc["model_pass_plan_own"] is True  # (a)
    row = S.make_row(q, sc, out)
    assert row["plan_searches"] == 1 and row["plan"]["query"] == query
    assert [c["kind"] for c in row["calls"]][0] == "plan"
    assert S.totals([{**row, "repeat": 1}])["model_passed_plan_own"] == 1


def test_v19_g2_no_search_when_not_needed_and_f4_uses_the_plan_query():
    plan_no = json.dumps({"needs_procedure": False, "query": "cctv verification of incidents"})
    llm = FakeLLMKw([plan_no, "done", json.dumps(INVENTED), json.dumps(GOOD)])
    out = G.run(G.build_graph(llm, FakeClient(), "B2", flags={G2: True}), Q1, system_prompt="SYS")
    s = [t for t in out["trace"] if t["kind"] == "tool" and t["name"] == "search_procedures"]
    assert len(s) == 1 and s[0]["code_search_reason"] == "invalid_chunk_without_search"
    assert s[0]["args"] == {"query": "cctv verification of incidents", "k": 3} and not s[0].get("plan_search")


def test_v19_g2_bad_plan_and_flag_off_make_no_plan_search():
    llm = FakeLLMKw(["not json at all", call("search_procedures", {"query": "v"}), "done", json.dumps(GOOD)])
    out = G.run(G.build_graph(llm, FakeClient(), "B2", flags={G2: True}), Q1, system_prompt="SYS")
    plan = [t for t in out["trace"] if t["kind"] == "plan"][0]["plan"]
    assert plan["error"] and plan["query"] is None and out["valid"]
    assert not any(t.get("plan_search") for t in out["trace"])
    llm_off = FakeLLM([call("search_procedures", {"query": "v"}), "done", json.dumps(GOOD)])
    out_off = G.run(G.build_graph(llm_off, FakeClient(), "B2"), Q1, system_prompt="SYS")
    assert not any(t["kind"] == "plan" for t in out_off["trace"]) and len(llm_off.seen) == 3


# G3
NO_INTERP = {**GOOD, "interpretation": ""}


def test_v19_g3_third_sampled_attempt_and_first_valid_report_returned():
    llm = FakeLLMKw([call("search_procedures", {"query": "v"}), "done", json.dumps(NO_INTERP), json.dumps(NO_INTERP),
                     json.dumps(GOOD)])
    out = G.run(G.build_graph(llm, FakeClient(), "B2", flags={G3: True}), Q1, system_prompt="SYS")
    assert out["valid"] and out["report_attempts"] == 3 and out["attempt_succeeded"] == 3
    report_kw = llm.kwargs[-3:]
    assert report_kw[0] == {}  # attempt 1: the v1.8 call (temperature 0, seed 0 from the model settings)
    for kw, seed in zip(report_kw[1:], (1, 2)):
        assert kw == {"options": {"num_ctx": 8192, "num_predict": 2048, "temperature": 0.7, "top_p": 0.8,
                                  "top_k": 20, "seed": seed}}
    reps = [t for t in out["trace"] if t["kind"] == "report"]
    assert [r.get("sampling", {}).get("seed") for r in reps] == [None, 1, 2]
    llm2 = FakeLLMKw([call("search_procedures", {"query": "v"}), "done", json.dumps(NO_INTERP), json.dumps(GOOD),
                      json.dumps(GOOD)])
    out2 = G.run(G.build_graph(llm2, FakeClient(), "B2", flags={G3: True}), Q1, system_prompt="SYS")
    assert out2["report_attempts"] == 2 and out2["attempt_succeeded"] == 2 and len(llm2.replies) == 1  # stops


def test_v19_g3_off_keeps_two_attempts_without_options():
    llm = FakeLLM([call("search_procedures", {"query": "v"}), "done", json.dumps(NO_INTERP), json.dumps(NO_INTERP),
                   json.dumps(GOOD)])  # plain FakeLLM: invoke(messages) only, as in v1.8
    out = G.run(G.build_graph(llm, FakeClient(), "B2"), Q1, system_prompt="SYS")
    assert not out["valid"] and out["report_attempts"] == 2 and out["attempt_succeeded"] is None
    assert len(llm.replies) == 1 and not any("sampling" in t for t in out["trace"])


# G5
def test_v19_g5_report_calls_send_the_report_schema_and_off_sends_nothing():
    plain = ModelReport.model_json_schema()
    assert "required" not in plain  # the plain pydantic schema requires no section (the smoke-test failure)
    assert G.REPORT_SCHEMA == {**plain, "required": ["observed_facts", "applicable_procedure", "interpretation",
                                                    "not_available"]}
    llm = FakeLLMKw([call("search_procedures", {"query": "v"}), "done", json.dumps(NO_INTERP), json.dumps(GOOD)])
    out = G.run(G.build_graph(llm, FakeClient(), "B2", flags={G5: True}), Q1, system_prompt="SYS")
    assert llm.kwargs[:2] == [{}, {}]  # model rounds: no format
    assert llm.kwargs[2:] == [{"format": G.REPORT_SCHEMA}, {"format": G.REPORT_SCHEMA}]
    assert [t["format_schema"] for t in out["trace"] if t["kind"] == "report"] == [True, True]
    llm_off = FakeLLMKw([call("search_procedures", {"query": "v"}), "done", json.dumps(GOOD)])
    G.run(G.build_graph(llm_off, FakeClient(), "B2"), Q1, system_prompt="SYS")
    assert llm_off.kwargs == [{}, {}, {}]


def test_v19_all_g_flags_on_together():
    llm = FakeLLMKw([PLAN_YES, "done", json.dumps(NO_INTERP), json.dumps(GOOD)])
    out = G.run(G.build_graph(llm, FakeClient(), "B2", flags=G_ON), Q1, system_prompt="SYS")
    assert out["valid"] and out["attempt_succeeded"] == 2
    assert llm.kwargs[2] == {"format": G.REPORT_SCHEMA}
    assert llm.kwargs[3]["format"] == G.REPORT_SCHEMA and llm.kwargs[3]["options"]["seed"] == 1


# G4
def test_v19_g4_prompt_is_v18_plus_one_example_with_placeholder_ids_only():
    v18 = (REPO / "prompts" / "assistant_system_v1_8.txt").read_bytes()
    v19 = (REPO / "prompts" / "assistant_system_v1_9.txt").read_bytes()
    assert hashlib.sha256(v18).hexdigest() == V18_PROMPT_SHA and v19.startswith(v18) and len(v19) > len(v18)
    extra = v19[len(v18):].decode("utf-8")
    assert set(re.findall(r"evt_\d{6}", extra)) == {"evt_000000"}
    assert set(re.findall(r"[A-Za-z0-9.-]+#p\d{3}#c\d{2}", extra)) == {"DOC-EXAMPLE#p000#c00"}
    assert S.MODELS["instruct_v19"]["prompt"] == "assistant_system_v1_9.txt" == G.PROMPT_FILE_V19.name
    assert S.MODELS["instruct"]["prompt"] == S.MODELS["thinking"]["prompt"] == "assistant_system_v1_8.txt"
    # the example itself passes rules 7, 8 and 9
    passage = re.search(r'DOC-EXAMPLE#p000#c00: "([^"]+)"', extra).group(1)
    step = json.loads(re.search(r"- procedure step: (\{.*\})", extra).group(1))
    fact = json.loads(re.search(r"- observed fact: (\{.*\})", extra).group(1))
    assert step["quote"] in passage
    ev = _ev(("DOC-EXAMPLE#p000#c00", passage))
    raw = {"observed_facts": [fact], "applicable_procedure": [step], "interpretation": "Example.", "not_available": []}
    assert [p for p in validate_report(raw, "Report on evt_000000.", ev, ALL_ON) if "evt_000000" not in p] == []
    assert rollover_claim(fact["text"]) is None


# ---- v1.10 (results/assistant/dev_run_v1_10_report.md): H1-H3, each with a negative case; all H flags off = v1.9
from assistant.report import H1, H2, H3, loop_diagnosis  # noqa: E402

V19_PROMPT_SHA = "e84ebeb51ae6d6db67498f70b7f92115bb62ccd2eb79174d38755448845f24fd"
BASE_OPTS = {"num_ctx": 8192, "num_predict": 2048, "temperature": 0, "seed": 0}  # make_llm's options (attempt 1)
LOOP_SENT = "Operators should verify the event on the CCTV feed before confirming it."
CUT_LOOP = ('{"observed_facts": [], "applicable_procedure": [{"text": "Verify the event.", "chunk_ids": '
            '["DOC-A#p012#c03"], "quote": "' + " ".join([LOOP_SENT] * 5))  # a reply cut inside a looping quote
X1 = {"id": "x1", "kind": "incident_report", "expected_tools": ["get_event", "search_procedures"], "expected_args": {},
      "checks": {}}


def _load_v19_graph():
    """The archived v1.9 graph module (results/assistant/archive_assistant_v1_9_code), imported as its own package."""
    import importlib
    d = REPO / "results" / "assistant" / "archive_assistant_v1_9_code"
    spec = importlib.util.spec_from_file_location("assistant_v19_archive", d / "__init__.py",
                                                  submodule_search_locations=[str(d)])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["assistant_v19_archive"] = pkg
    spec.loader.exec_module(pkg)
    return importlib.import_module("assistant_v19_archive.graph")


@pytest.mark.parametrize("flags, replies, question", [
    (G_ON, [PLAN_YES, "done", json.dumps(GOOD)], Q1),                                               # v1.9 entry
    (G_ON, [PLAN_YES, "done", json.dumps(NO_INTERP), json.dumps(NO_INTERP), json.dumps(GOOD)], Q1),  # 3 attempts
    (G_ON, [PLAN_YES, "done", reply(CUT_LOOP, 3000, 2048, "length"), json.dumps(GOOD)], Q1),        # length cut
    ({**G_ON, G5: False}, [PLAN_YES, "done", json.dumps(INVENTED), json.dumps(GOOD)], Q1),           # A1 flags
    ({**G_ON, G5: False, G2: False},                                                                 # A2 flags
     ["done", json.dumps({**NA_ONLY, "applicable_procedure": [BAD_STEP]}), json.dumps(PROC_ANSWER)], NO_ENTITY_Q),
    (V19_G_OFF, ["done", json.dumps(INVENTED), json.dumps(GOOD)], Q1),                               # v1.8 entries
])
def test_v110_all_h_flags_off_gives_the_v19_graph_output(flags, replies, question):
    v19 = _load_v19_graph()
    words = lambda t: len(t.split())  # noqa: E731
    llm19, llm110 = FakeLLMKw(list(replies)), FakeLLMKw(list(replies))
    out19 = v19.run(v19.build_graph(llm19, FakeClient(), "B2", count_tokens=words, flags=dict(flags)), question,
                    system_prompt="SYS")
    out110 = G.run(G.build_graph(llm110, FakeClient(), "B2", count_tokens=words, flags={**flags, **V110_H_OFF}),
                   question, system_prompt="SYS")
    for t in out110["trace"]:
        assert "loop" not in t
        if t["kind"] == "validate":
            assert {k: t["flags"][k] for k in V110_H_OFF} == V110_H_OFF
            t["flags"] = {k: v for k, v in t["flags"].items() if k not in V110_H_OFF}
    assert _no_latency(out110) == _no_latency(out19)
    assert llm110.kwargs == llm19.kwargs and llm110.seen == llm19.seen  # the same calls with the same options


def test_v110_runner_entries():
    base = {"tag": V17_MODEL, "digest": V17_DIGEST, "options": {"num_ctx": 8192, "num_predict": 2048, "think": False}}
    v19 = {G1: True, G2: True, G3: True, G4: True, G5: True}
    want = {"A1": ("assistant_system_v1_9.txt", {**v19, G5: False, H1: False, H2: False, H3: True}),
            "A2": ("assistant_system_v1_9.txt", {**v19, G5: False, G2: False, H1: False, H2: False, H3: True}),
            "A3": ("assistant_system_v1_10.txt", {**v19, G5: False, H1: True, H2: True, H3: True}),
            "A4": ("assistant_system_v1_10.txt", {**v19, G5: False, G2: False, H1: True, H2: True, H3: True})}
    for a, (prompt, flags) in want.items():
        assert S.MODELS[f"instruct_v110_{a}"] == {**base, "version": f"v1.10-{a}", "prompt": prompt, "flags": flags}
    assert all(H1 not in S.MODELS[k]["flags"] for k in ("instruct", "thinking", "instruct_v19"))  # unchanged: H off


# H1
def test_v110_h1_presence_penalty_on_every_report_call_and_nowhere_else():
    replies = [PLAN_YES, "done", json.dumps(NO_INTERP), json.dumps(NO_INTERP), json.dumps(GOOD)]
    llm = FakeLLMKw(list(replies))
    out = G.run(G.build_graph(llm, FakeClient(), "B2", flags={**G_ON, G5: False, H1: True}), Q1, system_prompt="SYS")
    assert out["valid"] and out["report_attempts"] == 3
    assert llm.kwargs[0] == {"format": G.PLAN_SCHEMA} and llm.kwargs[1] == {}  # plan call and model round: unchanged
    assert llm.kwargs[2] == {"options": {**BASE_OPTS, "presence_penalty": 1.5}}  # attempt 1
    for kw, seed in zip(llm.kwargs[3:], (1, 2)):  # attempts 2 and 3: the G3 options plus the penalty
        assert kw == {"options": {"num_ctx": 8192, "num_predict": 2048, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
                                  "seed": seed, "presence_penalty": 1.5}}
    reps = [t for t in out["trace"] if t["kind"] == "report"]
    assert [r["sampling"]["presence_penalty"] for r in reps] == [1.5, 1.5, 1.5]
    assert "repeat_penalty" not in json.dumps(llm.kwargs)
    # negative: H1 off sends no penalty (attempt 1 without options, as in v1.9)
    llm_off = FakeLLMKw(list(replies))
    G.run(G.build_graph(llm_off, FakeClient(), "B2", flags={**G_ON, G5: False}), Q1, system_prompt="SYS")
    assert llm_off.kwargs[2] == {} and "presence_penalty" not in json.dumps(llm_off.kwargs)


def test_v110_h1_options_reach_the_ollama_request_and_keep_the_model_settings(monkeypatch):
    import httpx
    monkeypatch.setattr(httpx, "post", lambda *a, **k: type("R", (), {"json": lambda self: {"capabilities": []}})())
    llm = G.make_llm(V17_MODEL, num_ctx=8192, num_predict=2048, think=False)
    base = llm._chat_params([HumanMessage("x")])["options"]
    assert base == BASE_OPTS  # what attempt 1 sends without H1
    sent = llm._chat_params([HumanMessage("x")], options={**BASE_OPTS, "presence_penalty": 1.5})["options"]
    assert sent == {**base, "presence_penalty": 1.5}


# H2
def test_v110_h2_prompt_is_v19_plus_exactly_two_lines_and_entries_match_their_flags():
    v19 = (REPO / "prompts" / "assistant_system_v1_9.txt").read_bytes()
    v110 = G.PROMPT_FILE_V110.read_bytes()
    assert hashlib.sha256(v19).hexdigest() == V19_PROMPT_SHA
    assert v110 == v19 + (b"Write at most 6 procedure steps.\n"
                          b"Each quote is one or two complete sentences copied from the passage, never a whole paragraph.\n")
    assert all(S.entry_prompt_problem(m) is None for m in S.MODELS.values())
    # negative: an H2 entry with the v1_9 prompt, or an entry without H2 with the v1_10 prompt, is refused
    assert S.entry_prompt_problem({**S.MODELS["instruct_v110_A3"], "prompt": "assistant_system_v1_9.txt"})
    assert S.entry_prompt_problem({**S.MODELS["instruct_v110_A1"], "prompt": "assistant_system_v1_10.txt"})
    assert S.entry_prompt_problem({**S.MODELS["thinking"], "prompt": "assistant_system_v1_10.txt"})


# H3
def test_v110_h3_loop_diagnosis_finds_the_repeated_sentence_and_its_field():
    d = loop_diagnosis(CUT_LOOP)
    assert d["loop_detected"] and d["sentence"] == LOOP_SENT and d["count"] == 5
    assert d["field"] == d["end_field"] == "applicable_procedure[].quote"
    assert d["fields"] == {"applicable_procedure[].quote": 5}
    d2 = loop_diagnosis('{"observed_facts": [], "interpretation": "' + "The collision type is not confirmed. " * 3)
    assert d2["loop_detected"] and d2["field"] == "interpretation" and d2["count"] == 3


def test_v110_h3_negative_two_repeats_number_patterns_and_empty_replies():
    assert not loop_diagnosis('{"interpretation": "' + LOOP_SENT + " " + LOOP_SENT + '"}')["loop_detected"]
    d = loop_diagnosis('{"applicable_procedure": [{"quote": "1.1.1.1.1.1.1.1.1.1.1.1.1.1.1')
    assert not d["loop_detected"] and d["sentence"] is None and d["end_field"] == "applicable_procedure[].quote"
    assert loop_diagnosis("") == {"loop_detected": False, "sentence": None, "count": None, "field": None,
                                  "fields": {}, "end_field": None, "n_sentences": 0}


def test_v110_h3_records_loops_only_for_length_replies_and_only_with_the_flag():
    replies = [call("search_procedures", {"query": "v"}), "done", reply(CUT_LOOP, 3000, 2048, "length"),
               json.dumps(GOOD)]
    out = G.run(G.build_graph(FakeLLM(list(replies)), FakeClient(), "B2", flags={H3: True}), Q1, system_prompt="SYS")
    reps = [t for t in out["trace"] if t["kind"] == "report"]
    assert out["valid"] and reps[0]["loop"]["loop_detected"] and "loop" not in reps[1]
    assert not any("loop" in t for t in out["trace"] if t["kind"] == "model")  # done_reason "stop": no record
    row = S.make_row(X1, S.score(X1, out, None), out)
    assert row["loop_detected"] == 1 and row["loops"][0]["attempt"] == 1 and row["loops"][0]["count"] == 5
    meta = {"questions_file": "q.json", "run_utc": "now", "inputs_sha256": {"q.json": "0" * 64}, "num_predict": 2048,
            "system_prompt_sha256": "1" * 64, "warmup_s": 1.0, "warmup_answer": "OK", "gpu_used_before": "1 MiB",
            "gpu_used_after": "2 MiB", "ollama_ps": [], "model_key": "instruct_v110_A1", "model": V17_MODEL,
            "digest": V17_DIGEST, "num_ctx": 8192, "flags": ALL_ON}
    text = "\n".join(S.report_lines(meta, [row], S.A / "dev_runs_v1"))
    assert "loop check (H3, report attempt 1): loop_detected True, 5x in applicable_procedure[].quote" in text
    # negative: H3 off records nothing, and the run is otherwise the same
    out_off = G.run(G.build_graph(FakeLLM(list(replies)), FakeClient(), "B2"), Q1, system_prompt="SYS")
    assert not any("loop" in t for t in out_off["trace"])
    assert S.make_row(X1, S.score(X1, out_off, None), out_off)["loops"] == []
    strip = lambda o: [{k: v for k, v in t.items() if k not in ("loop", "flags", "latency_s")}  # noqa: E731
                       for t in o["trace"]]
    assert strip(out) == strip(out_off)


# ---- v1.11: thinking_v1_11_T1 = THINKING v1.8 + the Qwen3-4B-Thinking-2507 model-card sampling (seed = run number)
T1_SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0, "presence_penalty": 0, "repeat_penalty": 1}
THINK_OPTS = {"num_ctx": 8192, "num_predict": 8192}
V111_SCRIPTS = [
    [call("search_procedures", {"query": "v"}), "done", json.dumps(GOOD)],                 # valid at once, 2 rounds
    ["done", json.dumps(INVENTED), json.dumps(GOOD)],                                      # F4 code search, attempt 2
    [call("search_procedures", {"query": "v"}), "done", json.dumps(NO_INTERP), json.dumps(GOOD)],  # plain retry
    ["done", reply(CUT_LOOP, 3000, 8192, "length"), json.dumps(GOOD)],                     # length cut, attempt 2
    ["done", json.dumps(INVENTED), json.dumps(INVENTED)],                                  # invalid after 2 attempts
]
_words = lambda t: len(t.split())  # noqa: E731


def _load_v110_graph():
    """The archived v1.10 graph module (results/assistant/archive_assistant_v1_10_code), imported as its own package."""
    import importlib
    d = REPO / "results" / "assistant" / "archive_assistant_v1_10_code"
    spec = importlib.util.spec_from_file_location("assistant_v110_archive", d / "__init__.py",
                                                  submodule_search_locations=[str(d)])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["assistant_v110_archive"] = pkg
    spec.loader.exec_module(pkg)
    return importlib.import_module("assistant_v110_archive.graph")


def test_v111_t1_entry_is_the_thinking_entry_plus_the_model_card_sampling():
    t1, th = S.MODELS["thinking_v1_11_T1"], S.MODELS["thinking"]
    assert t1 == {**th, "version": "v1.11-T1", "flags": {**V19_G_OFF, **V110_H_OFF}, "sampling": T1_SAMPLING}
    assert t1["tag"] == "qwen3:4b" and t1["digest"] == V16_DIGEST and t1["prompt"] == "assistant_system_v1_8.txt"
    assert t1["options"] == {**THINK_OPTS, "think": False} and S.entry_prompt_problem(t1) is None
    assert "sampling" not in th and all("sampling" not in m for k, m in S.MODELS.items() if k != "thinking_v1_11_T1")


@pytest.mark.parametrize("replies", V111_SCRIPTS)
def test_v111_t1_sends_the_model_card_options_on_every_model_and_report_call(replies):
    t1 = S.MODELS["thinking_v1_11_T1"]
    want = {**THINK_OPTS, **T1_SAMPLING, "seed": 1}
    assert S.entry_call_options(t1, 1) == want
    llm = FakeLLMKw(list(replies))
    out = G.run(G.build_graph(llm, FakeClient(), "B2", count_tokens=_words, num_ctx=8192, num_predict=8192,
                              flags={**G.FLAGS, **t1["flags"]}, call_options=S.entry_call_options(t1, 1)),
                Q1, system_prompt="SYS")
    calls = [t for t in out["trace"] if t["kind"] in ("model", "report", "plan")]
    assert len(llm.kwargs) == len(calls) == len(replies)  # every call, report attempt 2 included
    assert llm.kwargs == [{"options": want}] * len(replies)
    assert [t["options_sent"] for t in calls] == [want] * len(calls)
    assert not any("options_sent" in t for t in out["trace"] if t["kind"] in ("tool", "validate"))


def test_v111_t1_options_reach_the_ollama_request_also_through_bind_tools(monkeypatch):
    import httpx
    from langchain_ollama import ChatOllama
    caps = {"capabilities": ["completion", "tools", "thinking"]}
    monkeypatch.setattr(httpx, "post", lambda *a, **k: type("R", (), {"json": lambda self: caps})())
    llm = G.make_llm("qwen3:4b", num_ctx=8192, num_predict=8192, think=False)
    want = S.entry_call_options(S.MODELS["thinking_v1_11_T1"], 2)
    p = llm._chat_params([HumanMessage("x")], options=want)
    assert p["options"] == want and p["think"] is False  # the options replace the whole dict; think is separate
    assert llm._chat_params([HumanMessage("x")])["options"] == {**THINK_OPTS, "temperature": 0, "seed": 0}  # T0

    class Stop(Exception):
        pass
    seen, orig = {}, ChatOllama._chat_params

    def spy(self, messages, stop=None, **kw):
        seen.update(orig(self, messages, stop, **kw))
        raise Stop
    monkeypatch.setattr(ChatOllama, "_chat_params", spy)
    with pytest.raises(Stop):
        llm.bind_tools(make_tools(FakeClient(), "B2")).invoke([HumanMessage("x")], options=want)
    assert seen["options"] == want and seen["think"] is False and seen["tools"]


@pytest.mark.parametrize("replies", V111_SCRIPTS)
def test_v111_old_thinking_entry_makes_the_same_calls_as_the_v110_archive(replies):
    v110 = _load_v110_graph()
    th = S.MODELS["thinking"]
    assert [S.entry_call_options(th, k) for k in (1, 2, 3)] == [None, None, None]
    flags = {**G.FLAGS, **th["flags"]}
    llm_old, llm_new = FakeLLMKw(list(replies)), FakeLLMKw(list(replies))
    out_old = v110.run(v110.build_graph(llm_old, FakeClient(), "B2", count_tokens=_words, num_ctx=8192,
                                        num_predict=8192, flags=dict(flags)), Q1, system_prompt="SYS")
    out_new = G.run(G.build_graph(llm_new, FakeClient(), "B2", count_tokens=_words, num_ctx=8192, num_predict=8192,
                                  flags=dict(flags), call_options=S.entry_call_options(th, 1)), Q1, system_prompt="SYS")
    assert _no_latency(out_new) == _no_latency(out_old)
    assert llm_new.kwargs == llm_old.kwargs and llm_new.seen == llm_old.seen
    assert llm_new.kwargs == [{}] * len(replies)  # no options argument: the ChatOllama defaults (temperature 0, seed 0)
    assert not any("options_sent" in t for t in out_new["trace"])


def test_v111_t1_seed_is_the_run_number_and_the_report_shows_the_options(tmp_path):
    t1 = S.MODELS["thinking_v1_11_T1"]
    assert [S.entry_call_options(t1, k)["seed"] for k in (1, 2, 3)] == [1, 2, 3]
    q = {"id": "q2", "kind": "status_fact", "expected_tools": ["get_event"], "expected_args": {},
         "checks": {"status_entry": "evt_900002"}, "question": "Status of evt_900002?"}
    llm = FakeLLMKw(["done", json.dumps(BASE)] * 3)
    graphs = {k: G.build_graph(llm, FakeClient(), "B2", count_tokens=_words, num_ctx=8192, num_predict=8192,
                               flags={**G.FLAGS, **t1["flags"]}, call_options=S.entry_call_options(t1, k))
              for k in (1, 2, 3)}
    out_dir = tmp_path / "runs"
    out_dir.mkdir()
    rows = S.run_all([q], lambda question, qid, k: G.run(graphs[k], question, "SYS", question_id=qid), None, out_dir,
                     repeats=3, pass_repeat=True)
    assert [r["repeat"] for r in rows] == [1, 2, 3]
    assert [kw["options"]["seed"] for kw in llm.kwargs] == [1, 1, 2, 2, 3, 3]
    for k in (1, 2, 3):
        tr = json.loads((out_dir / f"run{k}" / "q2.json").read_text(encoding="utf-8"))["trace"]
        sent = [t["options_sent"] for t in tr if t["kind"] in ("model", "report")]
        assert sent == [{**THINK_OPTS, **T1_SAMPLING, "seed": k}] * 2
    meta = {"questions_file": "q.json", "run_utc": "now", "inputs_sha256": {"q.json": "0" * 64}, "repeats": 3,
            "system_prompt_sha256": "1" * 64, "warmup_s": 1.0, "warmup_answer": "OK", "gpu_used_before": "1 MiB",
            "gpu_used_after": "2 MiB", "ollama_ps": [], "num_ctx": 8192, "num_predict": 8192,
            "call_options": {str(k): S.entry_call_options(t1, k) for k in (1, 2, 3)}}
    text = "\n".join(S.report_lines(meta, rows, out_dir))
    assert "options of every model and report call {'num_ctx': 8192, 'num_predict': 8192, 'temperature': 0.6" in text
    assert "with seed = run number" in text and "temperature 0, seed 0" not in text


def test_v111_call_options_are_refused_with_g3_or_h1():
    for f in ({G3: True}, {H1: True}):
        with pytest.raises(ValueError):
            G.build_graph(FakeLLMKw([]), FakeClient(), "B2", flags=f, call_options={"temperature": 0.6})


# ---- arms v1 (results/assistant/arms_rule_v1.txt): Arm 1 = THINKING T0 without retrieval (thinking_arm1_noretrieval)
from assistant.report import F4, SCHEMA_HINT_NO_RETRIEVAL  # noqa: E402

ARM1_SENT = ("No procedure library is available. You may write procedure steps from general knowledge; leave "
             "chunk_ids and quote empty.")
NR_STEP = {"text": "Confirm the incident on the CCTV feed before dispatching responders.", "chunk_ids": [], "quote": ""}
NR_GOOD = {**GOOD, "applicable_procedure": [NR_STEP]}
NR_NO_ENTITY = {"observed_facts": [], "applicable_procedure": [NR_STEP], "interpretation": "Verify first.",
                "not_available": []}
EV_NO_SEARCH = RunEvidence(trace_of(("get_event", {"event_id": "evt_900001"})))
ARMS_ARCHIVE_SHA = {"__init__.py": "a7552adae7bbac6b20dfe71a8a0704cd4e12c28dd418ae1020aad6dd850e3557",
                    "graph.py": "72081c87f6ea689fa913a259f533e10d86bb404d6730a2dde7f342f0f67e1ad4",
                    "report.py": "013eac7895fc221d68ab1a2125b59bda59939723969b7985653f46d0dc6c8643",
                    "tools.py": "4e6a60218071f6d9b1c836d0b5858d920fb9e937eb2a1ac33fa25e6c57c44ff9"}


def _arm1_graph(llm, client=None):
    a1 = S.MODELS["thinking_arm1_noretrieval"]
    return G.build_graph(llm, client or FakeClient(), "B2", count_tokens=_words, num_ctx=8192, num_predict=8192,
                         flags={**G.FLAGS, **a1["flags"]}, retrieval=a1["retrieval"])


def _load_arms_archive_graph():
    """The archived pre-arms graph module (results/assistant/archive_arms_v1_code), imported as its own package
    without writing bytecode into the archive."""
    import importlib
    d = REPO / "results" / "assistant" / "archive_arms_v1_code"
    for f, h in ARMS_ARCHIVE_SHA.items():
        assert hashlib.sha256((d / f).read_bytes()).hexdigest() == h
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("assistant_arms_archive", d / "__init__.py",
                                                      submodule_search_locations=[str(d)])
        pkg = importlib.util.module_from_spec(spec)
        sys.modules["assistant_arms_archive"] = pkg
        spec.loader.exec_module(pkg)
        return importlib.import_module("assistant_arms_archive.graph")
    finally:
        sys.dont_write_bytecode = old


def test_arms_arm1_entry_is_the_thinking_entry_without_retrieval():
    a1, th = S.MODELS["thinking_arm1_noretrieval"], S.MODELS["thinking"]
    assert a1 == {**th, "version": "arms-v1-arm1", "prompt": "assistant_system_v1_8_arm1.txt",
                  "flags": {**V19_G_OFF, **V110_H_OFF, F4: False}, "retrieval": False}
    assert a1["tag"] == "qwen3:4b" and a1["digest"] == V16_DIGEST and a1["options"] == {**THINK_OPTS, "think": False}
    assert S.entry_call_options(a1, 1) is None  # temperature 0, seed 0 as THINKING (no options argument)
    assert S.entry_prompt_problem(a1) is None
    assert S.entry_prompt_problem({**a1, "prompt": "assistant_system_v1_8.txt"})  # negative: the T0 prompt is refused
    assert all("retrieval" not in m for k, m in S.MODELS.items() if k != "thinking_arm1_noretrieval")


def test_arms_arm1_prompt_is_v18_with_only_the_retrieval_instructions_replaced():
    v18 = (REPO / "prompts" / "assistant_system_v1_8.txt").read_text(encoding="utf-8")
    arm1 = (REPO / "prompts" / "assistant_system_v1_8_arm1.txt").read_text(encoding="utf-8")
    want = (v18.replace("- search_procedures(query, k): passages from the traffic incident management procedure "
                        "library, each with a chunk_id.\n", "")
               .replace("depends on stored data or on a procedure.", "depends on stored data.")
               .replace("cites its event_id; every sentence about a procedure cites the chunk_id of the passage it "
                        "comes from, and says only what that passage says. Do not cite a chunk_id that you did not "
                        "receive from search_procedures.\n", f"cites its event_id.\n- {ARM1_SENT}\n")
               .replace("if the tools and the passages do not contain", "if the tools do not contain"))
    assert arm1 == want and arm1 != v18
    assert arm1.count(ARM1_SENT) == 1 and "search_procedures" not in arm1 and "passage" not in arm1
    assert G.NO_RETRIEVAL_SENTENCE == ARM1_SENT


def test_arms_arm1_report_instruction_replaces_only_the_retrieval_sentences():
    ri, nr = G.REPORT_INSTRUCTION, G.REPORT_INSTRUCTION_NO_RETRIEVAL
    v110 = _load_v110_graph()
    assert ri == v110.REPORT_INSTRUCTION  # the default report instruction is unchanged
    assert nr.count(ARM1_SENT) == 1 and SCHEMA_HINT_NO_RETRIEVAL in nr
    assert "search_procedures" not in nr and "chunk_ids that the tools" not in nr and "word for word" not in nr
    assert json.loads(SCHEMA_HINT_NO_RETRIEVAL)["applicable_procedure"] == [
        {"text": "one procedure step", "chunk_ids": [], "quote": ""}]
    # everything after the replaced sentences is the same text
    assert nr.split(ARM1_SENT)[1] == ri.split("leave the step out.")[1]


@pytest.mark.parametrize("replies, question", [
    (["done", json.dumps(NR_GOOD)], Q1),                                                   # event question, valid
    (["done", json.dumps(NR_NO_ENTITY)], NO_ENTITY_Q),                                     # no-entity, rule 5 off
    (["done", json.dumps({**NR_NO_ENTITY, "interpretation": ""}), json.dumps(NR_NO_ENTITY)], NO_ENTITY_Q),  # retry
    ([call("search_procedures", {"query": "v"}), "done", json.dumps(NR_GOOD)], Q1),         # unbound search attempt
    (["done", json.dumps(INVENTED), json.dumps(INVENTED)], Q1),                           # invented chunk: no F4 search
])
def test_arms_arm1_has_no_search_tool_and_never_calls_search(replies, question):
    client, llm = FakeClient(), FakeLLMKw(list(replies))
    out = G.run(_arm1_graph(llm, client), question, system_prompt="SYS")
    assert "search_procedures" not in llm.tool_names and len(llm.tool_names) == 3
    assert not any(p.startswith("/procedures") for p, _ in client.calls)  # no search request ever reaches the API
    assert not any(t.get("code_search") or t.get("plan_search") for t in out["trace"])
    assert all(t["result"] == {"error": "unknown tool search_procedures"} for t in out["trace"]
               if t["kind"] == "tool" and t["name"] == "search_procedures")
    first_report = [m for m in llm.seen[len(replies) - out["report_attempts"]] if isinstance(m, HumanMessage)][-1]
    assert first_report.content == G.REPORT_INSTRUCTION_NO_RETRIEVAL
    assert all(t["retrieval"] is False for t in out["trace"] if t["kind"] == "validate")
    assert llm.kwargs == [{}] * len(replies)
    if replies[-1] != json.dumps(INVENTED):
        assert out["valid"] and out["report"]["applicable_procedure"] == [NR_STEP]
    else:  # rule 1 still rejects a chunk_id that no search returned
        assert not out["valid"] and any("cites chunk_id 123456" in p for p in out["problems"])


def test_arms_arm1_validator_accepts_empty_chunk_ids_and_quote_and_enforces_every_other_rule():
    assert assemble(json.dumps(NR_GOOD), Q1, EV_NO_SEARCH, flags=G.FLAGS, retrieval=False)[1] == []
    bare = {**NR_GOOD, "applicable_procedure": [{"text": NR_STEP["text"]}]}  # keys left out: also accepted
    rep, probs = assemble(json.dumps(bare), Q1, EV_NO_SEARCH, flags=G.FLAGS, retrieval=False)[:2]
    assert probs == [] and rep["applicable_procedure"] == [NR_STEP]
    ev0 = RunEvidence([])
    assert assemble(json.dumps(NR_NO_ENTITY), NO_ENTITY_Q, ev0, flags=G.FLAGS, retrieval=False)[1] == []
    # negative: the default validator rejects the same reports (schema, rule 5)
    assert any("does not match the report schema" in p
               for p in assemble(json.dumps(NR_GOOD), Q1, EV_NO_SEARCH, flags=G.FLAGS)[1])
    assert SEARCH_NOT_CALLED_TXT in assemble(json.dumps(NR_NO_ENTITY), NO_ENTITY_Q, ev0, flags=G.FLAGS)[1]
    # every other rule is still enforced without retrieval
    bad = {
        "rule 1 chunk": ({**NR_GOOD, "applicable_procedure": [{**NR_STEP, "chunk_ids": ["DOC-Z#p001#c01"]}]}, Q1,
                         "cites chunk_id DOC-Z#p001#c01"),
        "rule 1 event": ({**NR_GOOD, "observed_facts": [{"text": "x", "event_ids": ["evt_900002"]}]}, Q1,
                         "cites event_id evt_900002"),
        "rule 2": (NR_GOOD, "Report on evt_900001 and evt_900002.", "evt_900002 is named in the question"),
        "rule 3": ({**NR_GOOD, "observed_facts": [{"text": "evt_900001 was a rear-end crash.",
                                                   "event_ids": ["evt_900001"]}]}, Q1, "states collision type"),
        "rule 4": ({**NR_GOOD, "interpretation": ""}, Q1, "interpretation is empty"),
        "rule 4 empty": ({"observed_facts": [], "applicable_procedure": [], "interpretation": "x",
                          "not_available": []}, Q1, "the report is empty"),
        "rule 6": ({**NR_GOOD, "interpretation": "It happened at 14:05."}, Q1, "clock time or date"),
        "rule 9": ({**NR_GOOD, "interpretation": "There was no rollover."}, "Did evt_900001 roll over?",
                   "states whether a rollover happened"),
        "schema": ({**NR_GOOD, "applicable_procedure": [{"text": "", "chunk_ids": [], "quote": ""}]}, Q1,
                   "does not match the report schema"),
    }
    for name, (r, q, want) in bad.items():
        probs = assemble(json.dumps(r), q, EV_NO_SEARCH, flags=G.FLAGS, retrieval=False)[1]
        assert any(want in p for p in probs), (name, probs)
        assert probs == [p for p in assemble(json.dumps(r), q, EV_NO_SEARCH, flags=G.FLAGS)[1]
                         if p != SEARCH_NOT_CALLED_TXT and "report schema" not in p] or name == "schema", name


SEARCH_NOT_CALLED_TXT = "the question names no event or zone, but search_procedures was not called in this run"


def test_arms_arm1_is_refused_with_f4_or_g2():
    for f in ({F4: True}, {G2: True}):
        with pytest.raises(ValueError):
            G.build_graph(FakeLLMKw([]), FakeClient(), "B2", flags=f, retrieval=False)


@pytest.mark.parametrize("replies", V111_SCRIPTS)
@pytest.mark.parametrize("entry", ["thinking", "thinking_v1_11_T1"])
def test_arms_thinking_and_t1_entries_make_the_same_calls_as_the_arms_archive(entry, replies):
    old_g = _load_arms_archive_graph()
    m = S.MODELS[entry]
    flags = {**G.FLAGS, **m["flags"]}
    co = S.entry_call_options(m, 1)
    cl_old, cl_new = FakeClient(), FakeClient()
    llm_old, llm_new = FakeLLMKw(list(replies)), FakeLLMKw(list(replies))
    out_old = old_g.run(old_g.build_graph(llm_old, cl_old, "B2", count_tokens=_words, num_ctx=8192, num_predict=8192,
                                          flags=dict(flags), call_options=co), Q1, system_prompt="SYS")
    out_new = G.run(G.build_graph(llm_new, cl_new, "B2", count_tokens=_words, num_ctx=8192, num_predict=8192,
                                  flags=dict(flags), call_options=co), Q1, system_prompt="SYS")
    assert _no_latency(out_new) == _no_latency(out_old)
    assert llm_new.kwargs == llm_old.kwargs and llm_new.seen == llm_old.seen and llm_new.tool_names == llm_old.tool_names
    assert cl_new.calls == cl_old.calls
    assert not any("retrieval" in t for t in out_new["trace"])


def test_arms_questions_are_read_from_the_hash_checked_sources():
    A = REPO / "results" / "assistant"
    spec = json.loads((A / "arms_questions_v1.json").read_text(encoding="utf-8"))
    qs, inputs = S.arms_questions(spec, A)
    assert [q["id"] for q in qs] == [a["id"] for a in spec["questions"]] and len(qs) == 19
    assert all("search_procedures" in q["expected_tools"] for q in qs)
    assert set(inputs) >= {"dev_questions_assistant_v2.json", "scenario_questions_w13_v2.json"}
    with pytest.raises(SystemExit):  # negative: an id with the wrong kind is refused
        S.arms_questions({**spec, "questions": [{**spec["questions"][0], "kind": "zone_summary"}]}, A)


# ---- arms v1 Arm 3 (results/assistant/arms_rule_v1_arm3.txt): thinking_arm3_fts = thinking + search_mode "fts"
ARM3_ARCHIVE_SHA = {"__init__.py": "a7552adae7bbac6b20dfe71a8a0704cd4e12c28dd418ae1020aad6dd850e3557",
                    "graph.py": "f1a6c1ba58432d2e26464c593cf01b65cc08d1883270d728ccc0fc0156673f52",
                    "report.py": "714f78644ca346158e34a3636fadbef25784778b59f99dd382fb8987ff5a3807",
                    "tools.py": "4e6a60218071f6d9b1c836d0b5858d920fb9e937eb2a1ac33fa25e6c57c44ff9"}
ARM3_SCRIPTS = [
    [call("search_procedures", {"query": "v"}), "done", json.dumps(GOOD)],                 # model search
    ["done", json.dumps(INVENTED), json.dumps(GOOD)],                                      # F4 code search
    [call("search_procedures", {"query": "v", "k": 7}), call("search_procedures", {"query": "w"}, "c2"), "done",
     json.dumps(INVENTED), json.dumps(GOOD)],                                              # two model searches, retry
]


def _arm3_graph(llm, client, search_mode=None):
    m = S.MODELS["thinking_arm3_fts"]
    return G.build_graph(llm, client, "B2", count_tokens=_words, num_ctx=8192, num_predict=8192,
                         flags={**G.FLAGS, **m["flags"]}, search_mode=search_mode or m["search_mode"])


def _load_arm3_archive_graph():
    """The archived pre-Arm-3 graph module (results/assistant/archive_arms_v1_arm3_code), imported as its own package
    without writing bytecode into the archive."""
    import importlib
    d = REPO / "results" / "assistant" / "archive_arms_v1_arm3_code"
    for f, h in ARM3_ARCHIVE_SHA.items():
        assert hashlib.sha256((d / f).read_bytes()).hexdigest() == h
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("assistant_arm3_archive", d / "__init__.py",
                                                      submodule_search_locations=[str(d)])
        pkg = importlib.util.module_from_spec(spec)
        sys.modules["assistant_arm3_archive"] = pkg
        spec.loader.exec_module(pkg)
        return importlib.import_module("assistant_arm3_archive.graph")
    finally:
        sys.dont_write_bytecode = old


def test_arms_arm3_entry_is_the_thinking_entry_with_fts_search():
    a3, th = S.MODELS["thinking_arm3_fts"], S.MODELS["thinking"]
    assert a3 == {**th, "version": "arms-v1-arm3", "search_mode": "fts"}
    assert a3["prompt"] == "assistant_system_v1_8.txt" and a3["flags"] == th["flags"] and "retrieval" not in a3
    assert S.entry_call_options(a3, 1) is None and S.entry_prompt_problem(a3) is None
    assert all("search_mode" not in m for k, m in S.MODELS.items() if k != "thinking_arm3_fts")


@pytest.mark.parametrize("replies", ARM3_SCRIPTS)
def test_arms_arm3_sends_mode_fts_on_every_search_model_and_f4(replies):
    cl3, cl0 = FakeClient(), FakeClient()
    llm3, llm0 = FakeLLMKw(list(replies)), FakeLLMKw(list(replies))
    out3 = G.run(_arm3_graph(llm3, cl3), Q1, system_prompt="SYS")
    out0 = G.run(_arm3_graph(llm0, cl0, search_mode="hybrid"), Q1, system_prompt="SYS")  # the thinking graph
    searches = [(p, q) for p, q in cl3.calls if p == "/procedures/search"]
    assert searches and all(q.get("mode") == "fts" for _, q in searches)
    assert all("mode" not in q for p, q in cl0.calls)  # negative: the default sends no mode
    recs = [t for t in out3["trace"] if t["kind"] == "tool" and t["name"] == "search_procedures"]
    assert len(recs) == len(searches) and all(t["search_mode"] == "fts" for t in recs)
    if replies[0] == "done":  # the F4 code search also sends mode=fts
        assert [t.get("code_search_reason") for t in recs] == ["invalid_chunk_without_search"]
    # everything else is the thinking graph: same calls without the mode parameter, same trace without search_mode
    assert [(p, {k: v for k, v in q.items() if k != "mode"}) for p, q in cl3.calls] == cl0.calls
    strip = lambda o: _no_latency([{k: v for k, v in t.items() if k != "search_mode"} for t in o["trace"]])  # noqa
    assert strip(out3) == strip(out0) and out3["report"] == out0["report"] and out3["valid"] == out0["valid"]
    assert llm3.seen == llm0.seen and llm3.kwargs == llm0.kwargs and llm3.tool_names == llm0.tool_names


def test_arms_arm3_mode_checks():
    with pytest.raises(ValueError):
        make_tools(FakeClient(), "B2", search_mode="vector")  # vector / hybrid_norerank are not tool modes
    with pytest.raises(ValueError):
        G.build_graph(FakeLLMKw([]), FakeClient(), "B2", flags={F4: False}, retrieval=False, search_mode="fts")
    with pytest.raises(ValueError):
        G.build_graph(FakeLLMKw([]), FakeClient(), "B2", search_mode="bm25")


@pytest.mark.parametrize("replies", V111_SCRIPTS)
@pytest.mark.parametrize("entry", ["thinking", "thinking_v1_11_T1", "thinking_arm1_noretrieval"])
def test_arms_arm3_older_entries_make_the_same_calls_as_the_arm3_archive(entry, replies):
    old_g = _load_arm3_archive_graph()
    m = S.MODELS[entry]
    flags = {**G.FLAGS, **m["flags"]}
    kw = dict(count_tokens=_words, num_ctx=8192, num_predict=8192, call_options=S.entry_call_options(m, 1),
              **({} if m.get("retrieval", True) else {"retrieval": False}))
    if not m.get("retrieval", True):  # Arm 1 rejects GOOD (its chunk was never searched): one more reply to retry
        replies = list(replies) + [json.dumps(NR_GOOD)]
    cl_old, cl_new = FakeClient(), FakeClient()
    llm_old, llm_new = FakeLLMKw(list(replies)), FakeLLMKw(list(replies))
    out_old = old_g.run(old_g.build_graph(llm_old, cl_old, "B2", flags=dict(flags), **kw), Q1, system_prompt="SYS")
    out_new = G.run(G.build_graph(llm_new, cl_new, "B2", flags=dict(flags), **kw), Q1, system_prompt="SYS")
    assert _no_latency(out_new) == _no_latency(out_old)
    assert llm_new.kwargs == llm_old.kwargs and llm_new.seen == llm_old.seen and llm_new.tool_names == llm_old.tool_names
    assert cl_new.calls == cl_old.calls and all("mode" not in q for _, q in cl_new.calls)
    assert not any("search_mode" in t for t in out_new["trace"])


# ---- v1.12 (results/assistant/model_choice_rule_v1_12.txt, arms_rule_v1_arm1b.txt, arms_rule_v1_arm3b.txt):
# thinking_v1_12_T2 (num_ctx 32768, options on every call, history_strip) and the arms v1b entries on --base t0|t2
V112_ARCHIVE = REPO / "results" / "assistant" / "archive_v1_12_code"
V112_ARCHIVE_SHA = {"__init__.py": "a7552adae7bbac6b20dfe71a8a0704cd4e12c28dd418ae1020aad6dd850e3557",
                    "graph.py": "2d876329c8611ebf4d408c3de78a029c2e2893b41fb6698a1a51d2d48e8df4fb",
                    "report.py": "714f78644ca346158e34a3636fadbef25784778b59f99dd382fb8987ff5a3807",
                    "tools.py": "920014e822aa153071cedf53520b03ad9b1532a5f0fac8a401bc6b8af031f237",
                    "run_assistant_dev.py": "c122b2a9e72c794fed8fc73a623d25f7ac102e9de7fb21b670fc653dff975e4d"}
T2_OPTS = {"num_ctx": 32768, "num_predict": 8192, "temperature": 0, "seed": 0}
ARM1B_LINE = ("- Not available: if the tools do not contain an event fact (for example weather, injuries, vehicle makes, "
              "names, or anything outside the stored fields), say that it is not available.")
OPEN_THINK = "I should look up the event and then search the procedures before I answer"  # no </think>: all thinking


def _v112_archive_check():
    for f, h in V112_ARCHIVE_SHA.items():
        assert hashlib.sha256((V112_ARCHIVE / f).read_bytes()).hexdigest() == h, f


def _load_v112_archive_graph():
    """The archived pre-v1.12 graph module (results/assistant/archive_v1_12_code), imported as its own package
    without writing bytecode into the archive."""
    import importlib
    _v112_archive_check()
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("assistant_v112_archive", V112_ARCHIVE / "__init__.py",
                                                      submodule_search_locations=[str(V112_ARCHIVE)])
        pkg = importlib.util.module_from_spec(spec)
        sys.modules["assistant_v112_archive"] = pkg
        spec.loader.exec_module(pkg)
        return importlib.import_module("assistant_v112_archive.graph")
    finally:
        sys.dont_write_bytecode = old


def _load_v112_archive_runner():
    """The archived pre-v1.12 runner (its graph import resolves to the current src/assistant package)."""
    _v112_archive_check()
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("run_assistant_dev_v112_archive",
                                                      V112_ARCHIVE / "run_assistant_dev.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.dont_write_bytecode = old


def _entry_graph_kw(m):
    """The build_graph keyword arguments the runner uses for entry m (one graph, run 1)."""
    o = m["options"]
    return dict(count_tokens=_words, num_ctx=o["num_ctx"], num_predict=o["num_predict"],
                flags={**G.FLAGS, **m["flags"]}, call_options=S.entry_call_options(m, 1),
                **({} if m.get("retrieval", True) else {"retrieval": False}),
                **({"search_mode": m["search_mode"]} if m.get("search_mode", "hybrid") != "hybrid" else {}),
                **({"history_strip": True} if m.get("history_strip") else {}))


def test_v112_t2_entry_is_the_thinking_entry_with_32768_greedy_options_and_history_strip():
    t2, th = S.MODELS["thinking_v1_12_T2"], S.MODELS["thinking"]
    assert t2 == {**th, "version": "v1.12-T2", "options": {"num_ctx": 32768, "num_predict": 8192, "think": False},
                  "call_options": T2_OPTS, "history_strip": True}
    assert t2["tag"] == "qwen3:4b" and t2["digest"] == V16_DIGEST and t2["prompt"] == "assistant_system_v1_8.txt"
    assert t2["flags"] == th["flags"] == V19_G_OFF and S.entry_prompt_problem(t2) is None
    assert [S.entry_call_options(t2, k) for k in (1, 2, 3)] == [T2_OPTS] * 3
    S.entry_call_options(t2, 1)["seed"] = 99  # a copy: the entry is not changed
    assert t2["call_options"] == T2_OPTS
    assert all("call_options" not in m and "history_strip" not in m for k, m in S.MODELS.items()
               if k != "thinking_v1_12_T2")


@pytest.mark.parametrize("replies", V111_SCRIPTS)
def test_v112_t2_sends_its_options_on_every_model_and_report_call(replies):
    t2 = S.MODELS["thinking_v1_12_T2"]
    llm = FakeLLMKw(list(replies))
    out = G.run(G.build_graph(llm, FakeClient(), "B2", **_entry_graph_kw(t2)), Q1, system_prompt="SYS")
    calls = [t for t in out["trace"] if t["kind"] in ("model", "report", "plan")]
    assert len(llm.kwargs) == len(calls) == len(replies)  # every call, report attempt 2 included
    assert llm.kwargs == [{"options": T2_OPTS}] * len(replies)
    assert [t["options_sent"] for t in calls] == [T2_OPTS] * len(calls)
    assert all("history_tokens_removed" in t and "history_strip_tokens" in t for t in calls)
    assert not any("options_sent" in t or "history_tokens_removed" in t for t in out["trace"]
                   if t["kind"] in ("tool", "validate"))


def test_v112_t2_context_check_uses_32768():
    t2 = S.MODELS["thinking_v1_12_T2"]
    llm = FakeLLMKw([reply("done", prompt=20000, ev=9000), reply(json.dumps(BASE), prompt=24000, ev=9000)])
    out = G.run(G.build_graph(llm, FakeClient(), "B2", **_entry_graph_kw(t2)), "Status of evt_900002?",
                system_prompt="SYS")
    c = _calls(out)
    assert [t["prompt_plus_eval"] for t in c] == [29000, 33000]
    assert [t["over_num_ctx"] for t in c] == [False, True]  # over 32768, not over 8192


def _strip_script():
    """Round 1: a tool call made from inside the thinking (no </think>); round 2: a closed reply; then a valid
    report on attempt 2 (attempt 1 is cut off without </think>)."""
    return [reply(OPEN_THINK, prompt=100, ev=15, tool_calls=[SEARCH_CALL]),
            reply("<think>ok</think>done", prompt=200, ev=5),
            reply("still thinking about the steps", prompt=300, ev=5),
            reply("<think>fine</think>" + json.dumps(GOOD), prompt=400, ev=50)]


def test_v112_history_strip_empties_replies_without_think_close_and_records_the_tokens():
    flags = {**G.FLAGS, **S.MODELS["thinking"]["flags"]}
    kw = dict(count_tokens=_words, num_ctx=32768, num_predict=8192, flags=flags, call_options=T2_OPTS)
    llm_on, llm_off = FakeLLMKw(_strip_script()), FakeLLMKw(_strip_script())
    out_on = G.run(G.build_graph(llm_on, FakeClient(), "B2", history_strip=True, **kw), Q1, system_prompt="SYS")
    out_off = G.run(G.build_graph(llm_off, FakeClient(), "B2", **kw), Q1, system_prompt="SYS")
    n_open, n_cut = _words(OPEN_THINK), _words("still thinking about the steps")
    # the history sent with round 2: round 1's reply has an empty content, its tool call kept
    ai_on = [m for m in llm_on.seen[1] if isinstance(m, AIMessage)]
    ai_off = [m for m in llm_off.seen[1] if isinstance(m, AIMessage)]
    assert ai_on[-1].content == "" and ai_on[-1].tool_calls == ai_off[-1].tool_calls and ai_on[-1].tool_calls
    assert ai_off[-1].content == OPEN_THINK  # negative: without history_strip the thinking stays in the history
    # a closed reply keeps its answer (strip_think as before)
    assert [m.content for m in llm_on.seen[2] if isinstance(m, AIMessage)][-1] == "done"
    # report attempt 2 sees attempt 1 emptied
    assert [m.content for m in llm_on.seen[3] if isinstance(m, AIMessage)][-1] == ""
    assert [m.content for m in llm_off.seen[3] if isinstance(m, AIMessage)][-1] == "still thinking about the steps"
    c = _calls(out_on)
    assert [t["history_strip_tokens"] for t in c] == [n_open, 0, n_cut, 0]
    assert [t["history_tokens_removed"] for t in c] == [0, n_open, n_open, n_open + n_cut]
    assert out_on["valid"] and out_on["report"] == out_off["report"] and out_on["report_attempts"] == 2
    # the trace is otherwise the same (the replies are scripted)
    strip = lambda o: _no_latency([{k: v for k, v in t.items() if k not in ("history_strip_tokens",  # noqa: E731
                                                                            "history_tokens_removed")}
                                   for t in o["trace"]])
    assert strip(out_on) == strip(out_off)
    assert not any("history_strip_tokens" in t or "history_tokens_removed" in t for t in out_off["trace"])


@pytest.mark.parametrize("replies", V111_SCRIPTS)
@pytest.mark.parametrize("entry", sorted(k for k in S.MODELS if k != "thinking_v1_12_T2"))
def test_v112_existing_entries_make_the_same_calls_as_the_v112_archive(entry, replies):
    old_g = _load_v112_archive_graph()
    m = S.MODELS[entry]
    kw = _entry_graph_kw(m)
    assert "history_strip" not in kw
    pad = [json.dumps(GOOD if m.get("retrieval", True) else NR_GOOD)] * 4  # spare replies (retries, G2 plan, G3)
    replies = list(replies) + pad
    cl_old, cl_new = FakeClient(), FakeClient()
    llm_old, llm_new = FakeLLMKw(list(replies)), FakeLLMKw(list(replies))
    out_old = old_g.run(old_g.build_graph(llm_old, cl_old, "B2", **kw), Q1, system_prompt="SYS")
    out_new = G.run(G.build_graph(llm_new, cl_new, "B2", **kw), Q1, system_prompt="SYS")
    assert _no_latency(out_new) == _no_latency(out_old)
    assert llm_new.kwargs == llm_old.kwargs and llm_new.seen == llm_old.seen and llm_new.tool_names == llm_old.tool_names
    assert cl_new.calls == cl_old.calls
    assert not any("history_strip_tokens" in t or "history_tokens_removed" in t for t in out_new["trace"])


def test_v112_runner_entries_and_options_of_existing_entries_are_unchanged():
    old = _load_v112_archive_runner()
    assert set(S.MODELS) == set(old.MODELS) | {"thinking_v1_12_T2"}
    for k, m in old.MODELS.items():
        assert S.MODELS[k] == m, k
        assert [S.entry_call_options(m, r) for r in (1, 2, 3)] == [old.entry_call_options(m, r) for r in (1, 2, 3)]
        assert S.entry_prompt_problem(m) == old.entry_prompt_problem(m)
    assert S.ARMS_SOURCES == old.ARMS_SOURCES


def test_v112_report_header_shows_the_fixed_t2_options(tmp_path):
    t2 = S.MODELS["thinking_v1_12_T2"]
    q = {"id": "q2", "kind": "status_fact", "expected_tools": ["get_event"], "expected_args": {},
         "checks": {"status_entry": "evt_900002"}, "question": "Status of evt_900002?"}
    graph = G.build_graph(FakeLLMKw(["done", json.dumps(BASE)] * 3), FakeClient(), "B2", **_entry_graph_kw(t2))
    out_dir = tmp_path / "runs"
    out_dir.mkdir()
    rows = S.run_all([q], lambda question, qid: G.run(graph, question, "SYS", question_id=qid), None, out_dir,
                     repeats=3)
    meta = {"questions_file": "q.json", "run_utc": "now", "inputs_sha256": {"q.json": "0" * 64}, "repeats": 3,
            "system_prompt_sha256": "1" * 64, "warmup_s": 1.0, "warmup_answer": "OK", "gpu_used_before": "1 MiB",
            "gpu_used_after": "2 MiB", "ollama_ps": [], "num_ctx": 32768, "num_predict": 8192,
            "call_options": {str(k): S.entry_call_options(t2, k) for k in (1, 2, 3)}}
    text = "\n".join(S.report_lines(meta, rows, out_dir))
    assert ("options of every model and report call {'num_ctx': 32768, 'num_predict': 8192, 'temperature': 0, "
            "'seed': 0}, thinking off, num_ctx 32768") in text
    assert "seed = run number" not in text


def test_v112_arms_b_entries_on_each_base():
    th, t2 = S.MODELS["thinking"], S.MODELS["thinking_v1_12_T2"]
    assert S.BASES == {"t0": "thinking", "t2": "thinking_v1_12_T2"}
    assert set(S.ARMS_B) == {"thinking_arm1b_noretrieval", "thinking_arm3b_fts_or"}
    assert not set(S.ARMS_B) & set(S.MODELS)
    a1 = S.MODELS["thinking_arm1_noretrieval"]
    for base, b in (("t0", th), ("t2", t2)):
        e1 = S.arm_entry("thinking_arm1b_noretrieval", base)
        assert e1 == {**b, "version": "arms-v1-arm1b", "prompt": "assistant_system_v1_8_arm1b.txt",
                      "flags": a1["flags"], "retrieval": False, "base": base, "base_entry": S.BASES[base]}
        e3 = S.arm_entry("thinking_arm3b_fts_or", base)
        assert e3 == {**b, "version": "arms-v1-arm3b", "search_mode": "fts_or", "base": base,
                      "base_entry": S.BASES[base]}
        for e in (e1, e3):
            assert S.entry_prompt_problem(e) is None
            assert S.entry_call_options(e, 1) == (None if base == "t0" else T2_OPTS)
            assert e["options"]["num_ctx"] == (8192 if base == "t0" else 32768)
            assert e.get("history_strip", False) is (base == "t2")
        assert S.entry_prompt_problem({**e1, "prompt": "assistant_system_v1_8_arm1.txt"})  # negative: Arm 1's prompt
    # t0 Arm 1b = Arm 1 except version and prompt; t0 Arm 3b = Arm 3 except version and search mode
    e1 = S.arm_entry("thinking_arm1b_noretrieval", "t0")
    assert {k: v for k, v in e1.items() if k not in ("version", "prompt", "base", "base_entry")} == {
        k: v for k, v in a1.items() if k not in ("version", "prompt")}
    assert S.entry_prompt_problem({**a1}) is None  # Arm 1 keeps its own prompt


def test_v112_arm1b_prompt_is_arm1_with_only_the_not_available_line_replaced():
    arm1 = (REPO / "prompts" / "assistant_system_v1_8_arm1.txt").read_bytes()
    arm1b = (REPO / "prompts" / "assistant_system_v1_8_arm1b.txt").read_bytes()
    l1, l1b = arm1.split(b"\n"), arm1b.split(b"\n")
    assert len(l1) == len(l1b) and b"\r" not in arm1b and b"\r" not in arm1
    diff = [i for i, (x, y) in enumerate(zip(l1, l1b)) if x != y]
    assert diff == [15]  # line 16 only
    assert l1[15].decode("utf-8").endswith(" Do not fill gaps with general knowledge.")
    assert l1b[15].decode("utf-8") == ARM1B_LINE
    assert ARM1_SENT in arm1b.decode("utf-8")  # the no-library sentence (I2 instruction) is kept


@pytest.mark.parametrize("base", ["t0", "t2"])
@pytest.mark.parametrize("replies, question", [
    (["done", json.dumps(NR_GOOD)], Q1),
    ([call("search_procedures", {"query": "v"}), "done", json.dumps(NR_GOOD)], Q1),         # unbound search attempt
    (["done", json.dumps(INVENTED), json.dumps(INVENTED)], Q1),                           # invented chunk: no F4 search
])
def test_v112_arm1b_makes_no_search_on_either_base(base, replies, question):
    e = S.arm_entry("thinking_arm1b_noretrieval", base)
    client, llm = FakeClient(), FakeLLMKw(list(replies))
    out = G.run(G.build_graph(llm, client, "B2", **_entry_graph_kw(e)), question, system_prompt="SYS")
    assert "search_procedures" not in llm.tool_names and len(llm.tool_names) == 3
    assert not any(p.startswith("/procedures") for p, _ in client.calls)
    assert not any(t.get("code_search") for t in out["trace"])
    first_report = [m for m in llm.seen[len(replies) - out["report_attempts"]] if isinstance(m, HumanMessage)][-1]
    assert first_report.content == G.REPORT_INSTRUCTION_NO_RETRIEVAL  # I2 unchanged
    assert llm.kwargs == ([{}] if base == "t0" else [{"options": T2_OPTS}]) * len(replies)


@pytest.mark.parametrize("base", ["t0", "t2"])
@pytest.mark.parametrize("replies", ARM3_SCRIPTS)
def test_v112_arm3b_sends_mode_fts_or_on_every_search(base, replies):
    e = S.arm_entry("thinking_arm3b_fts_or", base)
    cl, llm = FakeClient(), FakeLLMKw(list(replies))
    out = G.run(G.build_graph(llm, cl, "B2", **_entry_graph_kw(e)), Q1, system_prompt="SYS")
    searches = [q for p, q in cl.calls if p == "/procedures/search"]
    assert searches and all(q.get("mode") == "fts_or" for q in searches)
    recs = [t for t in out["trace"] if t["kind"] == "tool" and t["name"] == "search_procedures"]
    assert len(recs) == len(searches) and all(t["search_mode"] == "fts_or" for t in recs)
    if replies[0] == "done":  # the F4 code search also sends mode=fts_or
        assert [t.get("code_search_reason") for t in recs] == ["invalid_chunk_without_search"]
    # the same run as the base entry's hybrid graph apart from the mode
    b = S.MODELS[S.BASES[base]]
    cl0, llm0 = FakeClient(), FakeLLMKw(list(replies))
    out0 = G.run(G.build_graph(llm0, cl0, "B2", **_entry_graph_kw(b)), Q1, system_prompt="SYS")
    assert [(p, {k: v for k, v in q.items() if k != "mode"}) for p, q in cl.calls] == cl0.calls
    assert llm.seen == llm0.seen and llm.kwargs == llm0.kwargs and out["report"] == out0["report"]


def test_v112_fts_or_tool_mode_and_checks():
    cl = FakeClient()
    tools = {t.name: t for t in make_tools(cl, "B2", search_mode="fts_or")}
    tools["search_procedures"].invoke({"query": "verify", "k": 5})
    assert cl.calls[-1][1].get("mode") == "fts_or"
    with pytest.raises(ValueError):
        G.build_graph(FakeLLMKw([]), FakeClient(), "B2", flags={F4: False}, retrieval=False, search_mode="fts_or")


@pytest.mark.parametrize("argv", [["--model", "thinking_arm1b_noretrieval"], ["--model", "thinking_arm3b_fts_or"],
                                  ["--model", "thinking", "--base", "t0"],
                                  ["--model", "thinking_v1_12_T2", "--base", "t2"]])
def test_v112_runner_base_flag_is_required_for_arms_b_and_refused_otherwise(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["run_assistant_dev.py", *argv])
    with pytest.raises(SystemExit) as e:
        S.main()
    assert "--base is required" in str(e.value.code)


def test_v112_runner_base_choices(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_assistant_dev.py", "--model", "thinking_arm3b_fts_or", "--base", "t1"])
    with pytest.raises(SystemExit) as e:
        S.main()
    assert e.value.code == 2  # argparse: invalid choice

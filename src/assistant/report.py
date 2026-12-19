"""IncidentReport (assistant v1, results/assistant/fixes_v1.md): the assistant's structured answer, its parser,
the code-filled sections and the validator.

Two kinds of sections:
  code-filled   event_status_and_confidence, zone_summaries, events_not_found. Built by the graph from THIS run's
                tool results (code_sections); the model never writes them (any such keys in its reply are ignored).
  model-written observed_facts, applicable_procedure, interpretation, not_available. Parsed from the model's JSON
                (any <think>...</think> text, and a reply that only CLOSES a think block, is removed first).
Validation (validate_report) is deterministic and uses only the question and this run's tool results (RunEvidence);
it runs on the raw JSON, so a reply that fails the schema still gets every problem reported at once:
  1 provenance        every event_id / chunk_id in the model-written sections was returned by a tool in this run;
                      an event that get_event reported as not found may be named in the text and in not_available,
                      but not in observed_facts[].event_ids
  2 named IDs         every evt_NNNNNN / zone_X named in the question has an entry in event_status_and_confidence,
                      zone_summaries or events_not_found
  3 qualifier         an observed fact, or the interpretation, that states an event's collision type whose
                      collision_type_status is not "observed" also says "not confirmed"
  4 not empty         interpretation is not empty, and observed_facts, applicable_procedure or not_available has an item
  6 no clock time/date  observed_facts and interpretation contain no clock time or date claim (DATE_TIME_RES:
                      epoch, UTC, GMT, hh:mm, a.m./p.m., month names, a year 1900-2099); the system stores only time
                      from the start of the clip. applicable_procedure and not_available are not checked by this rule
  5 no-entity question  (no event or zone named) search_procedures was called in this run, and the report has a
                      procedure step with a chunk_id or a not_available item about the procedure
  7 evidence quote    (v1.2) every applicable_procedure item has a "quote" of at least QUOTE_MIN_WORDS words that
                      appears in the text of one of its cited passages, as returned by search_procedures in this run
                      (compared after normalise_quote: case, whitespace and quote characters). Not checked for a step
                      whose cited chunk_ids were all not returned (rule 1 already rejects it)
  8 step-quote overlap (v1.3) at least OVERLAP_MIN (50%) of the step's distinct content words (lower-case words of
                      3+ letters, not in STOP_WORDS) also appear in its quote. Exact word match, no stemming. Checked
                      when the quote is not empty and the step cites a passage returned in this run
Retry (v1.3, assemble(previous=...)): a model-written key that the retry leaves out or empty keeps the previous
attempt's value when that value was filled and no problem of the previous attempt was about that key (_problem_keys);
the merged report is validated as a whole. The kept keys are returned (graph: kept_from_previous_attempt).
Quote repair (v1.4, repair_quotes, before validation): for a step that rule 8 would reject (_rule8_rejects), every
passage the step cites that search_procedures returned in this run is split into sentences (passage_sentences); the
sentence with the highest overlap_share with the step that has >= QUOTE_MIN_WORDS words and appears in the passage
(normalise_quote, as rule 7) is chosen (ties: the first in chunk_id and passage order). If its overlap is >= OVERLAP_MIN
it replaces the quote, the step text and chunk_ids are kept, and a repair record {question_id, step, old_quote,
new_quote, chunk_id, overlap} is returned; otherwise nothing changes and rule 8 rejects the step as before. A passage
that the step does not cite, or that was not returned in this run, is never used. Rules 1-8 then run unchanged.
v1.5 (results/assistant/assistant_v1_5_changes.md; rules 1-8 themselves unchanged):
  quote repair   passage_sentences first joins every line that does not end with '.', '!' or '?' to the next line
                 (one space), so a sentence broken over lines is one candidate sentence
  rule 6         digits that are part of a doc_id or chunk_id returned by search_procedures in this run are ignored
                 (without_returned_ids; e.g. the 2008 in TIM-PR-INFO-2008)
  retry merge    a retry reply that is a single step object or a list of step objects instead of a full report
                 (retry_steps) is taken as applicable_procedure and merged with every previous section that had no
                 problem, then validated as usual
  event_ids      when exactly one event was returned in this run, an observed fact with empty event_ids gets that
                 event_id (fill_event_ids; graph: code_filled_event_ids)
  The code search after a missing search_procedures call (SEARCH_NOT_CALLED) is done by the graph.
v1.6 (results/assistant/assistant_v1_6_changes.md; rules 1-8 unchanged): split_think splits a reply at its last
  </think> (the trace records characters and tokens of both parts); LENGTH_CUT_PROBLEM is the problem the graph adds
  to a report attempt whose reply ended at the length limit (num_predict).
v1.8 (results/assistant/dev_run_v1_8_report.md; from quote_rejection_diagnosis_v1_7.md). Each change has a flag; the
  functions below take flags (a dict, FLAG_NAMES keys); a missing or empty dict means every flag off, i.e. the v1.7
  validator. The graph passes graph.FLAGS.
  F1 F1_short_whole_unit_quote  rule 7: a quote under QUOTE_MIN_WORDS words is accepted if, after normalisation, it
                                equals a complete unit of a cited passage it was found in (whole_unit: the passage split
                                at line breaks, list markers and sentence ends . ! ?; trailing . ! ? ; : , ignored on
                                both sides). Rule 8 still applies. Accepted quotes are listed (validate record:
                                short_whole_unit_quotes)
  F2 F2_chunk_reattribution     before quote repair and validation: a step whose cited chunk_ids were all returned by
                                search_procedures in this run, whose quote is in none of them but is found (same
                                normalisation) in exactly one other passage returned in this run, gets chunk_ids =
                                [that chunk_id] (reattribute_chunks; record {question_id, step_index, old_chunk_ids,
                                new_chunk_id}; validate record: chunk_reattribution). 0 or 2+ other passages: no change
  F3 F3_list_marker_normalisation  quote and passage are compared after list markers are removed from both
                                (without_list_markers: '- • * ▪ ● ◦ ‣ ∙ ·' or '1.'/'1)' at a line start, or after
                                '. ! ? : ;' inside a line), then normalise_quote. The diagnosis found list markers as
                                the only FORMAT_MISMATCH; no other character is normalised. Used by rule 7, F1 and F2
  F4 F4_intent_code_search      (graph) see graph.py
  F5 F5_rollover_rule           validator rule 9 (below)
  9 rollover          (v1.8, F5) when an event named in the question has the stored rollover not_predicted (null in the
                      database; ROLLOVER_NULL in the B2 view), observed_facts and the interpretation must not state
                      that a rollover did or did not happen (rollover_claim: ROLL_CLAIM_RES after the allowed phrases
                      ROLL_ALLOWED_RES are removed). Allowed: the rollover is not predicted / not detected / not
                      available, the system does not detect or predict rollovers, whether a rollover happened.
                      applicable_procedure and not_available are not checked by this rule
v1.9 (results/assistant/dev_run_v1_9_report.md). G flags (absent = off; all G flags off = the v1.8 code):
  G1 G1_code_quote_selection    after F2 (and with F3 in the comparison), before the v1.4 quote repair and validation
                                (select_quotes): a backslash before a quote character (\\' \\") is removed from every
                                quote first; then, for a step whose quote is not found in any cited passage returned in
                                this run (rule 7 "not found"), the cited passages are split into units (text_units, the
                                F1 units) and the unit with the highest overlap_share with the step is taken; if that
                                overlap is >= OVERLAP_MIN and the unit has >= QUOTE_MIN_WORDS words (or is a whole unit
                                accepted by F1 with F1 on), the quote becomes the unit's exact text (a substring of the
                                passage; nothing else is ever written). Records {question_id, step_index, old_quote,
                                new_quote, overlap, chunk_id, kind} (validate record: quote_selection)
  G2-G5                         (graph and runner) see graph.py
v1.10 (results/assistant/dev_run_v1_10_report.md). H flags (absent = off; all H flags off = the v1.9 code):
  H1 H1_presence_penalty        (graph) presence_penalty on every report call, see graph.py
  H2 H2_prompt_limits           (runner) the system prompt prompts/assistant_system_v1_10.txt (v1_9 + two lines)
  H3 H3_loop_diagnostics        measurement only (graph): every model, plan or report reply with done_reason "length"
                                gets a loop record (loop_diagnosis below); nothing else changes
  loop_diagnosis(content): the reply is split into sentences (LOOP_SENTENCE_RE: a run of characters without a
  line break, a double quote, a backslash or a JSON bracket, ending at . ! or ?; whitespace collapsed; at least
  LOOP_MIN_WORDS words). If one sentence appears LOOP_MIN_COUNT (3) or more times, loop_detected is true and the
  record gives the sentence (the most frequent; ties: the first to appear), its count, the JSON field its last
  appearance is inside (field: "<section>" or "<section>[].<key>", from the nearest preceding "key": of the reply
  text, which may be cut; None if no key precedes it) and the count per field (fields). end_field is the field the
  reply's last character is inside (where a cut reply stopped), with or without a loop.
Arms v1 (retrieval ablation, results/assistant/arms_rule_v1.txt): assemble / validate_report / schema_problems take
retrieval (default True = everything above, unchanged). retrieval=False is the Arm 1 entry (no search_procedures
tool): steps follow ProcedureStepNoRetrieval (chunk_ids and quote may be empty) and rules 5, 7 and 8 are skipped
(rule 5 is the rule the arms rule text calls "rule 4"; run_log_arms_rule_v1.txt, I1). SCHEMA_HINT_NO_RETRIEVAL is
SCHEMA_HINT with a step template without chunk_ids and quote.
"""
import copy
import json
import re
from typing import Optional

from pydantic import BaseModel, Field, ValidationError

from .tools import ROLLOVER_NULL, collision_type_status, qualified_collision_type, stored_collision_type  # noqa: F401

EVENT_ID_RE = re.compile(r"\bevt_\d{6}\b")
ZONE_RE = re.compile(r"\bzone_[A-E]\b")
NOT_CONFIRMED_RE = re.compile(r"not[ _]confirmed", re.I)
PROCEDURE_NA_RE = re.compile(r"\bprocedure", re.I)
DATE_TIME_RES = [
    re.compile(r"\bepoch\b", re.I),
    re.compile(r"\b(?:UTC|GMT)\b", re.I),
    re.compile(r"(?<![\d:])\d{1,2}:\d{2}(?::\d{2})?(?![\d:])"),                     # hh:mm, hh:mm:ss
    re.compile(r"(?<!\w)[ap]\.\s?m\.(?!\w)|\b\d{1,2}\s?[ap]m\b", re.I),             # a.m., p.m., 9am, 9 pm
    re.compile(r"\b(?:January|February|March|April|June|July|August|September|October|November|December)\b", re.I),
    re.compile(r"\bMay\s+\d{1,4}\b|\b\d{1,2}\s+May\b"),                               # 'May' only next to a number
    re.compile(r"(?<![\w.])(?:19|20)\d{2}(?!\w|\.\d)"),                                 # a year 1900-2099
]
DATE_TIME_PROBLEM = "the system stores no clock time or date; remove it or list it in not_available"
SEARCH_NOT_CALLED = "the question names no event or zone, but search_procedures was not called in this run"
STEP_KEYS = ("quote", "chunk_ids", "chunk_id")  # v1.5 retry_steps: a reply object with one of these and no report key
LENGTH_CUT_PROBLEM = "the reply was cut at the length limit"  # v1.6: added by the graph (num_predict reached)
MODEL_KEYS = ("observed_facts", "applicable_procedure", "interpretation", "not_available")
CODE_KEYS = ("event_status_and_confidence", "zone_summaries", "events_not_found")
EVENT_ENTRY_FIELDS = ("event_id", "status", "confidence", "collision_type", "collision_type_status", "rollover", "zone",
                      "camera_id", "accident_time_s")
FAILURE_MESSAGE = "A reliable report could not be produced"
QUOTE_MIN_WORDS = 8
QUOTE_NOT_FOUND = ("the quote is not found in the cited passage; copy a supporting sentence word for word from the "
                   "passage, or remove this step")
QUOTE_TOO_SHORT = (f"the quote is shorter than {QUOTE_MIN_WORDS} words; copy a supporting sentence of at least "
                   f"{QUOTE_MIN_WORDS} words word for word from the passage, or remove this step")
OVERLAP_MIN = 0.5
OVERLAP_PROBLEM = ("the step says things its quote does not support; rewrite the step using the quote's own words, or "
                   "remove this step")
CONTENT_WORD_RE = re.compile(r"[a-z]{3,}")
# A fixed English stop-word list (words of 3+ letters only; shorter words are never content words). "not" and "no"
# are deliberately absent, so a negation in a step must be supported by its quote.
STOP_WORDS = frozenset("""
the and for are was were been being but nor yet you your yours all any can could may might must shall should will
would has have had having does did doing done this that these those there their theirs them they then than thus its
his her hers him she our ours who whom whose which what when where while why how with without within from into onto
upon over under about above below after before between through during until against among off out also only such
each both either neither other others some more most many much very too just same own here once again further
because since although though whether per via use used using get gets got let say said like well etc every
itself himself herself themselves ourselves yourself myself any anyone anything someone something
""".split())
_QUOTE_CHARS = str.maketrans({"‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'", "`": "'",
                              "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"'})
# v1.8 flags (graph.FLAGS sets them; absent = off)
F1, F2, F3, F4, F5 = ("F1_short_whole_unit_quote", "F2_chunk_reattribution", "F3_list_marker_normalisation",
                      "F4_intent_code_search", "F5_rollover_rule")
# v1.9 flags (graph.FLAGS has them off; the runner turns them on for the v1.9 INSTRUCT entry)
G1, G2, G3, G4, G5 = ("G1_code_quote_selection", "G2_planning_step", "G3_more_report_attempts", "G4_prompt_example",
                      "G5_json_schema_output")
# v1.10 flags (graph.FLAGS has them off; the runner turns them on for its v1.10 INSTRUCT variants)
H1, H2, H3 = "H1_presence_penalty", "H2_prompt_limits", "H3_loop_diagnostics"
FLAG_NAMES = (F1, F2, F3, F4, F5, G1, G2, G3, G4, G5, H1, H2, H3)
# v1.10 H3: loop diagnostics (measurement only)
LOOP_SENTENCE_RE = re.compile(r'[^\s"\\{}\[\].!?][^"\\{}\[\]\n.!?]*[.!?]')
LOOP_KEY_RE = re.compile(r'"([A-Za-z_]+)"\s*:')
LOOP_MIN_WORDS, LOOP_MIN_COUNT = 3, 3
BACKSLASH_QUOTE_RE = re.compile(r"\\(['\"])")  # G1: a backslash before ' or " in a quote
LIST_BULLETS = "-•*▪●◦‣∙·"
LINE_MARKER_RE = re.compile(r"^(?:[" + re.escape(LIST_BULLETS) + r"]|\d{1,2}[.)])\s+")
INLINE_MARKER_RE = re.compile(r"(?<=[.!?:;])\s+(?:[" + re.escape(LIST_BULLETS) + r"]|\d{1,2}[.)])\s+")
UNIT_END_RE = re.compile(r"(?<=[.!?])\s+")
# rule 9 (F5): a rollover term; a claim that a rollover did or did not happen; phrases that are allowed
_ROLL = r"(?:roll[\s-]?overs?|rolled\s+over|roll(?:s|ing)?\s+over|overturn(?:ed|s|ing)?)"
_ROLL_C = _ROLL + r"(?!\s*(?:status|value|field|information|prediction|detection|flag|data)\b)"
ROLL_ALLOWED_RES = [
    re.compile(r"\bnot[\s_-]+(?:predicted|detected|available)\b", re.I),
    re.compile(r"\b(?:does|do|did|can|could|will|is|are|was|were)\s*(?:not|n't)\s+(?:able\s+to\s+)?"
               r"(?:predict|detect|identify)\w*(?:\s+\w+){0,2}?\s+" + _ROLL, re.I),
    re.compile(r"\bcannot\s+(?:predict|detect|identify)\w*(?:\s+\w+){0,2}?\s+" + _ROLL, re.I),
    re.compile(r"\b(?:whether|if)\s+(?:or\s+not\s+)?(?:\w+\s+){0,4}?" + _ROLL
               + r"(?:\s+(?:occurred|happened|took\s+place))?", re.I),
    re.compile(r"\bno\s+" + _ROLL + r"\s+(?:prediction|detection|data|information|value|field)s?\b", re.I),
]
ROLL_CLAIM_RES = [
    # negation: did not involve a rollover, was not rolled over, no rollover, without a rollover, rollover: no
    re.compile(r"\b(?:did|does|do|was|were|is|are|has|had|have)\s*(?:not|n't)\s+(?:\w+\s+){0,3}?" + _ROLL_C, re.I),
    re.compile(r"\b(?:no|without|never)\s+(?:a\s+|an\s+|any\s+)?" + _ROLL_C, re.I),
    re.compile(r"\b" + _ROLL + r"\s*(?::|=|-)\s*(?:no|none|false|absent|negative)\b", re.I),
    # affirmation: involved a rollover, rolled over, overturned, a rollover occurred, there was a rollover, rollover: yes
    re.compile(r"\b(?:involved|involves|involving|included|includes|including|had|has|experienced|experiences|"
               r"suffered|underwent|resulted\s+in|showed|shows)\s+(?:a\s+|an\s+|the\s+|one\s+)?" + _ROLL_C, re.I),
    re.compile(r"\b(?:rolled|rolls|rolling)\s+over\b|\boverturn(?:ed|s|ing)?\b", re.I),
    re.compile(r"\b" + _ROLL + r"\s+(?:occurred|happened|took\s+place|(?:is|was)\s+(?:confirmed|detected|observed|"
               r"present))", re.I),
    re.compile(r"\bthere\s+(?:was|were|is|are)\s+(?:a\s+|an\s+)?" + _ROLL_C, re.I),
    re.compile(r"\b" + _ROLL + r"\s*(?::|=|-)\s*(?:yes|true|present|confirmed|positive)\b", re.I),
]
ROLLOVER_PROBLEM = ("rollover is not predicted by the system: write that rollover is not predicted by the system, and do "
                    "not say that a rollover did or did not happen")


# ---- schema
class Fact(BaseModel):
    text: str = Field(min_length=1)
    event_ids: list[str] = Field(default_factory=list)


class ProcedureStep(BaseModel):
    text: str = Field(min_length=1)
    chunk_ids: list[str] = Field(min_length=1)
    quote: str = Field(min_length=1)  # v1.2: copied word for word from a cited passage (validator rule 7)


class ModelReport(BaseModel):
    """The sections the model writes."""
    observed_facts: list[Fact] = Field(default_factory=list)
    applicable_procedure: list[ProcedureStep] = Field(default_factory=list)
    interpretation: str = ""
    not_available: list[str] = Field(default_factory=list)


class EventEntry(BaseModel):
    """Code-filled: one looked-up event, copied from the B2 event view (tools.event_view)."""
    event_id: str
    status: str
    confidence: Optional[float] = None
    collision_type: Optional[str] = None
    collision_type_status: str
    rollover: Optional[str] = None
    zone: Optional[str] = None
    camera_id: Optional[str] = None
    accident_time_s: Optional[float] = None


class ZoneEntry(BaseModel):
    """Code-filled: one looked-up zone, copied from GET /zones/{zone}/summary."""
    zone: str
    n_events: int
    by_status: dict[str, int] = Field(default_factory=dict)
    by_collision_type: dict[str, int] = Field(default_factory=dict)


class ProcedureStepNoRetrieval(BaseModel):
    """Arms v1 (Arm 1, retrieval=False): a step written without the procedure library; chunk_ids and quote may be
    empty (results/assistant/arms_rule_v1.txt)."""
    text: str = Field(min_length=1)
    chunk_ids: list[str] = Field(default_factory=list)
    quote: str = ""


class ModelReportNoRetrieval(ModelReport):
    """Arms v1 (Arm 1): ModelReport with ProcedureStepNoRetrieval steps."""
    applicable_procedure: list[ProcedureStepNoRetrieval] = Field(default_factory=list)


class IncidentReport(ModelReport):
    """The full report: model-written sections + code-filled sections."""
    event_status_and_confidence: list[EventEntry] = Field(default_factory=list)
    zone_summaries: list[ZoneEntry] = Field(default_factory=list)
    events_not_found: list[str] = Field(default_factory=list)


# Placeholders only: they cannot match ^evt_\d{6}$ or #p\d{3}#c\d{2}$ (tests/test_assistant_graph.py checks this).
SCHEMA_HINT = json.dumps({
    "observed_facts": [{"text": "one fact copied from a tool result", "event_ids": ["<event_id returned by a tool>"]}],
    "applicable_procedure": [{"text": "one procedure sentence from a retrieved passage",
                              "chunk_ids": ["<chunk_id returned by search_procedures>"],
                              "quote": "<a sentence copied word for word from that passage that supports the step, "
                                       f"at least {QUOTE_MIN_WORDS} words>"}],
    "interpretation": "short interpretation, clearly separated from the facts",
    "not_available": ["what was asked for but is absent or unknown in the tool results, with the reason"]}, indent=1)
# Arms v1 (Arm 1, retrieval=False): the same template with a step that has no chunk_ids and no quote
SCHEMA_HINT_NO_RETRIEVAL = json.dumps({
    **json.loads(SCHEMA_HINT),
    "applicable_procedure": [{"text": "one procedure step", "chunk_ids": [], "quote": ""}]}, indent=1)


# ---- this run's tool results
class RunEvidence:
    """What the tools returned in one run (from the trace's 'tool' records, prefetch included)."""

    def __init__(self, trace: list):
        self.events: dict[str, dict] = {}      # get_event results, in order of first look-up
        self.zones: dict[str, dict] = {}       # get_zone_summary results
        self.not_found: list[str] = []         # get_event(event_id) answered "not found"
        self.event_ids: set[str] = set()       # every event_id returned by get_event / get_events
        self.chunk_ids: set[str] = set()       # every chunk_id returned by search_procedures
        self.chunk_texts: dict[str, list[str]] = {}  # chunk_id -> passage text(s) returned by search_procedures
        self.doc_ids: set[str] = set()         # v1.5: doc_id of every returned passage (field, and chunk_id prefix)
        self.search_called = False
        for t in trace:
            if t.get("kind") != "tool":
                continue
            name, args, out = t.get("name"), t.get("args") or {}, t.get("result")
            if name == "search_procedures":
                self.search_called = True
            if not isinstance(out, dict):
                continue
            if "error" in out:
                eid = args.get("event_id")
                if name == "get_event" and isinstance(eid, str) and _is_not_found(out["error"]) \
                        and eid not in self.not_found:
                    self.not_found.append(eid)
                continue
            if name == "get_event" and out.get("event_id"):
                self.events.setdefault(out["event_id"], out)
                self.event_ids.add(out["event_id"])
            elif name == "get_events":
                self.event_ids |= {e["event_id"] for e in out.get("events", []) if e.get("event_id")}
            elif name == "get_zone_summary" and out.get("zone"):
                self.zones.setdefault(out["zone"], out)
            elif name == "search_procedures":
                for r in out.get("results", []):
                    if isinstance(r, dict) and r.get("chunk_id"):
                        self.chunk_ids.add(r["chunk_id"])
                        self.doc_ids.add(r["chunk_id"].split("#")[0])
                        if isinstance(r.get("doc_id"), str) and r["doc_id"]:
                            self.doc_ids.add(r["doc_id"])
                        if isinstance(r.get("text"), str):
                            self.chunk_texts.setdefault(r["chunk_id"], []).append(r["text"])


def _is_not_found(err) -> bool:
    s = str(err).lower()
    return "not found" in s and not s.startswith("invalid request")


def named_ids(question: str) -> tuple[list[str], list[str]]:
    """Event IDs and zones named in the question, in order of first mention, without repeats."""
    return (list(dict.fromkeys(EVENT_ID_RE.findall(question or ""))),
            list(dict.fromkeys(ZONE_RE.findall(question or ""))))


def code_sections(ev: RunEvidence) -> dict:
    return {
        "event_status_and_confidence": [EventEntry(**{
            **{k: v.get(k) for k in EVENT_ENTRY_FIELDS},
            "collision_type": stored_collision_type(v.get("collision_type"), v.get("collision_type_status"))}).model_dump()
            for v in ev.events.values()],
        "zone_summaries": [ZoneEntry(**{k: z.get(k) for k in ("zone", "n_events", "by_status", "by_collision_type")
                                        if z.get(k) is not None}).model_dump() for z in ev.zones.values()],
        "events_not_found": list(ev.not_found)}


# ---- parsing
def strip_think(text: str) -> str:
    text = text or ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "</think>" in text:  # reasoning without an opening tag (template opened it in the prompt)
        text = text.rsplit("</think>", 1)[1]
    return text.strip()


def split_think(text: str) -> tuple[str, str]:
    """v1.6: (the text up to and including the last '</think>', the text after it); ('', text) without '</think>'."""
    text = text or ""
    k = text.rfind("</think>")
    return (text[:k + len("</think>")], text[k + len("</think>"):]) if k >= 0 else ("", text)


def extract_json(text: str) -> str:
    t = strip_think(text)
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", t, flags=re.S)
    if m:
        return m.group(1)
    start = t.find("{")
    if start < 0:
        raise ValueError("no JSON object in the reply")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(t)):
        ch = t[i]
        if in_str:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return t[start:i + 1]
    raise ValueError("unterminated JSON object in the reply")


def load_raw(text: str) -> dict:
    """The first JSON object of the reply as a dict (ValueError if there is none)."""
    try:
        raw = json.loads(extract_json(text))
    except json.JSONDecodeError as e:
        raise ValueError(f"the reply is not valid JSON: {e}")
    if not isinstance(raw, dict):
        raise ValueError("the reply is not a JSON object")
    return raw


def schema_problems(raw: dict, retrieval: bool = True) -> list[str]:
    """Arms v1: retrieval=False checks against ModelReportNoRetrieval (steps may have empty chunk_ids and quote)."""
    model = ModelReport if retrieval else ModelReportNoRetrieval
    try:
        model.model_validate({k: raw[k] for k in MODEL_KEYS if k in raw})
        return []
    except ValidationError as e:
        return ["the JSON does not match the report schema: " + "; ".join(
            f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}" for err in e.errors()[:8])]


def parse_report(text: str) -> ModelReport:
    """Strict parse of the model-written sections (ValueError on any problem)."""
    raw = load_raw(text)
    probs = schema_problems(raw)
    if probs:
        raise ValueError(probs[0])
    return ModelReport.model_validate({k: raw[k] for k in MODEL_KEYS if k in raw})


# ---- validation (on the raw dict, defensive about its shape)
def _items(raw: dict, key: str) -> list[dict]:
    v = raw.get(key)
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []


def _strs(v) -> list[str]:
    return [x for x in v if isinstance(x, str)] if isinstance(v, list) else []


def _text(x) -> str:
    return x if isinstance(x, str) else ""


def qualified_type(entry: dict) -> str:
    """'<type> (not confirmed: <reason>)' for an event entry whose collision_type_status is 'not_confirmed (<reason>)'."""
    shown = qualified_collision_type(entry["collision_type"], entry.get("collision_type_status"))
    return shown if shown != entry["collision_type"] else f"{entry['collision_type']} (not confirmed: unknown reason)"


def normalise_quote(s: str) -> str:
    """For the quote check: curly and other quote characters made straight, case folded, whitespace runs collapsed."""
    return " ".join(s.translate(_QUOTE_CHARS).casefold().split())


def without_list_markers(s: str) -> str:
    """v1.8 F3: the text with list markers removed (a marker at the start of a line, and a marker after . ! ? : ;
    inside a line; LIST_BULLETS or '1.'/'1)'), lines joined with one space."""
    lines = [LINE_MARKER_RE.sub("", ln.strip()) for ln in (s or "").splitlines()]
    return INLINE_MARKER_RE.sub(" ", " ".join(x for x in lines if x))


def quote_norm(s: str, flags: Optional[dict] = None) -> str:
    """The normalisation used to compare a quote with a passage: normalise_quote, after without_list_markers when F3
    is on (the same function is applied to the quote and to the passage)."""
    return normalise_quote(without_list_markers(s) if (flags or {}).get(F3) else (s or ""))


def text_units(text: str) -> list[str]:
    """v1.8 F1: the complete units of a passage: split at line breaks, at list markers (start of a line, or after
    . ! ? : ; inside a line) and after a sentence end (. ! ?) followed by white space; the markers are dropped."""
    out = []
    for line in (text or "").splitlines():
        line = LINE_MARKER_RE.sub("", line.strip())
        for piece in INLINE_MARKER_RE.split(line):
            out += [u.strip() for u in UNIT_END_RE.split(piece) if u.strip()]
    return out


def _strip_end(s: str) -> str:
    return s.rstrip(" .!?;:,")


def whole_unit(quote: str, passages: list[str], flags: Optional[dict] = None) -> bool:
    """v1.8 F1: the quote, after normalisation and without trailing . ! ? ; : , equals a complete unit (text_units) of
    one of the passages, compared the same way."""
    q = _strip_end(quote_norm(quote, flags))
    return bool(q) and any(q == _strip_end(quote_norm(u, flags)) for t in passages for u in text_units(t))


def reattribute_chunks(raw: dict, ev: "RunEvidence", flags: Optional[dict] = None,
                       question_id: Optional[str] = None) -> list[dict]:
    """v1.8 F2: for every step whose cited chunk_ids were all returned by search_procedures in this run and whose
    quote is in none of the cited passages: if the quote is found (quote_norm) in exactly one other passage returned in
    this run, chunk_ids becomes [that chunk_id]. Changes raw in place; returns one record {question_id, step_index,
    old_chunk_ids, new_chunk_id} per change. Nothing changes when F2 is off."""
    if not (flags or {}).get(F2):
        return []
    out = []
    for i, p in enumerate(_items(raw, "applicable_procedure")):
        cited = _strs(p.get("chunk_ids"))
        q = quote_norm(_text(p.get("quote")), flags)
        if not q or not cited or not all(c in ev.chunk_ids for c in cited):
            continue
        if any(q in quote_norm(t, flags) for c in cited for t in ev.chunk_texts.get(c, [])):
            continue
        others = [c for c, texts in ev.chunk_texts.items() if c not in cited
                  and any(q in quote_norm(t, flags) for t in texts)]
        if len(others) == 1:
            p["chunk_ids"] = [others[0]]
            out.append({"question_id": question_id, "step_index": i, "old_chunk_ids": cited,
                        "new_chunk_id": others[0]})
    return out


def rollover_claim(text: str) -> Optional[str]:
    """v1.8 rule 9: the first phrase of text that states a rollover did or did not happen (ROLL_CLAIM_RES), after
    the allowed phrases (ROLL_ALLOWED_RES) are cut out; None if there is none."""
    t = text or ""
    for r in ROLL_ALLOWED_RES:
        t = r.sub(" | ", t)
    return next((m.group(0) for r in ROLL_CLAIM_RES for m in [r.search(t)] if m), None)


def content_words(s: str) -> set[str]:
    """Rule 8: the distinct lower-case words of 3+ letters that are not stop words."""
    return {w for w in CONTENT_WORD_RE.findall((s or "").lower()) if w not in STOP_WORDS}


def overlap_share(step: str, quote: str) -> Optional[float]:
    """The share of the step's content words that also appear in the quote (None if the step has none)."""
    sw = content_words(step)
    return len(sw & content_words(quote)) / len(sw) if sw else None


SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")
LIST_MARK_RE = re.compile(r"^(?:[-•*]|\d+[.)])\s+")


def joined_lines(text: str) -> list[str]:
    """v1.5: the passage's lines (stripped, empty lines skipped), where every line that does not end with '.', '!' or
    '?' is joined with one space to the next line."""
    out, cur = [], ""
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        cur = f"{cur} {line}" if cur else line
        if cur.endswith((".", "!", "?")):
            out.append(cur)
            cur = ""
    if cur:
        out.append(cur)
    return out


def passage_sentences(text: str) -> list[str]:
    """Quote repair: the sentences of a passage. v1.5: lines are first joined (joined_lines). Each joined line loses a
    leading list marker ('- ', '• ', '* ', '1. ', '1) ') and is split after '.', '!' or '?' followed by white space
    (v1.4); empty pieces are dropped."""
    out = []
    for line in joined_lines(text):
        line = LIST_MARK_RE.sub("", line)
        out += [s.strip() for s in SENTENCE_END_RE.split(line) if s.strip()]
    return out


def _rule8_rejects(p: dict, ev: RunEvidence) -> bool:
    """Rule 8's condition for one step: it cites a passage returned in this run, has a quote, and less than
    OVERLAP_MIN of its content words are in the quote."""
    if not any(cid in ev.chunk_ids for cid in _strs(p.get("chunk_ids"))) or not _text(p.get("quote")).strip():
        return False
    share = overlap_share(_text(p.get("text")), _text(p.get("quote")))
    return share is not None and share < OVERLAP_MIN


def best_sentence(step: str, chunk_ids: list[str], ev: RunEvidence) -> Optional[tuple[str, str, float]]:
    """(sentence, chunk_id, overlap) with the highest overlap_share with the step among the sentences of the given
    passages (only passages returned by search_procedures in this run) that have >= QUOTE_MIN_WORDS words and appear
    in their passage; the first one wins a tie. None if there is no such sentence."""
    best = None
    for cid in dict.fromkeys(chunk_ids):
        for passage in ev.chunk_texts.get(cid, []):
            norm_passage = normalise_quote(passage)
            for s in passage_sentences(passage):
                norm = normalise_quote(s)
                if len(norm.split()) < QUOTE_MIN_WORDS or norm not in norm_passage:
                    continue
                share = overlap_share(step, s)
                if share is not None and (best is None or share > best[2]):
                    best = (s, cid, share)
    return best


def repair_quotes(raw: dict, ev: RunEvidence, question_id: Optional[str] = None) -> list[dict]:
    """v1.4: replace the quote of every step that rule 8 would reject by the best sentence of the passages the step
    cites (best_sentence), if that sentence's overlap is >= OVERLAP_MIN. Changes raw in place; returns one record
    {question_id, step, old_quote, new_quote, chunk_id, overlap} per repaired step."""
    repairs = []
    for p in _items(raw, "applicable_procedure"):
        if not _rule8_rejects(p, ev):
            continue
        step = _text(p.get("text"))
        cited = [cid for cid in _strs(p.get("chunk_ids")) if cid in ev.chunk_ids]
        found = best_sentence(step, cited, ev)
        if found and found[2] >= OVERLAP_MIN:
            repairs.append({"question_id": question_id, "step": step, "old_quote": _text(p.get("quote")),
                            "new_quote": found[0], "chunk_id": found[1], "overlap": found[2]})
            p["quote"] = found[0]
    return repairs


def select_quotes(raw: dict, ev: RunEvidence, flags: Optional[dict] = None,
                  question_id: Optional[str] = None) -> list[dict]:
    """v1.9 G1 (code quote selection). For every step that cites at least one passage returned by search_procedures in
    this run: a backslash before a quote character is removed from its quote (record kind "backslash_removed"); then,
    if the quote (quote_norm, i.e. with F3 when F3 is on) is in none of the cited returned passages, the passages are
    split into units (text_units) and the unit with the highest overlap_share with the step text wins (the first on a
    tie). If its overlap is >= OVERLAP_MIN and it has >= QUOTE_MIN_WORDS words, or F1 is on and it is a whole unit
    (whole_unit), the quote becomes that unit's exact text (record kind "unit_selected"); otherwise nothing changes and
    rule 7 reports the step. A unit is used only if it is a substring of its passage, so no text that is not in the
    passage is ever written. Changes raw in place; returns the records. Nothing happens when G1 is off."""
    flags = flags or {}
    if not flags.get(G1):
        return []
    out = []
    for i, p in enumerate(_items(raw, "applicable_procedure")):
        cited = [c for c in dict.fromkeys(_strs(p.get("chunk_ids"))) if c in ev.chunk_ids]
        if not cited:
            continue
        old = _text(p.get("quote"))
        quote = BACKSLASH_QUOTE_RE.sub(r"\1", old)
        if quote != old:
            p["quote"] = quote
            out.append({"question_id": question_id, "step_index": i, "kind": "backslash_removed", "old_quote": old,
                        "new_quote": quote, "overlap": None, "chunk_id": None})
        passages = [(c, t) for c in cited for t in ev.chunk_texts.get(c, [])]
        q = quote_norm(quote, flags)
        if q and any(q in quote_norm(t, flags) for _, t in passages):
            continue
        step = _text(p.get("text"))
        best = None
        for c, t in passages:
            for u in text_units(t):
                if u not in t:
                    continue
                share = overlap_share(step, u)
                if share is not None and (best is None or share > best[2]):
                    best = (u, c, share, t)
        if best is None or best[2] < OVERLAP_MIN:
            continue
        unit, cid, share, passage = best
        long_enough = len(normalise_quote(unit).split()) >= QUOTE_MIN_WORDS
        if not (long_enough or (flags.get(F1) and whole_unit(unit, [passage], flags))):
            continue
        p["quote"] = unit
        out.append({"question_id": question_id, "step_index": i, "kind": "unit_selected", "old_quote": old,
                    "new_quote": unit, "overlap": share, "chunk_id": cid})
    return out


def _loop_field(text: str, pos: int) -> Optional[str]:
    """v1.10 H3: the JSON field the text at pos is inside: the nearest preceding model section key and the nearest
    preceding key of any name ("<section>" or "<section>[].<key>"); None if no key precedes pos."""
    keys = [(m.start(), m.group(1)) for m in LOOP_KEY_RE.finditer(text, 0, pos)]
    if not keys:
        return None
    inner = keys[-1][1]
    section = next((k for _, k in reversed(keys) if k in MODEL_KEYS), None)
    if section is None or section == inner:
        return inner
    return f"{section}[].{inner}"


def loop_diagnosis(content: str) -> dict:
    """v1.10 H3 (measurement only): does one sentence appear LOOP_MIN_COUNT or more times in the reply?
    {"loop_detected", "sentence", "count", "field", "fields", "end_field", "n_sentences"} (sentence/count/field None
    without a loop; end_field: the field the reply's last character is inside)."""
    text = content or ""
    seen: dict[str, list[int]] = {}
    for m in LOOP_SENTENCE_RE.finditer(text):
        sent = " ".join(m.group(0).split())
        if len(sent.split()) >= LOOP_MIN_WORDS:
            seen.setdefault(sent, []).append(m.start())
    out = {"loop_detected": False, "sentence": None, "count": None, "field": None, "fields": {},
           "end_field": _loop_field(text, len(text)), "n_sentences": sum(len(v) for v in seen.values())}
    if not seen:
        return out
    best = max(seen, key=lambda k: len(seen[k]))  # max keeps the first of equal counts (insertion order)
    if len(seen[best]) < LOOP_MIN_COUNT:
        return out
    fields: dict = {}
    for pos in seen[best]:
        f = _loop_field(text, pos)
        fields[str(f)] = fields.get(str(f), 0) + 1
    return {**out, "loop_detected": True, "sentence": best, "count": len(seen[best]),
            "field": _loop_field(text, seen[best][-1]), "fields": fields}


def without_returned_ids(text: str, ev: RunEvidence) -> str:
    """v1.5: the text with every chunk_id and doc_id returned by search_procedures in this run replaced by a space
    (longest first, case-insensitive, not inside a longer word or ID), so their digits are not read as numbers."""
    for i in sorted(ev.chunk_ids | ev.doc_ids, key=len, reverse=True):
        text = re.sub(r"(?<![\w-])" + re.escape(i) + r"(?![\w-])", " ", text, flags=re.I)
    return text


def retry_steps(text: str) -> Optional[list[dict]]:
    """v1.5: the steps of a retry reply that is a single step object or a list of step objects instead of a full
    report (a step object: a JSON object with none of the report keys and at least one of STEP_KEYS); None for any
    other reply. The first JSON value of the reply is read (think text and a code fence removed first)."""
    t = strip_think(text)
    m = re.search(r"```(?:json)?\s*(.*?)\s*```", t, flags=re.S)
    if m:
        t = m.group(1)
    starts = [i for i in (t.find("["), t.find("{")) if i >= 0]
    if not starts:
        return None
    try:
        val, _ = json.JSONDecoder().raw_decode(t, min(starts))
    except json.JSONDecodeError:
        return None
    if isinstance(val, dict):
        val = [val]
    is_step = lambda x: (isinstance(x, dict) and not any(k in x for k in MODEL_KEYS + CODE_KEYS)  # noqa: E731
                         and any(k in x for k in STEP_KEYS))
    return copy.deepcopy(val) if isinstance(val, list) and val and all(is_step(x) for x in val) else None


def fill_event_ids(raw: dict, ev: RunEvidence, question_id: Optional[str] = None) -> list[dict]:
    """v1.5: when exactly one event was returned in this run, every observed fact whose event_ids is missing or an
    empty list gets that event_id. Changes raw in place; returns one record {question_id, fact, event_id} per fill."""
    facts = raw.get("observed_facts")
    if len(ev.event_ids) != 1 or not isinstance(facts, list):
        return []
    (eid,) = ev.event_ids
    out = []
    for i, f in enumerate(facts):
        if isinstance(f, dict) and f.get("event_ids", []) == []:
            f["event_ids"] = [eid]
            out.append({"question_id": question_id, "fact": i, "event_id": eid})
    return out


def _mentions(text: str, phrase: str) -> bool:
    return bool(re.search(r"(?<![\w-])" + re.escape(phrase) + r"(?![\w-])", text, re.I))


def validate_report(raw: dict, question: str, ev: RunEvidence, flags: Optional[dict] = None,
                    notes: Optional[dict] = None, retrieval: bool = True) -> list[str]:
    """Rules 1-9 (rule 9 and the F1/F3 parts of rule 7 only with their flags on; flags None = v1.7 validator).
    notes (optional dict) receives 'short_whole_unit_quotes': the step indexes whose short quote F1 accepted.
    Arms v1: retrieval=False (Arm 1, no procedure library) skips the rules that need a search or a quote: 5 (no-entity
    question), 7 (evidence quote) and 8 (step-quote overlap); every other rule is unchanged (rule 1 still rejects a
    cited chunk_id that no search returned)."""
    flags = flags or {}
    problems = []
    accepted_short = []
    facts, steps = _items(raw, "observed_facts"), _items(raw, "applicable_procedure")
    not_avail = _strs(raw.get("not_available"))
    interpretation = _text(raw.get("interpretation"))
    code = code_sections(ev)

    # 1 provenance
    for i, f in enumerate(facts):
        for eid in _strs(f.get("event_ids")):
            if eid in ev.not_found:
                problems.append(f"observed_facts[{i}] cites {eid} in event_ids, but get_event reported it as not "
                                f"found; name it in the text or in not_available instead")
            elif eid not in ev.event_ids:
                problems.append(f"observed_facts[{i}] cites event_id {eid}, which no tool returned in this run")
    for i, p in enumerate(steps):
        for cid in _strs(p.get("chunk_ids")):
            if cid not in ev.chunk_ids:
                problems.append(f"applicable_procedure[{i}] cites chunk_id {cid}, which search_procedures did not "
                                f"return in this run: remove this procedure step; no retrieved passage supports it")

    # 7 evidence quote: copied word for word from one of the step's cited passages (this run's search results)
    for i, p in enumerate(steps if retrieval else []):  # arms v1: off without retrieval
        passages = [t for cid in _strs(p.get("chunk_ids")) for t in ev.chunk_texts.get(cid, [])]
        if not any(cid in ev.chunk_ids for cid in _strs(p.get("chunk_ids"))):
            continue  # rule 1 already says to remove this step
        quote = quote_norm(_text(p.get("quote")), flags)  # v1.8: = normalise_quote unless F3 is on
        found_in = [t for t in passages if quote and quote in quote_norm(t, flags)]
        if not found_in:  # missing quote included
            problems.append(f"applicable_procedure[{i}]: {QUOTE_NOT_FOUND}")
        elif len(quote.split()) < QUOTE_MIN_WORDS:
            if flags.get(F1) and whole_unit(_text(p.get("quote")), found_in, flags):  # v1.8 F1
                accepted_short.append(i)
            else:
                problems.append(f"applicable_procedure[{i}]: {QUOTE_TOO_SHORT}")

    # 8 step-quote overlap: the step's content words come from its quote (reported together with rule 7 problems,
    # so one retry can fix both)
    for i, p in enumerate(steps if retrieval else []):  # arms v1: off without retrieval
        if not any(cid in ev.chunk_ids for cid in _strs(p.get("chunk_ids"))) or not _text(p.get("quote")).strip():
            continue
        share = overlap_share(_text(p.get("text")), _text(p.get("quote")))
        if share is not None and share < OVERLAP_MIN:
            problems.append(f"applicable_procedure[{i}]: {OVERLAP_PROBLEM}")

    # 2 every ID named in the question has a code-filled entry
    q_events, q_zones = named_ids(question)
    have_events = {e["event_id"] for e in code["event_status_and_confidence"]} | set(code["events_not_found"])
    have_zones = {z["zone"] for z in code["zone_summaries"]}
    for eid in q_events:
        if eid not in have_events:
            problems.append(f"{eid} is named in the question but was not looked up (no get_event result)")
    for z in q_zones:
        if z not in have_zones:
            problems.append(f"{z} is named in the question but was not looked up (no get_zone_summary result)")

    # 3 an unconfirmed collision type is stated with "not confirmed" (each observed fact, and the interpretation)
    entries = code["event_status_and_confidence"]
    texts = [(f"observed_facts[{i}]", _text(f.get("text")), set(_strs(f.get("event_ids"))))
             for i, f in enumerate(facts)] + [("interpretation", interpretation, set())]
    for label, text, cited in texts:
        for e in entries:
            if e["collision_type_status"] == "observed" or not e.get("collision_type"):
                continue
            about = e["event_id"] in cited or e["event_id"] in text or (len(entries) == 1 and not cited)
            if about and _mentions(text, e["collision_type"]) and not NOT_CONFIRMED_RE.search(text):
                problems.append(f"{label} states collision type {e['collision_type']!r} for "
                                f"{e['event_id']}, whose collision_type_status is {e['collision_type_status']!r}: "
                                f"keep the collision type and write it as {qualified_type(e)!r}")

    # 6 no clock time or date (the stored times are seconds from the start of the clip); v1.5: digits of a doc_id or
    # chunk_id returned in this run are not read
    for label, text, _ in texts:
        text = without_returned_ids(text, ev)
        hit = next((m.group(0) for r in DATE_TIME_RES for m in [r.search(text)] if m), None)
        if hit:
            problems.append(f"{label} contains a clock time or date claim ({hit!r}): {DATE_TIME_PROBLEM}")

    # 4 not empty
    if not interpretation.strip():
        problems.append("interpretation is empty")
    if not (facts or steps or not_avail):
        problems.append("the report is empty: observed_facts, applicable_procedure and not_available have no items")

    # 5 a question with no event or zone is answered from the procedure library (arms v1: off without retrieval)
    if retrieval and not q_events and not q_zones:
        if not ev.search_called:
            problems.append(SEARCH_NOT_CALLED)
        has_step = any(_strs(p.get("chunk_ids")) for p in steps)
        if not has_step and not any(PROCEDURE_NA_RE.search(x) for x in not_avail):
            problems.append("the question names no event or zone: give at least one procedure step with a chunk_id, "
                            "or say in not_available that no applicable procedure was found")

    # 9 (v1.8, F5) no rollover claim for a named event whose stored rollover is not_predicted
    if flags.get(F5):
        no_roll = [e for e in q_events if e in ev.events
                   and (ev.events[e].get("rollover") is None
                        or str(ev.events[e].get("rollover")).startswith("not_predicted"))]
        if no_roll:
            for label, text, _ in texts:
                hit = rollover_claim(text)
                if hit:
                    problems.append(f"{label} states whether a rollover happened ({hit.strip()!r}), but the stored "
                                    f"rollover of {', '.join(no_roll)} is not_predicted: {ROLLOVER_PROBLEM}")
    if notes is not None:
        notes["short_whole_unit_quotes"] = accepted_short
    return problems


def _filled(v) -> bool:
    return bool(v.strip()) if isinstance(v, str) else bool(v)


def _problem_keys(problems: list[str]) -> set[str]:
    """The model-written keys that problems are about: the key a problem starts with (its label, e.g.
    'applicable_procedure[0]: ...', 'interpretation is empty'); for a problem without such a label (schema, whole
    report, no-entity rule), every key it names."""
    keys = set()
    for p in problems:
        lead = [k for k in MODEL_KEYS if p.startswith(k)]
        keys |= set(lead) if lead else {k for k in MODEL_KEYS if k in p}
    return keys


def assemble(text: str, question: str, ev: RunEvidence, previous: Optional[tuple[Optional[dict], list[str]]] = None,
             question_id: Optional[str] = None, flags: Optional[dict] = None, retrieval: bool = True
             ) -> tuple[Optional[dict], list[str], list[str], list[str], list[dict], dict]:
    """Parse the model's reply, add the code-filled sections, fill event_ids (v1.5), repair quotes (v1.4), validate.
    previous: (the previous attempt's report, its problems) for a retry. A model-written key that this reply leaves
    out or empty takes the previous value if that value was filled and no previous problem was about that key.
    v1.5: on a retry, a reply that is only a step object or a list of step objects (retry_steps) is taken as
    applicable_procedure and merged in the same way.
    Returns (report or None, problems, ignored code-filled keys the model wrote, keys kept from the previous attempt,
    quote repair records (repair_quotes; question_id is copied into them), code changes {"retry_steps_only": bool,
    "code_filled_event_ids": fill_event_ids records}).
    v1.8: flags (graph.FLAGS; None = all off): F2 re-attributes chunks (reattribute_chunks) before the quote repair;
    validation uses the flags. changes also has "chunk_reattribution" (F2 records) and "short_whole_unit_quotes" (the
    step indexes whose short quote F1 accepted).
    The report is returned even when it has problems (the graph decides what to do with it); it is None only when no
    JSON object could be read.
    Arms v1: retrieval=False (Arm 1) uses the no-retrieval schema (ModelReportNoRetrieval) and validator
    (validate_report(retrieval=False)); the default True is unchanged."""
    changes = {"retry_steps_only": False, "code_filled_event_ids": [], "chunk_reattribution": [],
               "short_whole_unit_quotes": [], "quote_selection": []}
    steps = retry_steps(text) if previous is not None else None
    if steps is not None:
        raw = {"applicable_procedure": steps}
        changes["retry_steps_only"] = True
    else:
        try:
            raw = load_raw(text)
        except ValueError as e:
            return None, [str(e)], [], [], [], changes
    ignored = [k for k in CODE_KEYS if k in raw]
    kept = []
    prev_report, prev_problems = previous or (None, [])
    if prev_report:
        named = _problem_keys(prev_problems)
        for k in MODEL_KEYS:
            if not _filled(raw.get(k)) and _filled(prev_report.get(k)) and k not in named:
                raw[k] = copy.deepcopy(prev_report[k])
                kept.append(k)
    changes["code_filled_event_ids"] = fill_event_ids(raw, ev, question_id)
    changes["chunk_reattribution"] = reattribute_chunks(raw, ev, flags, question_id)  # v1.8 F2 (off: [])
    changes["quote_selection"] = select_quotes(raw, ev, flags, question_id)  # v1.9 G1 (off: [])
    repairs = repair_quotes(raw, ev, question_id)
    notes = {}
    problems = schema_problems(raw, retrieval) + validate_report(raw, question, ev, flags, notes, retrieval)
    changes["short_whole_unit_quotes"] = notes.get("short_whole_unit_quotes", [])
    model = {k: raw[k] for k in MODEL_KEYS if k in raw}
    if not schema_problems(raw, retrieval):
        model = (ModelReport if retrieval else ModelReportNoRetrieval).model_validate(model).model_dump()
    return {**model, **code_sections(ev)}, problems, ignored, kept, repairs, changes

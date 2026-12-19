"""Assistant tools (Week 12 P10): thin, read-only wrappers around the event-service HTTP API.

  get_events(zone, status, collision_type, limit)  GET /events            -> total + compact event views
  get_event(event_id)                              GET /events/{id}       -> one event view
  get_zone_summary(zone)                           GET /zones/{z}/summary -> the stored counts
  search_procedures(query, k)                      GET /procedures/search -> top-k procedure chunks (cite chunk_id);
                                                   v1.3: k is raised to at least MIN_SEARCH_K = 3 (search_k)
Design B2 (LLM_BUILD_CHOICE.txt / LLM_EXPLORATORY_AMENDMENT_3.txt): no arithmetic tool (numbers come from the
tools); explicit values instead of null in the tool OUTPUT only (the stored data is unchanged):
  rollover null                  -> "not_predicted (the system does not detect rollovers)"
  evidence.type_fallback_reason  -> collision_type_status "not_confirmed (<reason>)", or "observed" when null
  collision_type (v1.1, presentation only) -> "<type> (not confirmed: <reason>)" when not observed, e.g.
                                    "rear-end (not confirmed: too few frames)"; unchanged when observed. The stored
                                    value is recovered with stored_collision_type (the code-filled report sections and
                                    the database keep the plain type in its own field).
Design B returns the same fields with the stored nulls and without collision_type_status.
Arms v1 Arm 3 (results/assistant/arms_rule_v1_arm3.txt): make_tools(search_mode=...). "hybrid" (the default) sends the
search request exactly as before (no mode parameter); "fts" adds mode=fts to every /procedures/search request (the
full-text search alone; same result fields). v1.12 Arm 3b: "fts_or" adds mode=fts_or (keyword search in OR mode).
Numeric fields of an event view (FIELD_MEANINGS, also stated in the get_event / get_events descriptions):
  accident_time_s  seconds from the start of the clip
  time_window      [start, end] in seconds from the start of the clip
  confidence       the time detector's confidence, from 0 to 1 (how clear its peak is; not a probability of an accident)
  location_xy      [x, y] in normalised image coordinates (0 to 1)
"""
import copy
import re
from typing import Optional

import httpx
from langchain_core.tools import tool

ROLLOVER_NULL = "not_predicted (the system does not detect rollovers)"
DEFAULT_API = "http://localhost:8000"
MIN_SEARCH_K, DEFAULT_SEARCH_K, MAX_SEARCH_K = 3, 5, 10
SEARCH_MODES = ("hybrid", "fts", "fts_or")  # arms v1 Arm 3, v1.12 Arm 3b (as event_service.procedures.SEARCH_MODES)


FIELD_MEANINGS = ("Units: accident_time_s = seconds from the start of the clip; time_window = [start, end] in seconds "
                  "from the start of the clip; confidence = the time detector's confidence, from 0 to 1 (how clear its "
                  "peak is, not a probability of an accident); location_xy = [x, y] in normalised image coordinates "
                  "(0 to 1).")


def search_k(k) -> int:
    """The k that search_procedures uses for a requested k: default 5, at least MIN_SEARCH_K (v1.3), at most 10."""
    return max(MIN_SEARCH_K, min(int(k or DEFAULT_SEARCH_K), MAX_SEARCH_K))


def collision_type_status(evidence: dict) -> str:
    reason = (evidence or {}).get("type_fallback_reason")
    return f"not_confirmed ({reason})" if reason else "observed"


_NOT_CONFIRMED = re.compile(r"not_confirmed \((.*)\)")


def qualified_collision_type(collision_type: Optional[str], status: Optional[str]) -> Optional[str]:
    """'<type> (not confirmed: <reason>)' when status is 'not_confirmed (<reason>)'; the type unchanged otherwise."""
    m = _NOT_CONFIRMED.fullmatch(status or "")
    return f"{collision_type} (not confirmed: {m.group(1)})" if m and collision_type else collision_type


def stored_collision_type(shown: Optional[str], status: Optional[str]) -> Optional[str]:
    """The inverse of qualified_collision_type: the plain stored type from the value shown to the model."""
    m = _NOT_CONFIRMED.fullmatch(status or "")
    suffix = f" (not confirmed: {m.group(1)})" if m else None
    return shown[: -len(suffix)] if suffix and shown and shown.endswith(suffix) else shown


def event_view(e: dict, design: str = "B2") -> dict:
    """What the model sees of one stored event (field units: FIELD_MEANINGS)."""
    v = copy.deepcopy(e)
    ev = v.get("evidence") or {}
    view = {k: v.get(k) for k in ("event_id", "status", "collision_type", "camera_id", "zone", "accident_time_s",
                                  "time_window", "location_xy", "confidence", "rollover", "source")}
    view["evidence"] = {k: ev.get(k) for k in ("clip_id", "frames", "time_source", "type_fallback_reason") if k in ev}
    if design == "B2":
        if view["rollover"] is None:
            view["rollover"] = ROLLOVER_NULL
        view["collision_type_status"] = collision_type_status(ev)
        view["collision_type"] = qualified_collision_type(view["collision_type"], view["collision_type_status"])
    return view


class EventServiceClient:
    def __init__(self, api: str = DEFAULT_API, timeout: float = 60.0):
        self.api = api.rstrip("/")
        self.http = httpx.Client(timeout=timeout)

    def get(self, path: str, **params):
        r = self.http.get(self.api + path, params={k: v for k, v in params.items() if v is not None})
        if r.status_code == 404:
            return None, r.json().get("detail")
        if r.status_code == 422:
            return None, f"invalid request: {r.json().get('detail')}"
        r.raise_for_status()
        return r.json(), None


def make_tools(client: EventServiceClient, design: str = "B2", search_mode: str = "hybrid"):
    if design not in ("B", "B2"):
        raise ValueError("design must be B or B2")
    if search_mode not in SEARCH_MODES:
        raise ValueError(f"search_mode must be one of {SEARCH_MODES}")
    mode_param = {} if search_mode == "hybrid" else {"mode": search_mode}  # arms v1 Arm 3: default request unchanged

    @tool
    def get_events(zone: Optional[str] = None, status: Optional[str] = None, collision_type: Optional[str] = None,
                   limit: int = 20) -> dict:
        """List stored traffic incident events, optionally filtered by zone (zone_A .. zone_E), status (unverified,
        confirmed, dismissed) and collision_type (head-on, rear-end, t-bone, sideswipe, single). Returns the total
        number of matching events and up to `limit` events (at most 50)."""
        data, err = client.get("/events", zone=zone, status=status, collision_type=collision_type,
                               limit=max(1, min(int(limit or 20), 50)))
        if err:
            return {"error": err}
        return {"total": data["total"], "returned": len(data["events"]),
                "events": [event_view(e, design) for e in data["events"]]}

    @tool
    def get_event(event_id: str) -> dict:
        """Look up one stored traffic incident event by its event_id ("evt_" followed by six digits) and return its fields:
        status, collision_type, zone, camera_id, accident_time_s, time_window, location_xy, confidence, rollover and
        evidence."""
        data, err = client.get(f"/events/{event_id}")
        if err:
            return {"error": err}
        return event_view(data, design)

    @tool
    def get_zone_summary(zone: str) -> dict:
        """Return the stored totals for one zone (zone_A .. zone_E): the number of events, the counts by status and
        the counts by collision type."""
        data, err = client.get(f"/zones/{zone}/summary")
        if err:
            return {"error": err}
        return data

    @tool
    def search_procedures(query: str, k: int = 5) -> dict:
        """Search the traffic incident management procedure library (FHWA, MUTCD and other guidance) and return the
        k most relevant passages (at least 3), each with its chunk_id, doc_id, section and pages. Cite the chunk_id
        of every passage you use."""
        data, err = client.get("/procedures/search", q=query, k=search_k(k), **mode_param)
        if err:
            return {"error": err}
        return {"query": query, "results": [{kk: r[kk] for kk in ("chunk_id", "doc_id", "section_path",
                                                                   "page_start", "page_end", "text")}
                                             for r in data["results"]]}

    for t in (get_events, get_event):  # both return event views: state the unit and meaning of each numeric field
        t.description = t.description.rstrip() + " " + FIELD_MEANINGS
    return [get_events, get_event, get_zone_summary, search_procedures]

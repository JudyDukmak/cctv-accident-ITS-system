"""Accident event service: HTTP API (FastAPI) over the events stored in PostgreSQL.

Endpoints
  GET   /health                          {"api": "ok", "database": "ok", "events": <count>}
  POST  /events                          ingest: body = an Event without event_id (status unverified or omitted);
                                         the server assigns the next id (evt_000401, ...); 201 + the stored Event;
                                         422 for invalid input
  GET   /events                          filters zone, camera_id, status, collision_type, time_from_s, time_to_s
                                         (on accident_time_s, inclusive); limit (default 50, max 500), offset;
                                         -> {"total", "limit", "offset", "events": [Event, ...]} ordered by event_id
  GET   /events/{event_id}               -> Event; 404 if missing
  GET   /zones/{zone}/summary            -> number of events, counts by collision_type and by status; 404 for a zone
                                         that is not in the camera registry (zone_A..zone_E)
  PATCH /events/{event_id}/status        body {"new_status", "changed_by", "note"?} -> change_status(); returns the
                                         updated Event; 404 missing, 422 invalid status, 409 forbidden transition
  GET   /events/{event_id}/status-history -> the changes of one event, oldest first; 404 if missing
  GET   /procedures/search?q=...&k=5     Week 12 P9: hybrid search of the TIM procedure library (procedures.py:
                                         full-text top 20 + vector top 20 -> RRF k=60 -> reranker -> top k, k 1..20);
                                         -> {"query", "k", "results": [ProcedureHit, ...]}; 503 if the table is missing
                                         arms v1 Arm 3: &mode=hybrid (default, the search above) or
                                         &mode=fts (the full-text search alone, top k; same response shape)
                                         v1.12 Arm 3b: &mode=fts_or (keyword search, lexemes joined with OR)
  GET   /procedures/chunks/{chunk_id}    one procedure chunk (chunk_id URL-encoded: '#' -> %23); 404 if missing

Every event in a response is built by row_to_event (the Week 1 Event schema); other responses are Pydantic models.
One database session per request (get_session dependency); only PATCH and POST commit (the procedure endpoints are
read-only).

Start (from the repo root):
  .venv-event-service\\Scripts\\python.exe -m uvicorn src.event_service.api:app --port 8000
  then open http://localhost:8000/docs
"""
from datetime import datetime
from typing import Iterator, Literal, Optional

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import and_, func, select, text
from sqlalchemy.orm import Session

from .camera_registry import ZONES
from .database import (COLLISION_TYPES, STATUSES, EventNotFoundError, ForbiddenTransitionError, InvalidStatusError,
                       change_status, event_status_changes, event_to_row, events, row_to_event, session_factory)
from .event_schema import CollisionType, Event
from .procedures import procedure_chunks, search_procedures

Status = Literal["unverified", "confirmed", "dismissed"]

app = FastAPI(title="Accident event service",
              description="Collision events from the CCTV accident cascade (replay of the 400 frozen real test "
                          "clips; fictional cameras and zones).",
              version="0.1.0")


def get_session() -> Iterator[Session]:
    """One session per request; anything not committed by the endpoint is rolled back when it closes."""
    s = session_factory()()
    try:
        yield s
    finally:
        s.close()


# ---- response / request models
class Health(BaseModel):
    api: str
    database: str
    events: Optional[int]


class EventList(BaseModel):
    total: int
    limit: int
    offset: int
    events: list[Event]


class ZoneSummary(BaseModel):
    zone: str
    n_events: int
    by_collision_type: dict[str, int]
    by_status: dict[str, int]


class EventCreate(Event):
    """POST /events body: an Event without event_id (assigned by the server); all Week 1 validators are inherited.
    A new event is always unverified."""
    event_id: None = Field(default=None, exclude=True, description="assigned by the server; do not send")
    status: Literal["unverified"] = "unverified"


class StatusChangeRequest(BaseModel):
    new_status: Status
    changed_by: str = Field(min_length=1)
    note: Optional[str] = None


class StatusChange(BaseModel):
    id: int
    event_id: str
    old_status: Status
    new_status: Status
    changed_by: str
    changed_at: datetime
    note: Optional[str] = None


def _get_event_row(s: Session, event_id: str):
    row = s.execute(select(events).where(events.c.event_id == event_id)).first()
    if row is None:
        raise HTTPException(status_code=404, detail=f"event {event_id} not found")
    return row


# ---- endpoints
@app.get("/health", response_model=Health)
def health(s: Session = Depends(get_session)):
    try:
        n = s.execute(select(func.count()).select_from(events)).scalar_one()
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=503, detail={"api": "ok", "database": f"error: {type(e).__name__}",
                                                     "events": None})
    return Health(api="ok", database="ok", events=n)


@app.get("/events", response_model=EventList)
def list_events(zone: Optional[str] = None, camera_id: Optional[str] = None, status: Optional[Status] = None,
                collision_type: Optional[CollisionType] = None,
                time_from_s: Optional[float] = Query(None, ge=0, description="accident_time_s >= this"),
                time_to_s: Optional[float] = Query(None, ge=0, description="accident_time_s <= this"),
                limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0),
                s: Session = Depends(get_session)):
    conds = []
    for col, v in (("zone", zone), ("camera_id", camera_id), ("status", status), ("collision_type", collision_type)):
        if v is not None:
            conds.append(events.c[col] == v)
    if time_from_s is not None:
        conds.append(events.c.accident_time_s >= time_from_s)
    if time_to_s is not None:
        conds.append(events.c.accident_time_s <= time_to_s)
    where = and_(*conds) if conds else text("TRUE")
    total = s.execute(select(func.count()).select_from(events).where(where)).scalar_one()
    rows = s.execute(select(events).where(where).order_by(events.c.event_id).limit(limit).offset(offset)).all()
    return EventList(total=total, limit=limit, offset=offset, events=[row_to_event(r) for r in rows])


ID_PATTERN = r"^evt_([0-9]+)$"
ID_LOCK = 11_000_401  # pg_advisory_xact_lock key: one id assignment at a time


@app.post("/events", response_model=Event, status_code=201)
def create_event(body: EventCreate, s: Session = Depends(get_session)):
    """Ingest one new event: the server assigns the next id (evt_000401, ...), validates the full Event with the
    Week 1 schema, inserts it through event_to_row and returns the stored Event (read back through row_to_event)."""
    s.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": ID_LOCK})
    last = s.execute(text("SELECT max((substring(event_id from :p))::bigint) FROM events WHERE event_id ~ :p"),
                     {"p": ID_PATTERN}).scalar_one()
    new_id = f"evt_{(last or 0) + 1:06d}"
    try:
        ev = Event.model_validate({**body.model_dump(exclude={"event_id"}), "event_id": new_id})
    except ValidationError as e:
        s.rollback()
        raise HTTPException(status_code=422, detail=e.errors(include_url=False, include_context=False))
    s.execute(events.insert().values(**event_to_row(ev)))
    s.commit()
    return row_to_event(_get_event_row(s, new_id))


@app.get("/events/{event_id}", response_model=Event)
def get_event(event_id: str, s: Session = Depends(get_session)):
    return row_to_event(_get_event_row(s, event_id))


@app.get("/zones/{zone}/summary", response_model=ZoneSummary)
def zone_summary(zone: str, s: Session = Depends(get_session)):
    if zone not in ZONES:
        raise HTTPException(status_code=404, detail=f"unknown zone {zone}; known zones: {', '.join(ZONES)}")
    by_type = dict.fromkeys(COLLISION_TYPES, 0)
    for k, n in s.execute(select(events.c.collision_type, func.count()).where(events.c.zone == zone)
                          .group_by(events.c.collision_type)).all():
        by_type[k] = n
    by_status = dict.fromkeys(STATUSES, 0)
    for k, n in s.execute(select(events.c.status, func.count()).where(events.c.zone == zone)
                          .group_by(events.c.status)).all():
        by_status[k] = n
    return ZoneSummary(zone=zone, n_events=sum(by_type.values()), by_collision_type=by_type, by_status=by_status)


@app.patch("/events/{event_id}/status", response_model=Event)
def patch_status(event_id: str, body: StatusChangeRequest, s: Session = Depends(get_session)):
    try:
        change_status(s.connection(), event_id, body.new_status, body.changed_by, body.note)
    except EventNotFoundError as e:
        s.rollback()
        raise HTTPException(status_code=404, detail=str(e))
    except InvalidStatusError as e:
        s.rollback()
        raise HTTPException(status_code=422, detail=str(e))
    except ForbiddenTransitionError as e:
        s.rollback()
        raise HTTPException(status_code=409, detail=str(e))
    s.commit()
    return row_to_event(_get_event_row(s, event_id))


@app.get("/events/{event_id}/status-history", response_model=list[StatusChange])
def status_history(event_id: str, s: Session = Depends(get_session)):
    _get_event_row(s, event_id)
    rows = s.execute(select(event_status_changes).where(event_status_changes.c.event_id == event_id)
                     .order_by(event_status_changes.c.changed_at, event_status_changes.c.id)).all()
    return [StatusChange.model_validate(dict(r._mapping)) for r in rows]


# ---- Week 12 P9: procedure library (read-only)
class ProcedureHit(BaseModel):
    chunk_id: str
    doc_id: str
    section_path: Optional[str] = None
    page_start: int
    page_end: int
    timeline_stage: Optional[str] = None
    score: float
    rrf_score: float
    fts_rank: Optional[int] = None
    vec_rank: Optional[int] = None
    text: str


class ProcedureSearch(BaseModel):
    query: str
    k: int
    results: list[ProcedureHit]


class ProcedureChunk(BaseModel):
    chunk_id: str
    doc_id: str
    section_path: Optional[str] = None
    page_start: int
    page_end: int
    timeline_stage: Optional[str] = None
    n_tokens: int
    corpus_version: str
    sha256: str
    text: str


def _procedures_table_exists(s: Session) -> None:
    if s.execute(text("SELECT to_regclass('public.procedure_chunks')")).scalar_one() is None:
        raise HTTPException(status_code=503, detail="procedure library not loaded (run scripts/load_procedure_chunks.py)")


@app.get("/procedures/search", response_model=ProcedureSearch)
def procedures_search(q: str = Query(..., min_length=1, max_length=500), k: int = Query(5, ge=1, le=20),
                      mode: Literal["hybrid", "fts", "fts_or"] = Query("hybrid"), s: Session = Depends(get_session)):
    _procedures_table_exists(s)
    return ProcedureSearch(query=q, k=k, results=search_procedures(s.connection(), q, k=k, mode=mode))


@app.get("/procedures/chunks/{chunk_id}", response_model=ProcedureChunk)
def procedure_chunk(chunk_id: str, s: Session = Depends(get_session)):
    _procedures_table_exists(s)
    c = procedure_chunks.c
    row = s.execute(select(c.chunk_id, c.doc_id, c.section_path, c.page_start, c.page_end, c.timeline_stage,
                           c.n_tokens, c.corpus_version, c.sha256, c.text).where(c.chunk_id == chunk_id)).first()
    if row is None:
        raise HTTPException(status_code=404, detail=f"chunk {chunk_id} not found")
    return ProcedureChunk.model_validate(dict(row._mapping))

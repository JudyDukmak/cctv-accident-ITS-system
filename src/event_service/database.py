"""PostgreSQL storage of accident events (SQLAlchemy 2.0, Core tables + a session factory).

Every write goes through event_to_row(Event) and every read through row_to_event(row) -> Event, so nothing enters
or leaves the database without passing the Week 1 schema (event_schema.Event). The CHECK constraints repeat the
schema's rules inside PostgreSQL, so a row written by any other path is rejected too:
  collision_type in the 5 dataset strings; status in unverified / confirmed / dismissed; location_x, location_y and
  confidence in [0, 1]; accident_time_s >= 0 (and not NaN: PostgreSQL orders NaN above every number, so ">= 0" alone
  would accept it); time window: both ends or neither, start < end, accident_time_s inside it (the schema's
  time_window is a pair, and its validator requires start < end and the time inside the window).

The connection string is DATABASE_URL in the repo-root .env (python-dotenv).
"""
import os
from pathlib import Path
from typing import Any, Mapping, Optional

from dotenv import load_dotenv
from sqlalchemy import (Boolean, CheckConstraint, Column, DateTime, ForeignKey, Index, Integer, MetaData, Table,
                        Text, create_engine, func, select, text, update)
from sqlalchemy.dialects.postgresql import DOUBLE_PRECISION, JSONB
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.orm import sessionmaker

from .event_schema import Event

REPO = Path(__file__).resolve().parents[2]
COLLISION_TYPES = ("head-on", "rear-end", "t-bone", "sideswipe", "single")
STATUSES = ("unverified", "confirmed", "dismissed")


def _in(col: str, values) -> str:
    return f"{col} IN ({', '.join(repr(v) for v in values)})"


metadata = MetaData()

events = Table(
    "events", metadata,
    Column("event_id", Text, primary_key=True),
    Column("type", Text, nullable=False),
    Column("collision_type", Text, nullable=False),
    Column("camera_id", Text, nullable=False),
    Column("zone", Text, nullable=False),
    Column("accident_time_s", DOUBLE_PRECISION, nullable=False),
    Column("time_window_start_s", DOUBLE_PRECISION, nullable=True),
    Column("time_window_end_s", DOUBLE_PRECISION, nullable=True),
    Column("location_x", DOUBLE_PRECISION, nullable=False),
    Column("location_y", DOUBLE_PRECISION, nullable=False),
    Column("confidence", DOUBLE_PRECISION, nullable=False),
    Column("source", Text, nullable=False),
    Column("evidence", JSONB, nullable=False),
    Column("rollover", Boolean, nullable=True),
    Column("status", Text, nullable=False, server_default=text("'unverified'")),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("updated_at", DateTime(timezone=True), nullable=True),
    CheckConstraint(_in("collision_type", COLLISION_TYPES), name="ck_events_collision_type"),
    CheckConstraint(_in("status", STATUSES), name="ck_events_status"),
    CheckConstraint("location_x >= 0 AND location_x <= 1", name="ck_events_location_x"),
    CheckConstraint("location_y >= 0 AND location_y <= 1", name="ck_events_location_y"),
    CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_events_confidence"),
    CheckConstraint("accident_time_s >= 0 AND accident_time_s <> 'NaN'::float8", name="ck_events_accident_time"),
    CheckConstraint("(time_window_start_s IS NULL) = (time_window_end_s IS NULL)", name="ck_events_window_pair"),
    CheckConstraint("time_window_start_s IS NULL OR time_window_start_s < time_window_end_s",
                    name="ck_events_window_order"),
    CheckConstraint("time_window_start_s IS NULL OR (accident_time_s >= time_window_start_s AND "
                    "accident_time_s <= time_window_end_s)", name="ck_events_time_in_window"),
    Index("ix_events_zone", "zone"),
    Index("ix_events_camera_id", "camera_id"),
    Index("ix_events_status", "status"),
    Index("ix_events_collision_type", "collision_type"),
)

event_status_changes = Table(
    "event_status_changes", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),  # SERIAL
    Column("event_id", Text, ForeignKey("events.event_id", name="fk_status_changes_event"), nullable=False),
    Column("old_status", Text, nullable=False),
    Column("new_status", Text, nullable=False),
    Column("changed_by", Text, nullable=False),
    Column("changed_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("note", Text, nullable=True),
    CheckConstraint(_in("old_status", STATUSES), name="ck_status_changes_old"),
    CheckConstraint(_in("new_status", STATUSES), name="ck_status_changes_new"),
    # added in Week 11 step 4 (scripts/add_status_change_check.py applies it to an existing table)
    CheckConstraint("old_status <> new_status", name="ck_status_changes_differs"),
    Index("ix_status_changes_event_id", "event_id"),
)

# Allowed status transitions (checked by change_status before any write): a new event is unverified; an operator
# confirms or dismisses it; confirmed and dismissed can be swapped; nothing goes back to unverified; same -> same is
# not a change.
ALLOWED_TRANSITIONS = {"unverified": ("confirmed", "dismissed"), "confirmed": ("dismissed",),
                       "dismissed": ("confirmed",)}


class EventNotFoundError(LookupError):
    """No event with this event_id."""


class InvalidStatusError(ValueError):
    """The requested status is not one of unverified / confirmed / dismissed."""


class ForbiddenTransitionError(ValueError):
    """The requested status change is not in ALLOWED_TRANSITIONS."""


def check_transition(old_status: str, new_status: str) -> None:
    if new_status not in STATUSES:
        raise InvalidStatusError(f"invalid status {new_status!r}; allowed: {', '.join(STATUSES)}")
    if new_status not in ALLOWED_TRANSITIONS[old_status]:
        allowed = ", ".join(ALLOWED_TRANSITIONS[old_status])
        raise ForbiddenTransitionError(f"status change {old_status} -> {new_status} is not allowed "
                                       f"(allowed from {old_status}: {allowed})")


_engine: Optional[Engine] = None
_sessions: Optional[sessionmaker] = None


def database_url() -> str:
    load_dotenv(REPO / ".env")
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError(f"DATABASE_URL is not set (looked in {REPO / '.env'})")
    return url


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = create_engine(database_url(), pool_pre_ping=True)
    return _engine


def session_factory() -> sessionmaker:
    global _sessions
    if _sessions is None:
        _sessions = sessionmaker(bind=get_engine(), expire_on_commit=False)
    return _sessions


def event_to_row(e: Event) -> dict[str, Any]:
    """Event -> a dict of events columns (created_at / updated_at are set by the database)."""
    if not isinstance(e, Event):
        raise TypeError("event_to_row needs an event_schema.Event (validate first)")
    w = e.time_window
    return {"event_id": e.event_id, "type": e.type, "collision_type": e.collision_type, "camera_id": e.camera_id,
            "zone": e.zone, "accident_time_s": e.accident_time_s,
            "time_window_start_s": None if w is None else w[0], "time_window_end_s": None if w is None else w[1],
            "location_x": e.location_xy[0], "location_y": e.location_xy[1], "confidence": e.confidence,
            "source": e.source, "evidence": e.evidence, "rollover": e.rollover, "status": e.status}


def row_to_event(row: Any) -> Event:
    """A row of events (Row, RowMapping or dict) -> Event, validated by the schema."""
    m: Mapping[str, Any] = row._mapping if hasattr(row, "_mapping") else row
    start, end = m["time_window_start_s"], m["time_window_end_s"]
    return Event.model_validate({
        "event_id": m["event_id"], "type": m["type"], "collision_type": m["collision_type"],
        "camera_id": m["camera_id"], "zone": m["zone"], "accident_time_s": m["accident_time_s"],
        "time_window": None if start is None and end is None else (start, end),
        "location_xy": (m["location_x"], m["location_y"]), "confidence": m["confidence"], "source": m["source"],
        "evidence": m["evidence"], "rollover": m["rollover"], "status": m["status"]})


def change_status(conn: Connection, event_id: str, new_status: str, changed_by: str,
                  note: Optional[str] = None) -> str:
    """Change one event's status inside the caller's transaction. Before any write: the new status must be valid
    (InvalidStatusError), the event must exist (EventNotFoundError), the transition must be allowed
    (ForbiddenTransitionError, see ALLOWED_TRANSITIONS) and the new state must pass the schema. Then the events row
    is updated (updated_at = now()) and one event_status_changes row is written. Returns the old status."""
    if new_status not in STATUSES:
        raise InvalidStatusError(f"invalid status {new_status!r}; allowed: {', '.join(STATUSES)}")
    row = conn.execute(select(events).where(events.c.event_id == event_id).with_for_update()).first()
    if row is None:
        raise EventNotFoundError(f"no event {event_id}")
    old = row_to_event(row)
    check_transition(old.status, new_status)
    Event.model_validate({**old.model_dump(), "status": new_status})  # schema check of the new state
    conn.execute(update(events).where(events.c.event_id == event_id)
                 .values(status=new_status, updated_at=func.now()))
    conn.execute(event_status_changes.insert().values(event_id=event_id, old_status=old.status,
                                                      new_status=new_status, changed_by=changed_by, note=note))
    return old.status

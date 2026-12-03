"""Week 11 step 3b: load results/event_service/events_real_run.jsonl into the events table.

Every line is validated with event_schema.Event first; if any line fails, nothing is inserted. All events are
inserted in ONE transaction. If any event_id already exists in the table, nothing is inserted and the script exits
with code 2 (no silent overwrite, no upsert). event_status_changes is not written (no status has changed).

Run from the repo root:  .venv-event-service\\Scripts\\python.exe scripts\\load_events_into_database.py
"""
import hashlib
import json
import sys
from pathlib import Path

from pydantic import ValidationError
from sqlalchemy import func, inspect, select

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from event_service.database import event_to_row, events, get_engine, session_factory  # noqa: E402
from event_service.event_schema import Event  # noqa: E402

JSONL = REPO / "results" / "event_service" / "events_real_run.jsonl"


def main():
    raw = JSONL.read_bytes()
    print(f"input {JSONL.relative_to(REPO)} sha256 {hashlib.sha256(raw).hexdigest()}")
    evs, bad = [], []
    for i, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            evs.append(Event.model_validate_json(line))
        except ValidationError as e:
            bad.append((i, e.errors()[0]["msg"]))
    print(f"lines validated with Event: {len(evs) + len(bad)}; valid {len(evs)}; invalid {len(bad)}")
    if bad:
        print(f"STOPPED: invalid lines, e.g. line {bad[0][0]}: {bad[0][1]}; nothing inserted")
        sys.exit(1)
    ids = [e.event_id for e in evs]
    if len(ids) != len(set(ids)):
        print("STOPPED: duplicated event_id inside the file; nothing inserted")
        sys.exit(1)
    if not inspect(get_engine()).has_table("events"):
        print("STOPPED: table events does not exist; run scripts/create_event_tables.py first; nothing inserted")
        sys.exit(1)

    rows = [event_to_row(e) for e in evs]
    with session_factory().begin() as s:  # one transaction: commit at the end, rollback on any error
        existing = s.execute(select(events.c.event_id).where(events.c.event_id.in_(ids))).scalars().all()
        if existing:
            print(f"STOPPED: {len(existing)} of these event_ids already exist in the events table "
                  f"(e.g. {sorted(existing)[:3]}); nothing inserted, nothing overwritten")
            sys.exit(2)  # leaving the begin() block on an exception rolls the transaction back
        before = s.execute(select(func.count()).select_from(events)).scalar_one()
        s.execute(events.insert(), rows)
        after = s.execute(select(func.count()).select_from(events)).scalar_one()
        if after - before != len(rows):
            raise RuntimeError(f"inserted {after - before} rows, expected {len(rows)}; rolled back")
    print(f"inserted {len(rows)} events in one transaction (committed); events rows before {before}, after {after}")
    print("event_status_changes: not written (no status has changed)")


if __name__ == "__main__":
    main()

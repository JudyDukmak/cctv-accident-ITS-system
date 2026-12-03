"""Database tests of event_service.database. Each test runs inside ONE transaction that is rolled back at the end,
so nothing is ever committed and the 400 stored real events are never changed or deleted. Test events use ids that
start with "pytest_". Skipped (with the reason) when the database is unreachable or the tables do not exist yet.

Run: .venv-event-service\\Scripts\\python.exe -m pytest tests -v
"""
import pytest
from sqlalchemy import func, inspect, select
from sqlalchemy.exc import IntegrityError, OperationalError

from event_service.database import (EventNotFoundError, ForbiddenTransitionError, InvalidStatusError, change_status,
                                    event_status_changes, event_to_row, events, get_engine, row_to_event)
from event_service.event_schema import Event


def make_event(event_id="pytest_evt_1", **overrides) -> Event:
    raw = {"event_id": event_id, "type": "incident.collision", "collision_type": "t-bone", "camera_id": "camera_03",
           "zone": "zone_A", "accident_time_s": 4.25, "time_window": (2.25, 6.25), "location_xy": (0.125, 0.875),
           "confidence": 0.3, "source": "pytest", "evidence": {"clip_id": "pytest/clip.mp4", "frames": [1, 2]}}
    raw.update(overrides)
    return Event.model_validate(raw)


@pytest.fixture
def conn():
    try:
        eng = get_engine()
        c = eng.connect()
    except OperationalError as e:
        pytest.skip(f"database not reachable: {e.orig}")
    if not inspect(c).has_table("events"):
        c.close()
        pytest.skip("tables missing: run scripts/create_event_tables.py first")
    n_before = c.execute(select(func.count()).select_from(events)).scalar_one()
    c.rollback()  # end the read-only transaction the checks above started automatically
    trans = c.begin()
    try:
        yield c
    finally:
        trans.rollback()  # nothing from a test is ever committed
        n_after = c.execute(select(func.count()).select_from(events)).scalar_one()
        c.close()
        assert n_after == n_before, "a test changed the stored events"


def test_insert_read_round_trip(conn):
    e = make_event()
    conn.execute(events.insert().values(**event_to_row(e)))
    row = conn.execute(select(events).where(events.c.event_id == e.event_id)).one()
    back = row_to_event(row)
    assert back == e  # every field, floats exactly
    assert row.created_at is not None and row.updated_at is None
    assert back.status == "unverified"


def test_round_trip_without_time_window(conn):
    e = make_event("pytest_evt_nowin", time_window=None)
    conn.execute(events.insert().values(**event_to_row(e)))
    row = conn.execute(select(events).where(events.c.event_id == e.event_id)).one()
    assert row.time_window_start_s is None and row.time_window_end_s is None
    assert row_to_event(row) == e


def test_duplicate_event_id_rejected(conn):
    e = make_event()
    conn.execute(events.insert().values(**event_to_row(e)))
    sp = conn.begin_nested()
    with pytest.raises(IntegrityError) as ei:
        conn.execute(events.insert().values(**event_to_row(e)))
    sp.rollback()
    assert ei.value.orig.diag.constraint_name == "events_pkey"


def test_duplicate_of_a_stored_real_event_rejected(conn):
    real = conn.execute(select(events).limit(1)).first()
    if real is None:
        pytest.skip("no stored events yet")
    sp = conn.begin_nested()
    with pytest.raises(IntegrityError):
        conn.execute(events.insert().values(**event_to_row(make_event(real.event_id))))
    sp.rollback()


@pytest.mark.parametrize("bad", ["rear_end", "Rear-End", "rollover", ""])
def test_bad_collision_type_rejected_by_check(conn, bad):
    row = {**event_to_row(make_event()), "collision_type": bad}  # bypasses the schema on purpose
    sp = conn.begin_nested()
    with pytest.raises(IntegrityError) as ei:
        conn.execute(events.insert().values(**row))
    sp.rollback()
    assert ei.value.orig.diag.constraint_name == "ck_events_collision_type"


@pytest.mark.parametrize("change,constraint", [
    ({"location_x": 1.2}, "ck_events_location_x"), ({"location_y": -0.1}, "ck_events_location_y"),
    ({"confidence": 1.5}, "ck_events_confidence"), ({"accident_time_s": float("nan")}, "ck_events_accident_time"),
    ({"status": "approved"}, "ck_events_status"),
    ({"time_window_start_s": 4.25, "time_window_end_s": 4.25}, "ck_events_window_order"),  # start = end = time
    ({"time_window_end_s": None}, "ck_events_window_pair"), ({"accident_time_s": 9.0}, "ck_events_time_in_window")])
def test_other_checks_mirror_the_schema(conn, change, constraint):
    row = {**event_to_row(make_event()), **change}
    sp = conn.begin_nested()
    with pytest.raises(IntegrityError) as ei:
        conn.execute(events.insert().values(**row))
    sp.rollback()
    assert ei.value.orig.diag.constraint_name == constraint


def test_status_change_writes_one_history_row(conn):
    e = make_event()
    conn.execute(events.insert().values(**event_to_row(e)))
    old = change_status(conn, e.event_id, "confirmed", changed_by="pytest", note="test")
    assert old == "unverified"
    hist = conn.execute(select(event_status_changes).where(event_status_changes.c.event_id == e.event_id)).all()
    assert len(hist) == 1
    h = hist[0]
    assert (h.old_status, h.new_status, h.changed_by, h.note) == ("unverified", "confirmed", "pytest", "test")
    row = conn.execute(select(events).where(events.c.event_id == e.event_id)).one()
    assert row.status == "confirmed" and row.updated_at is not None


def test_status_change_to_invalid_status_rejected(conn):
    e = make_event()
    conn.execute(events.insert().values(**event_to_row(e)))
    with pytest.raises(Exception):
        change_status(conn, e.event_id, "approved", changed_by="pytest")
    assert conn.execute(select(func.count()).select_from(event_status_changes)
                        .where(event_status_changes.c.event_id == e.event_id)).scalar_one() == 0


# ---- Week 11 step 4: ck_status_changes_differs and the allowed status transitions (all rolled back)

def history_count(conn, event_id):
    return conn.execute(select(func.count()).select_from(event_status_changes)
                        .where(event_status_changes.c.event_id == event_id)).scalar_one()


def test_history_row_with_old_equal_new_rejected_by_check(conn):
    e = make_event()
    conn.execute(events.insert().values(**event_to_row(e)))
    sp = conn.begin_nested()
    with pytest.raises(IntegrityError) as ei:  # written directly, bypassing change_status on purpose
        conn.execute(event_status_changes.insert().values(event_id=e.event_id, old_status="unverified",
                                                          new_status="unverified", changed_by="pytest"))
    sp.rollback()
    assert ei.value.orig.diag.constraint_name == "ck_status_changes_differs"


@pytest.mark.parametrize("path", [
    ["confirmed"], ["dismissed"],                      # unverified -> confirmed | dismissed
    ["confirmed", "dismissed"], ["dismissed", "confirmed"],  # confirmed <-> dismissed
    ["confirmed", "dismissed", "confirmed"]])
def test_allowed_transitions(conn, path):
    e = make_event()
    conn.execute(events.insert().values(**event_to_row(e)))
    prev = "unverified"
    for new in path:
        assert change_status(conn, e.event_id, new, changed_by="pytest") == prev
        prev = new
    assert conn.execute(select(events.c.status).where(events.c.event_id == e.event_id)).scalar_one() == path[-1]
    assert history_count(conn, e.event_id) == len(path)


@pytest.mark.parametrize("before,new", [
    ([], "unverified"),                      # same -> same
    (["confirmed"], "confirmed"),            # same -> same
    (["dismissed"], "dismissed"),            # same -> same
    (["confirmed"], "unverified"),           # nothing goes back to unverified
    (["dismissed"], "unverified"),
    (["confirmed", "dismissed"], "unverified")])
def test_forbidden_transitions_rejected_before_any_write(conn, before, new):
    e = make_event()
    conn.execute(events.insert().values(**event_to_row(e)))
    for s in before:
        change_status(conn, e.event_id, s, changed_by="pytest")
    with pytest.raises(ForbiddenTransitionError):
        change_status(conn, e.event_id, new, changed_by="pytest")
    assert history_count(conn, e.event_id) == len(before)  # no history row written
    expected = before[-1] if before else "unverified"
    assert conn.execute(select(events.c.status).where(events.c.event_id == e.event_id)).scalar_one() == expected


def test_invalid_status_and_missing_event_errors(conn):
    e = make_event()
    conn.execute(events.insert().values(**event_to_row(e)))
    with pytest.raises(InvalidStatusError):
        change_status(conn, e.event_id, "approved", changed_by="pytest")
    with pytest.raises(EventNotFoundError):
        change_status(conn, "pytest_no_such_event", "confirmed", changed_by="pytest")
    assert history_count(conn, e.event_id) == 0
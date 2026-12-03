"""API tests (FastAPI TestClient). The get_session dependency is overridden with a session bound to ONE outer
transaction that is rolled back after each test; the session's own commits (PATCH) only release savepoints inside it
(join_transaction_mode="create_savepoint"). So no test ever changes the stored events. Before the module, a fresh
connection checks that the 400 real-run events (evt_000001..evt_000400) exist and are unverified; after it, that the
stored state (all events, real-run events, their statuses, status changes, highest id) is exactly as before. Counts
are compared with direct SQL, so replay events (evt_000401, ...) may exist.

Run: .venv-event-service\\Scripts\\python.exe -m pytest tests -v
"""
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import and_, func, inspect, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from event_service.api import app, get_session
from event_service.database import event_status_changes, events, get_engine, row_to_event

N_REAL = 400  # the real run: evt_000001 .. evt_000400; replay events (evt_000401, ...) may also exist
REAL = and_(events.c.event_id >= "evt_000001", events.c.event_id <= "evt_000400", events.c.event_id.like("evt_______"))


def stored_state():
    """(all events, real-run events, unverified real-run events, status changes, max event_id)"""
    with get_engine().connect() as c:
        n = c.execute(select(func.count()).select_from(events)).scalar_one()
        real = c.execute(select(func.count()).select_from(events).where(REAL)).scalar_one()
        real_unv = c.execute(select(func.count()).select_from(events)
                             .where(REAL, events.c.status == "unverified")).scalar_one()
        changes = c.execute(select(func.count()).select_from(event_status_changes)).scalar_one()
        last = c.execute(select(func.max(events.c.event_id))).scalar_one()
    return n, real, real_unv, changes, last


@pytest.fixture(scope="module", autouse=True)
def stored_events_untouched():
    try:
        with get_engine().connect() as c:
            if not inspect(c).has_table("events"):
                pytest.skip("tables missing: run scripts/create_event_tables.py first")
    except OperationalError as e:
        pytest.skip(f"database not reachable: {e.orig}")
    before = stored_state()
    assert before[1:3] == (N_REAL, N_REAL), "precondition: the 400 real-run events exist and are all unverified"
    yield
    assert stored_state() == before, f"a test changed the stored data: {before} -> {stored_state()}"


@pytest.fixture
def db():
    conn = get_engine().connect()
    outer = conn.begin()
    s = Session(bind=conn, join_transaction_mode="create_savepoint", expire_on_commit=False)
    try:
        yield s
    finally:
        s.close()
        outer.rollback()
        conn.close()


@pytest.fixture
def client(db):
    app.dependency_overrides[get_session] = lambda: db
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.pop(get_session, None)


def count(db, *conds):
    q = select(func.count()).select_from(events)
    for c in conds:
        q = q.where(c)
    return db.execute(q).scalar_one()


# ---- health, list, filters
def test_health(client, db):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"api": "ok", "database": "ok", "events": count(db)}


def test_list_default(client, db):
    r = client.get("/events")
    assert r.status_code == 200
    j = r.json()
    assert (j["total"], j["limit"], j["offset"], len(j["events"])) == (count(db), 50, 0, 50)
    ids = [e["event_id"] for e in j["events"]]
    assert ids == sorted(ids) and ids[0] == "evt_000001"


@pytest.mark.parametrize("param,value", [("zone", "zone_B"), ("camera_id", "camera_07"), ("status", "unverified"),
                                         ("collision_type", "t-bone")])
def test_list_each_equality_filter(client, db, param, value):
    r = client.get("/events", params={param: value, "limit": 500})
    assert r.status_code == 200
    j = r.json()
    assert j["total"] == count(db, events.c[param] == value) > 0
    assert len(j["events"]) == j["total"]
    assert all(e[param] == value for e in j["events"])


def test_list_time_filters(client, db):
    r = client.get("/events", params={"time_from_s": 5, "time_to_s": 10, "limit": 500})
    j = r.json()
    assert j["total"] == count(db, events.c.accident_time_s >= 5, events.c.accident_time_s <= 10) > 0
    assert all(5 <= e["accident_time_s"] <= 10 for e in j["events"])
    assert client.get("/events", params={"time_from_s": 5}).json()["total"] == count(db, events.c.accident_time_s >= 5)
    assert client.get("/events", params={"time_to_s": 10}).json()["total"] == count(db, events.c.accident_time_s <= 10)


def test_list_filters_combined(client, db):
    r = client.get("/events", params={"zone": "zone_B", "collision_type": "rear-end", "limit": 500})
    assert r.json()["total"] == count(db, events.c.zone == "zone_B", events.c.collision_type == "rear-end")


def test_list_invalid_filter_values_422(client):
    assert client.get("/events", params={"status": "approved"}).status_code == 422
    assert client.get("/events", params={"collision_type": "rear_end"}).status_code == 422


def test_limit_and_offset(client, db):
    a = client.get("/events", params={"limit": 10, "offset": 0}).json()["events"]
    b = client.get("/events", params={"limit": 10, "offset": 5}).json()["events"]
    assert [e["event_id"] for e in a][5:] == [e["event_id"] for e in b][:5]
    n = count(db)
    last = client.get("/events", params={"limit": 500, "offset": n - 10}).json()
    assert len(last["events"]) == 10 and last["total"] == n
    assert client.get("/events", params={"limit": 500}).status_code == 200
    assert client.get("/events", params={"limit": 501}).status_code == 422
    assert client.get("/events", params={"limit": 0}).status_code == 422
    assert client.get("/events", params={"offset": -1}).status_code == 422


# ---- one event, 404s
def test_get_one(client, db):
    r = client.get("/events/evt_000001")
    assert r.status_code == 200
    expected = row_to_event(db.execute(select(events).where(events.c.event_id == "evt_000001")).one())
    assert r.json() == expected.model_dump(mode="json")


@pytest.mark.parametrize("method,url", [
    ("get", "/events/evt_999999"), ("get", "/zones/zone_Z/summary"), ("get", "/events/evt_999999/status-history"),
    ("patch", "/events/evt_999999/status")])
def test_404s(client, method, url):
    kw = {"json": {"new_status": "confirmed", "changed_by": "pytest"}} if method == "patch" else {}
    assert getattr(client, method)(url, **kw).status_code == 404


# ---- zone summary
@pytest.mark.parametrize("zone", ["zone_A", "zone_B", "zone_C", "zone_D", "zone_E"])
def test_zone_summary_equals_direct_sql(client, db, zone):
    j = client.get(f"/zones/{zone}/summary").json()
    assert j["zone"] == zone
    assert j["n_events"] == count(db, events.c.zone == zone)
    for t, n in j["by_collision_type"].items():
        assert n == count(db, events.c.zone == zone, events.c.collision_type == t)
    for st, n in j["by_status"].items():
        assert n == count(db, events.c.zone == zone, events.c.status == st)
    assert sum(j["by_collision_type"].values()) == sum(j["by_status"].values()) == j["n_events"]


# ---- status changes (all rolled back)
def test_patch_confirm_then_history_has_one_row(client):
    r = client.patch("/events/evt_000001/status", json={"new_status": "confirmed", "changed_by": "pytest",
                                                         "note": "api test"})
    assert r.status_code == 200
    assert r.json()["status"] == "confirmed" and r.json()["event_id"] == "evt_000001"
    assert client.get("/events/evt_000001").json()["status"] == "confirmed"
    h = client.get("/events/evt_000001/status-history").json()
    assert len(h) == 1
    assert (h[0]["old_status"], h[0]["new_status"], h[0]["changed_by"], h[0]["note"]) == \
        ("unverified", "confirmed", "pytest", "api test")


def test_patch_history_oldest_first(client):
    for st in ("confirmed", "dismissed", "confirmed"):
        assert client.patch("/events/evt_000002/status", json={"new_status": st, "changed_by": "pytest"}).status_code == 200
    h = client.get("/events/evt_000002/status-history").json()
    assert [(x["old_status"], x["new_status"]) for x in h] == [("unverified", "confirmed"), ("confirmed", "dismissed"),
                                                              ("dismissed", "confirmed")]


def test_patch_to_unverified_409(client):
    r = client.patch("/events/evt_000001/status", json={"new_status": "unverified", "changed_by": "pytest"})
    assert r.status_code == 409  # unverified -> unverified
    assert client.patch("/events/evt_000001/status", json={"new_status": "confirmed", "changed_by": "pytest"}).status_code == 200
    r = client.patch("/events/evt_000001/status", json={"new_status": "unverified", "changed_by": "pytest"})
    assert r.status_code == 409  # confirmed -> unverified
    assert len(client.get("/events/evt_000001/status-history").json()) == 1


def test_patch_invalid_status_422(client):
    r = client.patch("/events/evt_000001/status", json={"new_status": "approved", "changed_by": "pytest"})
    assert r.status_code == 422
    assert client.patch("/events/evt_000001/status", json={"new_status": "confirmed", "changed_by": ""}).status_code == 422
    assert client.get("/events/evt_000001/status-history").json() == []


# ---- POST /events (ingest; all rolled back)
def new_event_body(**overrides):
    body = {"type": "incident.collision", "collision_type": "t-bone", "camera_id": "camera_03", "zone": "zone_A",
            "accident_time_s": 4.25, "time_window": [2.25, 6.25], "location_xy": [0.125, 0.875], "confidence": 0.3,
            "source": "pytest", "evidence": {"clip_id": "pytest/clip.mp4", "frames": [1, 2]}}
    body.update(overrides)
    return body


def next_id(db):
    last = db.execute(select(func.max(events.c.event_id)).where(events.c.event_id.like("evt_______"))).scalar_one()
    return f"evt_{int(last[4:]) + 1:06d}"


def test_post_creates_event_with_next_id(client, db):
    want_id, n0 = next_id(db), count(db)
    r = client.post("/events", json=new_event_body())
    assert r.status_code == 201
    j = r.json()
    assert j["event_id"] == want_id and j["status"] == "unverified"
    assert count(db) == n0 + 1
    assert client.get(f"/events/{want_id}").json() == j
    stored = row_to_event(db.execute(select(events).where(events.c.event_id == want_id)).one())
    assert stored.model_dump(mode="json") == j
    assert {k: v for k, v in j.items() if k not in ("event_id", "status", "rollover")} == \
        {k: (list(v) if isinstance(v, tuple) else v) for k, v in new_event_body().items()}


def test_post_twice_gets_consecutive_ids(client, db):
    first = next_id(db)
    a = client.post("/events", json=new_event_body()).json()["event_id"]
    b = client.post("/events", json=new_event_body(collision_type="single")).json()["event_id"]
    assert (a, b) == (first, f"evt_{int(first[4:]) + 1:06d}")


def test_post_with_explicit_unverified_status_ok(client):
    assert client.post("/events", json=new_event_body(status="unverified")).status_code == 201


@pytest.mark.parametrize("bad", [
    {"event_id": "evt_999999"}, {"status": "confirmed"}, {"collision_type": "rear_end"},
    {"location_xy": [1.2, 0.5]}, {"confidence": -0.1}, {"accident_time_s": -1.0, "time_window": None},
    {"time_window": [6.25, 2.25]}, {"accident_time_s": 9.0}, {"evidence": "not a dict"}])
def test_post_invalid_422_and_nothing_stored(client, db, bad):
    n0 = count(db)
    r = client.post("/events", json=new_event_body(**bad))
    assert r.status_code == 422, r.text
    assert count(db) == n0


def test_post_missing_field_422(client, db):
    body = new_event_body()
    del body["location_xy"]
    assert client.post("/events", json=body).status_code == 422
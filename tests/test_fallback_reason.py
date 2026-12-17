"""Week 12 step 2: evidence.type_fallback_reason in the stored events (read-only against the database) and in the
shared mapping raw_event (no database)."""
import importlib.util
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import select

from event_service.database import events, get_engine, row_to_event

REPO = Path(__file__).resolve().parents[1]
JSONL = REPO / "results" / "event_service" / "events_real_run.jsonl"
REAL_TYPE = REPO / "results" / "real_cascade" / "run" / "type_motion_v1.csv"
REPLAY_TYPE = REPO / "results" / "event_service" / "replay_evt_000001" / "cascade" / "type_motion_v1.csv"
HASHES = REPO / "results" / "event_service" / "fallback_reason_hashes.csv"
KEY = "type_fallback_reason"
REAL_IDS = [f"evt_{i:06d}" for i in range(1, 401)]
EXPECTED = {"no track at contact": 78, "too few frames": 41, "both stationary": 36}


def load_builder():
    spec = importlib.util.spec_from_file_location("build_events_from_real_run",
                                                  REPO / "scripts" / "build_events_from_real_run.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def rows():
    with get_engine().connect() as conn:
        return {r.event_id: r for r in conn.execute(select(events).order_by(events.c.event_id)).all()}


def csv_reasons(path):
    B = load_builder()
    df = pd.read_csv(path)
    return {B.norm(r["clip"]): B.type_fallback_reason(r) for _, r in df.iterrows()}


# ---------------------------------------------------------------- stored events
def test_key_exists_on_all_events(rows):
    assert len(rows) >= 401
    missing = [eid for eid, r in rows.items() if KEY not in r.evidence]
    assert missing == []


def test_155_non_null_among_the_400_real_run_events_and_equal_to_the_csv(rows):
    real = csv_reasons(REAL_TYPE)
    got = {eid: rows[eid].evidence[KEY] for eid in REAL_IDS}
    assert sum(v is not None for v in got.values()) == 155
    assert Counter(v for v in got.values() if v is not None) == EXPECTED
    for eid in REAL_IDS:
        assert got[eid] == real[rows[eid].evidence["clip_id"]], eid


def test_other_fields_unchanged_vs_events_real_run_jsonl(rows):
    lines = [json.loads(l) for l in JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [e["event_id"] for e in lines] == REAL_IDS
    for j in lines:
        e = row_to_event(rows[j["event_id"]]).model_dump(mode="json")
        assert set(e["evidence"]) - set(j["evidence"]) == {KEY}, j["event_id"]
        e["evidence"].pop(KEY)
        assert e == j, j["event_id"]  # all 13 schema fields, the evidence without the new key


@pytest.mark.skipif(not HASHES.is_file(), reason="add_type_fallback_reason.py has not been run")
def test_hash_file_before_equals_after_and_matches_the_current_rows(rows):
    S = importlib.util.spec_from_file_location("add_type_fallback_reason",
                                               REPO / "scripts" / "add_type_fallback_reason.py")
    A = importlib.util.module_from_spec(S)
    S.loader.exec_module(A)
    h = pd.read_csv(HASHES)
    assert len(h) == len(rows)
    assert (h["fields13_before"] == h["fields13_after"]).all() and (h["columns_before"] == h["columns_after"]).all()
    for _, x in h.iterrows():  # the rows are still in the state the script left them in
        assert A.hash_fields13(rows[x["event_id"]]) == x["fields13_after"], x["event_id"]
        assert A.hash_columns(rows[x["event_id"]]) == x["columns_after"], x["event_id"]


def test_running_twice_is_refused_by_the_database_check(rows, monkeypatch, tmp_path, capsys):
    """Even without the hash file, the script stops because the key already exists; nothing changes."""
    S = importlib.util.spec_from_file_location("add_type_fallback_reason",
                                               REPO / "scripts" / "add_type_fallback_reason.py")
    A = importlib.util.module_from_spec(S)
    S.loader.exec_module(A)
    monkeypatch.setattr(A, "HASHES", tmp_path / "hashes.csv")
    with pytest.raises(SystemExit) as e:
        A.main()
    assert e.value.code == 2
    assert "already have evidence.type_fallback_reason" in capsys.readouterr().out
    assert not (tmp_path / "hashes.csv").exists()
    with get_engine().connect() as conn:
        now = {r.event_id: r for r in conn.execute(select(events)).all()}
    assert {k: A.hash_columns(r) for k, r in now.items()} == {k: A.hash_columns(r) for k, r in rows.items()}
    assert all(now[k].evidence == rows[k].evidence for k in rows)


def test_replay_evt_000401_has_too_few_frames(rows):
    r = rows["evt_000401"]
    assert r.evidence.get("run") == "replay" and r.evidence.get("replay_of") == "evt_000001"
    assert r.evidence[KEY] == "too few frames"
    assert rows["evt_000001"].evidence[KEY] == "too few frames"


def test_statuses_untouched(rows):
    assert {rows[eid].status for eid in REAL_IDS} == {"unverified"}
    assert all(r.updated_at is None for r in rows.values())


# ---------------------------------------------------------------- the mapping for new events (no database)
def test_type_fallback_reason_rule():
    B = load_builder()
    assert B.type_fallback_reason({"fallback": True, "fallback_reason": "too few frames"}) == "too few frames"
    assert B.type_fallback_reason({"fallback": "True", "fallback_reason": "both stationary"}) == "both stationary"
    assert B.type_fallback_reason({"fallback": False, "fallback_reason": float("nan")}) is None
    with pytest.raises(ValueError):
        B.type_fallback_reason({"fallback": True, "fallback_reason": float("nan")})
    with pytest.raises(ValueError):
        B.type_fallback_reason({"fallback": False, "fallback_reason": "too few frames"})
    with pytest.raises(ValueError):
        B.type_fallback_reason({"fallback": True, "fallback_reason": "unknown reason"})


def test_raw_event_of_the_replay_rows_carries_the_reason():
    """The replay (scripts/replay_one_clip.py) builds its POST body with raw_event: the body carries the key."""
    B = load_builder()
    out = REPLAY_TYPE.parents[1]
    p = pd.read_csv(out / "cascade" / "predictions.csv").iloc[0]
    t = pd.read_csv(REPLAY_TYPE).iloc[0]
    c = pd.read_csv(out / "stage1_classifier" / "clip_predictions.csv").iloc[0]
    raw = B.raw_event("evt_000000", B.norm(t["clip"]), p, t, float(c["confidence"]), "camera_12", "zone_C")
    assert raw["evidence"][KEY] == "too few frames"

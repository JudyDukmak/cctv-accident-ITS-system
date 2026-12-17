"""Week 11 step 3c: check the events stored in PostgreSQL (read-only for the stored rows).

  Only the 400 events of the real run (the event_ids of events_real_run.jsonl, evt_000001..evt_000400) are scored;
  other rows (replay events, evt_000401, ...) are counted but never scored.
  1. row count (expect 400) and counts by zone, camera_id, collision_type, status; event_status_changes count
  2. every row read back through row_to_event and compared with its events_real_run.jsonl line field by field
     (floats compared with ==, i.e. exactly); evidence.type_fallback_reason (added in Week 12 step 2, not in the
     jsonl) is left out of the comparison and checked by tests/test_fallback_reason.py
  3. type agreement recomputed from the database rows vs ACCIDENT/dataset/metadata-real.csv (expect 0.2500)
  4. constraint test: an insert with location_x = 1.2 and one with status 'approved', each in a savepoint inside a
     transaction that is rolled back at the end; both must be rejected by PostgreSQL
Exit code 0 only if every check passes.

Run from the repo root:  .venv-event-service\\Scripts\\python.exe scripts\\check_events_in_database.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from event_service.database import event_status_changes, event_to_row, events, get_engine, row_to_event  # noqa: E402
from event_service.event_schema import Event  # noqa: E402

JSONL = REPO / "results" / "event_service" / "events_real_run.jsonl"
META = REPO / "ACCIDENT" / "dataset" / "metadata-real.csv"
EXPECTED_N, EXPECTED_C = 400, 0.25
NEW_EVIDENCE_KEY = "type_fallback_reason"  # added by scripts/add_type_fallback_reason.py; ignored in check 2
ok_all = []


def check(name, ok, detail):
    ok_all.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def main():
    eng = get_engine()
    file_events = {e.event_id: e for e in (Event.model_validate_json(l) for l in
                                           JSONL.read_text(encoding="utf-8").splitlines() if l.strip())}
    real_ids = sorted(file_events)  # the real run only: evt_000001 .. evt_000400 (replay events are excluded)
    if real_ids[0] != "evt_000001" or real_ids[-1] != f"evt_{EXPECTED_N:06d}" or len(real_ids) != EXPECTED_N:
        check("0. jsonl ids are evt_000001..evt_000400", False, f"{len(real_ids)} ids, {real_ids[0]}..{real_ids[-1]}")
    with eng.connect() as conn:
        rows = conn.execute(select(events).where(events.c.event_id.in_(real_ids)).order_by(events.c.event_id)).all()
        n_all = conn.execute(select(func.count()).select_from(events)).scalar_one()
        n_changes = conn.execute(select(func.count()).select_from(event_status_changes)
                                 .where(event_status_changes.c.event_id.in_(real_ids))).scalar_one()

    # 1. counts (real-run events only)
    print(f"     events table: {n_all} rows in all; real-run events (evt_000001..evt_000400) scored below: {len(rows)}; "
          f"other events (e.g. replay) not scored: {n_all - len(rows)}")
    check("1. row count", len(rows) == EXPECTED_N, f"{len(rows)} real-run rows in events (expected {EXPECTED_N})")
    for col in ("zone", "camera_id", "collision_type", "status"):
        c = Counter(r._mapping[col] for r in rows)
        print(f"     by {col}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    print(f"     event_status_changes rows: {n_changes} (expected 0: no status has changed)")
    check("1b. no status changes recorded", n_changes == 0, f"{n_changes} rows")

    # 2. field-by-field comparison with the jsonl
    mism, missing, conv_fail = [], [], []
    db_events = {}
    for r in rows:
        try:
            db_events[r.event_id] = row_to_event(r)
        except Exception as e:  # noqa: BLE001
            conv_fail.append((r.event_id, str(e)[:120]))
    for eid, fe in file_events.items():
        de = db_events.get(eid)
        if de is None:
            missing.append(eid)
            continue
        for field in Event.model_fields:
            a, b = getattr(fe, field), getattr(de, field)
            if field == "evidence":  # Week 12 step 2 added this one key in the database; the jsonl predates it
                b = {k: v for k, v in b.items() if k != NEW_EVIDENCE_KEY}
            if a != b or type(a) is not type(b) and not (a is None and b is None):
                mism.append((eid, field, a, b))
    extra = sorted(set(db_events) - set(file_events))
    n_fields = len(Event.model_fields)
    check("2. round trip vs events_real_run.jsonl", not (mism or missing or conv_fail or extra),
          f"{len(file_events)} jsonl events x {n_fields} fields compared; mismatches {len(mism)}; missing in the "
          f"database {len(missing)}; extra in the database {len(extra)}; row_to_event failures {len(conv_fail)}")
    for m in mism[:10]:
        print(f"     mismatch {m[0]} {m[1]}: jsonl {m[2]!r} vs database {m[3]!r}")
    if conv_fail:
        print(f"     row_to_event failure e.g. {conv_fail[0]}")

    # 3. type agreement from the database rows
    meta = pd.read_csv(META, usecols=["path", "type"])
    gt = dict(zip(meta["path"].map(lambda p: str(p).replace("\\", "/")), meta["type"]))
    clips = [e.evidence["clip_id"] for e in db_events.values()]
    if not all(c in gt for c in clips):
        check("3. type agreement", False, "some clip_id not found in metadata-real.csv")
    else:
        agree = sum(e.collision_type == gt[e.evidence["clip_id"]] for e in db_events.values())
        c = agree / len(db_events)
        check("3. type agreement vs metadata-real.csv", abs(c - EXPECTED_C) < 1e-12,
              f"{agree}/{len(db_events)} = {c:.4f} (expected {EXPECTED_C:.4f})")

    # 4. constraints: both inserts must be rejected; everything rolled back
    base = event_to_row(next(iter(file_events.values())))
    tests = [("location_x = 1.2", {**base, "event_id": "constraint_check_location", "location_x": 1.2}),
             ("status 'approved'", {**base, "event_id": "constraint_check_status", "status": "approved"})]
    with eng.connect() as conn:
        outer = conn.begin()
        try:
            for name, row in tests:
                sp = conn.begin_nested()
                try:
                    conn.execute(events.insert().values(**row))
                    sp.rollback()
                    check(f"4. constraint rejects {name}", False, "INSERT was ACCEPTED (then rolled back)")
                except IntegrityError as e:
                    sp.rollback()
                    diag = getattr(e.orig, "diag", None)
                    cname = getattr(diag, "constraint_name", None)
                    check(f"4. constraint rejects {name}", True,
                          f"rejected by {type(e.orig).__name__} on constraint {cname}")
        finally:
            outer.rollback()
        n_after = conn.execute(select(func.count()).select_from(events)).scalar_one()
    check("4b. rows unchanged after the rolled-back tests", n_after == n_all, f"{n_after} rows (before {n_all})")

    print(f"SUMMARY: {sum(ok_all)}/{len(ok_all)} checks passed -> {'ALL PASS' if all(ok_all) else 'FAIL'}")
    sys.exit(0 if all(ok_all) else 1)


if __name__ == "__main__":
    main()

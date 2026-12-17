"""Week 12 step 2: record WHY motion rules v1 fell back, inside the stored events (one-time, one transaction).

Sets evidence.type_fallback_reason on EVERY stored event: the motion v1 fallback_reason ("no track at contact",
"too few frames", "both stationary") when the type is a fallback, null when the type was observed. Nothing else is
written: no other column, no other evidence key, no status, no updated_at.
  source of the reason, matched by evidence.clip_id:
    events with evidence.run == "replay"  results/event_service/replay_<evidence.replay_of>/cascade/type_motion_v1.csv
    all other events                      results/real_cascade/run/type_motion_v1.csv (read-only)
  the reason comes from build_events_from_real_run.type_fallback_reason (the same rule raw_event uses for new events)
Safety:
  - refuses to run twice: stops (exit 2, nothing written) if any event already has the key, or if the hash file exists
  - one transaction, with LOCK TABLE events (no POST can insert while it runs); any failed check rolls it all back
  - every event must match exactly one row, and the stored collision_type must equal that row's type
  - expects 155 fallbacks (78 / 41 / 36) among the real-run rows
  - per event, sha256 of the 13 schema fields (evidence without the new key) and of all 17 database columns (same
    evidence rule; created_at / updated_at included) before and after; any difference rolls back
  - writes results/event_service/fallback_reason_hashes.csv (only after the commit)

Run from the repo root:  .venv-event-service\\Scripts\\python.exe scripts\\add_type_fallback_reason.py
"""
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sqlalchemy import select, text

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from event_service.database import events, get_engine, row_to_event  # noqa: E402

KEY = "type_fallback_reason"
REAL_TYPE = REPO / "results" / "real_cascade" / "run" / "type_motion_v1.csv"
EVENT_DIR = REPO / "results" / "event_service"
HASHES = EVENT_DIR / "fallback_reason_hashes.csv"
EXPECTED = {"no track at contact": 78, "too few frames": 41, "both stationary": 36}  # 155 of the 400 real-run rows


class Refused(Exception):
    pass


def load_builder():
    spec = importlib.util.spec_from_file_location("build_events_from_real_run",
                                                  REPO / "scripts" / "build_events_from_real_run.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


B = load_builder()


def sha_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def without_key(evidence: dict) -> dict:
    return {k: v for k, v in evidence.items() if k != KEY}


def hash_fields13(row) -> str:
    """The 13 Event fields (schema-validated via row_to_event), evidence without the new key."""
    e = row_to_event(row).model_dump(mode="json")
    e["evidence"] = without_key(e["evidence"])
    return sha_json(e)


def hash_columns(row) -> str:
    """All database columns of the row (17), evidence without the new key; timestamps as ISO text."""
    m = dict(row._mapping)
    m["evidence"] = without_key(m["evidence"])
    for k in ("created_at", "updated_at"):
        m[k] = None if m[k] is None else m[k].isoformat()
    return sha_json(m)


def reasons_from(csv: Path) -> dict:
    """clip -> (type, reason or None) of a type_motion_v1.csv."""
    df = pd.read_csv(csv)
    clips = df["clip"].map(B.norm)
    if clips.duplicated().any():
        raise Refused(f"{csv}: duplicated clips")
    return {c: (r["type"], B.type_fallback_reason(r)) for c, (_, r) in zip(clips, df.iterrows())}


def main():
    if HASHES.exists():
        print(f"REFUSED: {HASHES.relative_to(REPO)} exists (already applied); nothing written")
        sys.exit(2)
    real = reasons_from(REAL_TYPE)
    cnt = Counter(r for _, r in real.values() if r is not None)
    print(f"{REAL_TYPE.relative_to(REPO)}: {len(real)} rows; fallbacks {sum(cnt.values())} "
          + "(" + ", ".join(f"{k} {cnt[k]}" for k in EXPECTED) + f"); observed {len(real) - sum(cnt.values())}")
    if len(real) != 400 or dict(cnt) != EXPECTED:
        print(f"ERROR: expected 400 rows and {EXPECTED}; nothing written")
        sys.exit(1)

    replay_cache, plan, before = {}, [], {}
    try:
        with get_engine().begin() as conn:  # ONE transaction: commits at the end of the block, rolls back on error
            conn.execute(text("LOCK TABLE events IN SHARE ROW EXCLUSIVE MODE"))
            rows = conn.execute(select(events).order_by(events.c.event_id)).all()
            have = [r.event_id for r in rows if KEY in r.evidence]
            if have:
                raise Refused(f"{len(have)} events already have evidence.{KEY} (e.g. {have[0]}); already applied")
            for r in rows:
                ev, clip = r.evidence, B.norm(r.evidence.get("clip_id"))
                if ev.get("run") == "replay":
                    src = EVENT_DIR / f"replay_{ev.get('replay_of')}" / "cascade" / "type_motion_v1.csv"
                    if src not in replay_cache:
                        if not src.is_file():
                            raise Refused(f"{r.event_id}: replay type file missing: {src}")
                        replay_cache[src] = reasons_from(src)
                    table = replay_cache[src]
                else:
                    src, table = REAL_TYPE, real
                if clip not in table:
                    raise Refused(f"{r.event_id}: clip_id {clip} not in {src.relative_to(REPO)}")
                typ, reason = table[clip]
                if r.collision_type != typ:
                    raise Refused(f"{r.event_id}: stored collision_type {r.collision_type} != {typ} in "
                                  f"{src.relative_to(REPO)}")
                plan.append({"event_id": r.event_id, "clip_id": clip, "source_csv": str(src.relative_to(REPO)),
                             "type_fallback_reason": reason})
                before[r.event_id] = (hash_fields13(r), hash_columns(r))

            conn.execute(text(f"UPDATE events SET evidence = evidence || jsonb_build_object('{KEY}', CAST(:r AS text)) "
                              "WHERE event_id = :id"),
                         [{"r": p["type_fallback_reason"], "id": p["event_id"]} for p in plan])

            after_rows = {r.event_id: r for r in conn.execute(select(events).order_by(events.c.event_id)).all()}
            bad = []
            for p in plan:
                a = after_rows[p["event_id"]]
                p["fields13_before"], p["columns_before"] = before[p["event_id"]]
                p["fields13_after"], p["columns_after"] = hash_fields13(a), hash_columns(a)
                p["unchanged"] = (p["fields13_before"] == p["fields13_after"]
                                  and p["columns_before"] == p["columns_after"])
                if not p["unchanged"] or KEY not in a.evidence or a.evidence[KEY] != p["type_fallback_reason"]:
                    bad.append(p["event_id"])
            if len(after_rows) != len(plan) or bad:
                raise Refused(f"after-update check failed for {len(bad)} events (e.g. {bad[:3]}); rolled back")
    except Refused as e:
        print(f"REFUSED / ROLLED BACK: {e}; nothing written")
        sys.exit(2)

    # committed
    pd.DataFrame(plan, columns=["event_id", "clip_id", "source_csv", "type_fallback_reason", "fields13_before",
                                "fields13_after", "columns_before", "columns_after", "unchanged"]).to_csv(
        HASHES, index=False)
    n_real = sum(p["source_csv"] == str(REAL_TYPE.relative_to(REPO)) for p in plan)
    c_all = Counter(p["type_fallback_reason"] for p in plan)
    print(f"COMMITTED {datetime.now(timezone.utc).isoformat(timespec='seconds')}: evidence.{KEY} set on "
          f"{len(plan)} events ({n_real} from the real run, {len(plan) - n_real} replay)")
    print("  values: " + ", ".join(f"{k if k is not None else 'null (observed)'} {v}" for k, v in c_all.most_common()))
    print(f"  13 schema fields and all 17 columns (evidence without the new key) unchanged on "
          f"{sum(p['unchanged'] for p in plan)}/{len(plan)} events")
    for p in plan:
        if p["source_csv"] != str(REAL_TYPE.relative_to(REPO)):
            print(f"  {p['event_id']} ({p['source_csv']}): {p['type_fallback_reason']!r}")
    print(f"  hashes: {HASHES.relative_to(REPO)}")


if __name__ == "__main__":
    main()

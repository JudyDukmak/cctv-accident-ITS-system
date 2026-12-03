"""Week 11 step 4 fix: add CHECK (old_status <> new_status) named ck_status_changes_differs to event_status_changes,
with ALTER TABLE, only if it is missing (mirrored in src/event_service/database.py). Prints the row count first
(the table is expected to be empty, so no data is affected) and the constraints read back afterwards.

Run from the repo root:  .venv-event-service\\Scripts\\python.exe scripts\\add_status_change_check.py
"""
import sys
from pathlib import Path

from sqlalchemy import text

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from event_service.database import get_engine  # noqa: E402

NAME = "ck_status_changes_differs"
DEF = "CHECK (old_status <> new_status)"


def constraints(conn):
    return conn.execute(text("SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint "
                             "WHERE conrelid = 'public.event_status_changes'::regclass ORDER BY contype DESC, conname")).all()


def main():
    with get_engine().begin() as conn:
        n = conn.execute(text("SELECT count(*) FROM event_status_changes")).scalar_one()
        bad = conn.execute(text("SELECT count(*) FROM event_status_changes WHERE old_status = new_status")).scalar_one()
        print(f"event_status_changes rows: {n} (rows with old_status = new_status: {bad})")
        if any(name == NAME for name, _ in constraints(conn)):
            print(f"{NAME} already present: nothing changed")
        else:
            conn.execute(text(f"ALTER TABLE event_status_changes ADD CONSTRAINT {NAME} {DEF}"))
            print(f"added: ALTER TABLE event_status_changes ADD CONSTRAINT {NAME} {DEF}")
    with get_engine().connect() as conn:
        print("constraints of event_status_changes (read back):")
        for name, d in constraints(conn):
            print(f"  {name:<28}| {d}")


if __name__ == "__main__":
    main()

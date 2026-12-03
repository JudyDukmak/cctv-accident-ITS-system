"""Week 11 step 3a: create the event tables (if they do not exist) and print their definitions as read back from
PostgreSQL. CREATE EXTENSION IF NOT EXISTS vector first. Never drops or alters an existing table.

Run from the repo root:  .venv-event-service\\Scripts\\python.exe scripts\\create_event_tables.py
"""
import sys
from pathlib import Path

from sqlalchemy import inspect, text

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from event_service.database import get_engine, metadata  # noqa: E402

TABLES = ("events", "event_status_changes")


def describe(conn, table: str) -> list[str]:
    L = [f"TABLE {table}", "  columns (name | type | nullable | default):"]
    for name, typ, nul, dflt in conn.execute(text(
            "SELECT column_name, data_type, is_nullable, column_default FROM information_schema.columns "
            "WHERE table_schema = 'public' AND table_name = :t ORDER BY ordinal_position"), {"t": table}):
        L.append(f"    {name:<22}| {typ:<26}| {'NULL' if nul == 'YES' else 'NOT NULL':<9}| {dflt or ''}")
    L.append("  constraints (name | definition):")
    for name, d in conn.execute(text(
            "SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid = to_regclass(:t) "
            "ORDER BY contype DESC, conname"), {"t": f"public.{table}"}):
        L.append(f"    {name:<28}| {d}")
    L.append("  indexes:")
    for name, d in conn.execute(text(
            "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'public' AND tablename = :t "
            "ORDER BY indexname"), {"t": table}):
        L.append(f"    {name:<28}| {d}")
    return L


def main():
    eng = get_engine()
    with eng.begin() as conn:
        before = {t for t in TABLES if inspect(conn).has_table(t)}
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        metadata.create_all(conn, checkfirst=True)
        ev = conn.execute(text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")).scalar_one()
    print(f"database: {eng.url.render_as_string(hide_password=True)}")
    print(f"vector extension version {ev}")
    for t in TABLES:
        print(f"{t}: {'already existed (left unchanged)' if t in before else 'created'}")
    with eng.connect() as conn:
        for t in TABLES:
            print()
            print("\n".join(describe(conn, t)))


if __name__ == "__main__":
    main()

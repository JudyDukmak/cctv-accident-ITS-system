"""Week 11 event service: check the local environment (no model, no data from results/ or runs/).

Reads DATABASE_URL from the repo-root .env (python-dotenv) and checks, printing PASS/FAIL for each:
  1. SQLAlchemy connects and SELECT version() returns;
  2. CREATE EXTENSION IF NOT EXISTS vector; the installed vector extension version is read from pg_extension;
  3. a TEMPORARY table with a vector(3) column (pgvector.sqlalchemy.Vector): insert one row, read it back
     (values and the L2 distance to itself), drop the table;
  4. the installed versions of pydantic, fastapi, uvicorn, sqlalchemy and psycopg (and that each imports).
Exit code 0 only if every check passes.

Run from the repo root:  .venv-event-service\\Scripts\\python.exe scripts\\check_event_service_setup.py
"""
import importlib
import os
import sys
from importlib.metadata import version
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
results = []


def report(name, ok, detail):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def main():
    from dotenv import load_dotenv
    from sqlalchemy import Column, Integer, MetaData, Table, create_engine, func, select, text
    from sqlalchemy.engine import make_url

    env = REPO / ".env"
    load_dotenv(env)
    url = os.environ.get("DATABASE_URL")
    if not url:
        report("DATABASE_URL", False, f"not set (looked in {env})")
        return
    print(f"DATABASE_URL from {env}: {make_url(url).render_as_string(hide_password=True)}")
    engine = create_engine(url)

    # 1. connection + version
    try:
        with engine.connect() as c:
            v = c.execute(text("SELECT version()")).scalar_one()
        report("1. connect + SELECT version()", True, v)
    except Exception as e:  # noqa: BLE001
        report("1. connect + SELECT version()", False, f"{type(e).__name__}: {e}")
        return  # nothing else can run without a connection

    # 2. vector extension
    try:
        with engine.begin() as c:
            c.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            ev = c.execute(text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")).scalar_one_or_none()
        report("2. CREATE EXTENSION vector", ev is not None, f"vector extension version {ev}")
    except Exception as e:  # noqa: BLE001
        report("2. CREATE EXTENSION vector", False, f"{type(e).__name__}: {e}")

    # 3. temporary table with a vector(3) column
    try:
        from pgvector.sqlalchemy import Vector
        md = MetaData()
        t = Table("setup_check_vectors", md, Column("id", Integer, primary_key=True), Column("embedding", Vector(3)),
                  prefixes=["TEMPORARY"])
        want = [1.0, 2.0, 3.0]
        with engine.begin() as c:  # one connection: a TEMPORARY table lives only in its session
            t.create(c)
            c.execute(t.insert().values(id=1, embedding=want))
            row = c.execute(select(t.c.id, t.c.embedding, t.c.embedding.l2_distance(want).label("d"))).one()
            n = c.execute(select(func.count()).select_from(t)).scalar_one()
            t.drop(c)
            left = c.execute(text("SELECT to_regclass('setup_check_vectors')")).scalar_one()
        got = [float(x) for x in row.embedding]
        ok = n == 1 and row.id == 1 and got == want and float(row.d) == 0.0 and left is None
        report("3. vector(3) temp table insert / read / drop", ok,
               f"rows {n}; read back id {row.id} embedding {got}; L2 distance to itself {float(row.d)}; "
               f"table dropped: {left is None}")
    except Exception as e:  # noqa: BLE001
        report("3. vector(3) temp table insert / read / drop", False, f"{type(e).__name__}: {e}")

    # 4. package versions
    for mod, dist in (("pydantic", "pydantic"), ("fastapi", "fastapi"), ("uvicorn", "uvicorn"),
                      ("sqlalchemy", "sqlalchemy"), ("psycopg", "psycopg")):
        try:
            importlib.import_module(mod)
            report(f"4. import {mod}", True, f"version {version(dist)}")
        except Exception as e:  # noqa: BLE001
            report(f"4. import {mod}", False, f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    print(f"python {sys.version.split()[0]} at {sys.executable}")
    main()
    print(f"SUMMARY: {sum(results)}/{len(results)} checks passed -> {'ALL PASS' if results and all(results) else 'FAIL'}")
    sys.exit(0 if results and all(results) else 1)

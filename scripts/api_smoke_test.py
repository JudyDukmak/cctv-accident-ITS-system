"""Smoke test of a RUNNING API server (GET requests only; never PATCH). Waits up to 30 s for /health, then calls
GET /health, /events?zone=zone_B&limit=3, /events/evt_000001 and /zones/zone_B/summary with httpx and saves the
status codes and bodies to results/event_service/api_smoke_responses.json (refuses to overwrite).

Start the server first (repo root):
  .venv-event-service\\Scripts\\python.exe -m uvicorn src.event_service.api:app --port 8000
then:  .venv-event-service\\Scripts\\python.exe scripts\\api_smoke_test.py [--base http://127.0.0.1:8000]
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

OUT = Path(__file__).resolve().parents[1] / "results" / "event_service" / "api_smoke_responses.json"
CALLS = [("/health", {}), ("/events", {"zone": "zone_B", "limit": 3}), ("/events/evt_000001", {}),
         ("/zones/zone_B/summary", {})]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    a = ap.parse_args()
    if OUT.exists():
        print(f"ERROR: {OUT} exists; refusing to overwrite")
        sys.exit(1)
    with httpx.Client(base_url=a.base, timeout=10) as c:
        t0 = time.time()
        while True:
            try:
                if c.get("/health").status_code == 200:
                    break
            except httpx.TransportError:
                pass
            if time.time() - t0 > 30:
                print("ERROR: server not ready after 30 s")
                sys.exit(1)
            time.sleep(0.5)
        print(f"server ready after {time.time() - t0:.1f} s")
        out = {"base_url": a.base, "time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "note": "GET requests only; no PATCH was sent to the running server", "responses": []}
        ok = True
        for path, params in CALLS:
            r = c.get(path, params=params)
            out["responses"].append({"method": "GET", "url": str(r.request.url).replace(a.base, ""),
                                     "status_code": r.status_code, "body": r.json()})
            ok &= r.status_code == 200
            print(f"GET {str(r.request.url).replace(a.base, '')} -> {r.status_code}, {len(r.content)} bytes")
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"saved {OUT}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

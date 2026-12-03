"""Week 11 step 5: replay ONE clip end to end: video -> frozen cascade -> event -> event service -> PostgreSQL.

Clip: the clip of evt_000001 (real_videos/-i9bRJWMtTo_00.mp4). Frozen settings of the real run; nothing is trained or
tuned; each stage is an existing component, run as its own process (GPU memory is freed between stages):
  1 time      Classifier C_cctv_seed0 (fold models 0-2, flip TTA, smooth 3, parabola)   .venv-ml
              scripts/replay_classifier_one_clip.py
  2 location  QLoRA epoch 1 on window A (t_hat +/- 2 s, 16 frames)                        .venv-vlm
              run_cascade.py --run --data real (unchanged; via scripts/run_stage_with_gpu_peak.py)
  3 type      motion v1 (YOLO11x + ByteTrack, v1 rules)                                  .venv-ml
              run_cascade.py --type --type-source motion_v1 --data real (unchanged; same wrapper)
  4 event     build_events_from_real_run.raw_event (THE mapping of the 400 events) + evidence "replay_of", "run";
              POST http://localhost:8000/events (the event service assigns the id and stores it in PostgreSQL)
  5 compare   the stored replay event vs the stored evt_000001, field by field
Measured: wall-clock seconds per stage and in total (clip arrival = start of stage 1 -> event stored = POST answered),
PyTorch peak GPU memory per stage (allocated / reserved, from inside the stage process) and the device memory in use
(nvidia-smi, sampled every 0.2 s; includes the CUDA context).
All outputs go to results/event_service/replay_evt_000001/ (refuses to run if it exists); never results/real_cascade/.
The API must already be running (checked first, before any model is loaded).

Run from the repo root:  .venv-event-service\\Scripts\\python.exe scripts\\replay_one_clip.py
"""
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from event_service.camera_registry import assign  # noqa: E402
from event_service.event_schema import Event  # noqa: E402

CLIP, REPLAY_OF = "real_videos/-i9bRJWMtTo_00.mp4", "evt_000001"
OUT = REPO / "results" / "event_service" / f"replay_{REPLAY_OF}"
API = "http://localhost:8000"
PY = {"ml": REPO / ".venv-ml" / "Scripts" / "python.exe", "vlm": REPO / ".venv-vlm" / "Scripts" / "python.exe"}
START_API = (".venv-event-service\\Scripts\\python.exe -m uvicorn src.event_service.api:app --port 8000   "
             "(from the repo root, in its own PowerShell window; Docker Desktop running and "
             "docker start accident-events-postgres)")


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(REPO))


def gpu_used_mib():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5)
        return int(r.stdout.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return None


def on_mains():
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        "(Get-CimInstance Win32_Battery | Select-Object -First 1).BatteryStatus"],
                       capture_output=True, text=True, timeout=30)
    s = r.stdout.strip()
    return s in ("", "2"), s or "no battery"


class GpuSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.peak, self.stop = None, threading.Event()

    def run(self):
        while not self.stop.is_set():
            v = gpu_used_mib()
            if v is not None:
                self.peak = v if self.peak is None else max(self.peak, v)
            time.sleep(0.2)


def run_stage(name, cmd, log):
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    base = gpu_used_mib()
    s = GpuSampler()
    s.start()
    t0 = time.perf_counter()
    with open(log, "w", encoding="utf-8") as f:
        f.write(f"command: {' '.join(cmd)}\nstart: {now()}\n")
        f.flush()
        code = subprocess.run(cmd, cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        f.write(f"exit {code}\nend: {now()}\n")
    wall = time.perf_counter() - t0
    s.stop.set()
    s.join()
    after = gpu_used_mib()
    print(f"{now()} stage {name}: exit {code}, {wall:.1f} s (log {rel(log)})", flush=True)
    return {"exit_code": code, "wall_s": wall, "gpu_used_mib_before": base, "gpu_used_mib_peak": s.peak,
            "gpu_used_mib_after": after, "log": rel(log)}


def load_builder():
    spec = importlib.util.spec_from_file_location("build_events_from_real_run",
                                                  REPO / "scripts" / "build_events_from_real_run.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def compare(replay: dict, stored: dict) -> list[dict]:
    """Field by field; floats exactly and as absolute differences; evidence key by key."""
    rows = []
    for field in Event.model_fields:
        a, b = stored.get(field), replay.get(field)
        if field == "evidence":
            for k in sorted(set(a) | set(b)):
                rows.append({"field": f"evidence.{k}", "stored": a.get(k), "replay": b.get(k),
                             "equal": a.get(k) == b.get(k)})
            continue
        row = {"field": field, "stored": a, "replay": b, "equal": a == b}
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
            row["abs_diff"] = abs(a - b)
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            row["abs_diff"] = [abs(x - y) for x, y in zip(a, b)]
        rows.append(row)
    return rows


def main():
    # 0. preconditions: the API (with POST /events) and mains power; nothing is loaded before these
    try:
        h = httpx.get(f"{API}/health", timeout=5)
        paths = httpx.get(f"{API}/openapi.json", timeout=5).json().get("paths", {})
    except httpx.HTTPError as e:
        print(f"STOPPED: the event service API is not reachable at {API} ({type(e).__name__}).\n"
              f"Start it first, then run this script again:\n  {START_API}")
        sys.exit(3)
    if h.status_code != 200 or "post" not in paths.get("/events", {}):
        print(f"STOPPED: the API at {API} answers (/health {h.status_code}) but has no POST /events: it is an older "
              f"version. Stop it (Ctrl+C in its window) and start it again:\n  {START_API}")
        sys.exit(3)
    ok, ps = on_mains()
    if not ok:
        print(f"STOPPED: on battery (BatteryStatus {ps}); connect mains power and run again")
        sys.exit(4)
    if OUT.exists():
        print(f"STOPPED: {rel(OUT)} exists; the replay writes only into a new folder (refusing to overwrite)")
        sys.exit(1)
    for k, p in PY.items():
        if not p.is_file():
            print(f"STOPPED: {p} not found")
            sys.exit(1)
    OUT.mkdir(parents=True)
    pd.DataFrame({"rgb_path": [CLIP]}).to_csv(OUT / "clip.csv", index=False)
    info = {"clip": CLIP, "replay_of": REPLAY_OF, "api": API, "health_before": h.json(), "power": ps,
            "started_utc": now(), "stages": {}}
    print(f"{now()} replay of {REPLAY_OF} ({CLIP}) -> {rel(OUT)}; API {h.json()}", flush=True)

    # 1-3. the three stages, one process each, one after another
    t_arrival = time.perf_counter()
    stages = [
        ("1_time_classifier", [str(PY["ml"]), "-u", "scripts/replay_classifier_one_clip.py", "--clip", CLIP,
                               "--out", rel(OUT / "stage1_classifier")]),
        ("2_location_qlora", [str(PY["vlm"]), "-u", "scripts/run_stage_with_gpu_peak.py", "--peak-json",
                              rel(OUT / "stage2_peak.json"), "--", "run_cascade.py", "--run", "--data", "real",
                              "--clips", rel(OUT / "clip.csv"),
                              "--pred", f"0={rel(OUT / 'stage1_classifier' / 'clip_predictions.csv')}",
                              "--path-col", "rgb_path", "--t-col", "t_hat", "--type-source", "qlora",
                              "--out", rel(OUT / "cascade"), "--frames-dir", rel(OUT / "stage2_frames448")]),
        ("3_type_motion_v1", [str(PY["ml"]), "-u", "scripts/run_stage_with_gpu_peak.py", "--peak-json",
                              rel(OUT / "stage3_peak.json"), "--", "run_cascade.py", "--type", "--type-source",
                              "motion_v1", "--data", "real", "--out", rel(OUT / "cascade")])]
    for name, cmd in stages:
        st = run_stage(name, cmd, OUT / f"log_stage{name}.txt")
        info["stages"][name] = st
        if st["exit_code"] != 0:
            info["result"] = f"STOPPED at stage {name} (exit {st['exit_code']})"
            (OUT / "replay_info.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
            print(info["result"])
            sys.exit(1)
    s1 = json.loads((OUT / "stage1_classifier" / "stage_info.json").read_text(encoding="utf-8"))
    info["stages"]["1_time_classifier"].update({k: s1.get(k) for k in ("torch_peak_allocated_gb",
                                                                       "torch_peak_reserved_gb")})
    for name, pj in (("2_location_qlora", "stage2_peak.json"), ("3_type_motion_v1", "stage3_peak.json")):
        pk = json.loads((OUT / pj).read_text(encoding="utf-8"))
        info["stages"][name].update({k: pk.get(k) for k in ("torch_peak_allocated_gb", "torch_peak_reserved_gb")})

    # 4. event: THE mapping of the 400 stored events, plus the replay marks; POST to the event service
    B = load_builder()
    pred = pd.read_csv(OUT / "cascade" / "predictions.csv")
    typ = pd.read_csv(OUT / "cascade" / "type_motion_v1.csv")
    conf = pd.read_csv(OUT / "stage1_classifier" / "clip_predictions.csv")
    if not (len(pred) == len(typ) == len(conf) == 1):
        sys.exit("ERROR: expected one row in each stage output")
    cam, zone = assign(CLIP)
    raw = B.raw_event("evt_000000", CLIP, pred.iloc[0], typ.iloc[0], float(conf.iloc[0]["confidence"]), cam, zone)
    raw["evidence"].update({"replay_of": REPLAY_OF, "run": "replay"})
    body = Event.model_validate(raw).model_dump(mode="json", exclude={"event_id"})  # schema check before sending
    (OUT / "event_sent.json").write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8")
    t0 = time.perf_counter()
    r = httpx.post(f"{API}/events", json=body, timeout=30)
    t_stored = time.perf_counter()
    info["post"] = {"status_code": r.status_code, "wall_s": t_stored - t0}
    if r.status_code != 201:
        info["result"] = f"STOPPED: POST /events answered {r.status_code}: {r.text[:500]}"
        (OUT / "replay_info.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
        print(info["result"])
        sys.exit(1)
    stored_replay = r.json()
    (OUT / "event_stored.json").write_text(json.dumps(stored_replay, indent=1) + "\n", encoding="utf-8")
    info["event_id"] = stored_replay["event_id"]
    info["total_s_clip_arrival_to_event_stored"] = t_stored - t_arrival

    # 5. compare with the stored evt_000001 (read through the API)
    original = httpx.get(f"{API}/events/{REPLAY_OF}", timeout=10).json()
    cmp = compare(stored_replay, original)
    (OUT / "comparison.json").write_text(json.dumps(cmp, indent=1) + "\n", encoding="utf-8")
    info["comparison_unequal_fields"] = [c["field"] for c in cmp if not c["equal"]]
    info["result"] = "exit 0"
    info["finished_utc"] = now()
    (OUT / "replay_info.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")

    print(f"\nstored as {stored_replay['event_id']}; clip arrival -> event stored "
          f"{info['total_s_clip_arrival_to_event_stored']:.1f} s")
    for name, st in info["stages"].items():
        print(f"  {name:<20} {st['wall_s']:7.1f} s; torch peak allocated {st.get('torch_peak_allocated_gb') or 0:.2f} GB"
              f" (reserved {st.get('torch_peak_reserved_gb') or 0:.2f}); device in use {st['gpu_used_mib_before']} -> "
              f"peak {st['gpu_used_mib_peak']} -> {st['gpu_used_mib_after']} MiB")
    print(f"  POST /events         {info['post']['wall_s']:7.3f} s")
    print("\nreplay vs stored evt_000001:")
    for c in cmp:
        d = f"  |diff| {c['abs_diff']}" if "abs_diff" in c else ""
        print(f"  {'=' if c['equal'] else 'X'} {c['field']:<28} stored {c['stored']!r:<40.40} replay {c['replay']!r:.40}{d}")


if __name__ == "__main__":
    main()

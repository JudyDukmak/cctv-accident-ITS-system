"""Week 11 step 1: build schema-validated events from the EXISTING one-time real cascade run (no model is run).

Inputs (read-only; nothing under results/real_cascade/ is modified):
  real_test_set.csv                                          the frozen 400 clips; event order = its row order
  results/real_cascade/run/predictions.csv                   time (t_hat, window), place (x, y, bbox), t_source
  results/real_cascade/run/type_motion_v1.csv                collision type (PRIMARY row; NOT predictions.csv "type",
                                                             which is the QLoRA type)
  results/real_test/predictions/C_cctv_seed0/clip_predictions.csv   "confidence" = the Classifier's peak margin
                                                             (aggregate_runs.peak_t_hat: smoothed peak score minus the
                                                             highest smoothed score away from the peak; in [0, 1])
  configs/camera_registry.json                               fictional camera / zone (replay setup)
  ACCIDENT/dataset/metadata-real.csv                         ground truth, used ONLY for the agreement section
  results/real_cascade/run/score.json                        the real report's numbers, for the cross-check
Each raw dict is validated with event_schema.Event exactly as built (there is no repair step): passes go to
events_real_run.jsonl, failures (with the raw dict and the reasons) to validation_failures.jsonl.
Outputs (refuses to overwrite): results/event_service/{events_real_run.jsonl, validation_failures.jsonl,
build_report.txt}.

Run from the repo root:  .venv-event-service\\Scripts\\python.exe scripts\\build_events_from_real_run.py
"""
import hashlib
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import ValidationError

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from event_service.camera_registry import assign  # noqa: E402
from event_service.event_schema import Event  # noqa: E402

TEST_SET = REPO / "real_test_set.csv"
MANIFEST = REPO / "real_test_set_manifest.json"
RUN = REPO / "results" / "real_cascade" / "run"
PRED, TYPE_FILE, SCORE = RUN / "predictions.csv", RUN / "type_motion_v1.csv", RUN / "score.json"
CONF = REPO / "results" / "real_test" / "predictions" / "C_cctv_seed0" / "clip_predictions.csv"
REGISTRY = REPO / "configs" / "camera_registry.json"
META = REPO / "ACCIDENT" / "dataset" / "metadata-real.csv"
SCORER_CONFIG = REPO / "scorer_config.json"
OUT = REPO / "results" / "event_service"
EVENTS, FAILS, REPORT = OUT / "events_real_run.jsonl", OUT / "validation_failures.jsonl", OUT / "build_report.txt"
EXPECTED_C = 0.250  # motion_v1 C in results/real_cascade/run/report.txt
STAGES = {"time": "classifier_seed0", "location": "qlora_epoch1", "type": "motion_v1"}


def fail(msg):
    print(f"ERROR: {msg}")
    sys.exit(1)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def norm(p) -> str:
    return str(p).replace("\\", "/")


def by_path(df: pd.DataFrame, col: str, name: str) -> pd.DataFrame:
    df = df.assign(_k=df[col].map(norm))
    if df["_k"].duplicated().any():
        fail(f"{name}: duplicated clip paths")
    return df.set_index("_k")


def parse_bbox(v):
    """The stored bbox text "[x1, y1, x2, y2]" (0-1000 of the model's frame) as a list; None if absent."""
    if isinstance(v, str) and v.strip().startswith("["):
        return json.loads(v)
    return None


FALLBACK_REASONS = ("no track at contact", "too few frames", "both stationary")  # motion v1 fallback reasons


def type_fallback_reason(t):
    """Why motion v1 fell back to its default type, from a type_motion_v1.csv row: the fallback_reason string when
    fallback is True, None when the type was observed. Raises ValueError if the row is inconsistent."""
    fb = t["fallback"]
    fb = bool(fb) if isinstance(fb, (bool, np.bool_)) else str(fb).strip() == "True"
    r = t["fallback_reason"]
    r = None if r is None or (isinstance(r, float) and math.isnan(r)) or str(r).strip() == "" else str(r)
    if fb and r not in FALLBACK_REASONS:
        raise ValueError(f"fallback row with reason {r!r} (expected one of {FALLBACK_REASONS})")
    if not fb and r is not None:
        raise ValueError(f"observed (not fallback) row with a fallback_reason {r!r}")
    return r


def raw_event(event_id: str, clip: str, p, t, confidence: float, camera_id: str, zone: str) -> dict:
    """THE event mapping (shared with scripts/replay_one_clip.py): p = the clip's place row (predictions.csv format),
    t = its motion_v1 row (type_motion_v1.csv format), confidence = the Classifier's peak margin.
    evidence.type_fallback_reason was added in Week 12 step 2; events_real_run.jsonl (Week 11) was built before it
    and is kept as built; the stored events got the key from scripts/add_type_fallback_reason.py."""
    return {
        "event_id": event_id,
        "type": "incident.collision",
        "collision_type": t["type"],
        "camera_id": camera_id,
        "zone": zone,
        "accident_time_s": float(p["t_hat"]),
        "time_window": (float(p["win_start_s"]), float(p["win_end_s"])),
        "location_xy": (float(p["x"]), float(p["y"])),
        "confidence": float(confidence),
        "source": "cascade.vlm",
        "evidence": {"clip_id": clip, "frames": [int(p["frame_first"]), int(p["frame_last"])],
                     "time_source": p["t_source"], "qlora_bbox_0_1000": parse_bbox(p["bbox"]),
                     "stages": dict(STAGES), "type_fallback_reason": type_fallback_reason(t)},
        "rollover": None,
        "status": "unverified",
    }


def reason_of(err: dict) -> str:
    loc = ".".join(str(x) for x in err["loc"]) or "(model)"
    return f"{loc}: {err['msg'].split(', got')[0]}"


def main():
    for p in (EVENTS, FAILS, REPORT):
        if p.exists():
            fail(f"{p} exists; refusing to overwrite")
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if sha(TEST_SET) != m["output_sha256"]:
        fail("real_test_set.csv sha256 differs from real_test_set_manifest.json")

    order = [norm(p) for p in pd.read_csv(TEST_SET, usecols=["path"])["path"]]
    pred = by_path(pd.read_csv(PRED), "clip", PRED.name)
    typ = by_path(pd.read_csv(TYPE_FILE), "clip", TYPE_FILE.name)
    conf = by_path(pd.read_csv(CONF, usecols=["rgb_path", "t_hat", "confidence", "fallback"]), "rgb_path", CONF.name)
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))["clips"]
    for name, idx in (("predictions.csv", pred.index), ("type_motion_v1.csv", typ.index), ("registry", reg.keys())):
        if set(idx) != set(order):
            fail(f"{name}: clips differ from the frozen 400")
    if not set(order) <= set(conf.index):
        fail("clip_predictions.csv lacks some of the 400 clips")
    if (pred["seed"] != 0).any() or (typ["seed"] != 0).any():
        fail("expected seed 0 rows only")
    dt = (pred.loc[order, "t_hat"].to_numpy(float) - conf.loc[order, "t_hat"].to_numpy(float))
    if np.abs(dt).max() > 1e-9:
        fail("t_hat of predictions.csv and clip_predictions.csv differ: not the same Classifier run")

    raws, events, failures, reasons = [], [], [], Counter()
    for i, clip in enumerate(order, start=1):
        p, t = pred.loc[clip], typ.loc[clip]
        cam, zone = reg[clip]["camera_id"], reg[clip]["zone"]
        if (cam, zone) != assign(clip):
            fail(f"{clip}: camera registry does not match its rule")
        raw = raw_event(f"evt_{i:06d}", clip, p, t, float(conf.loc[clip, "confidence"]), cam, zone)
        raws.append(raw)
        try:
            events.append(Event.model_validate(raw).model_dump(mode="json"))
        except ValidationError as e:
            errs = [{"loc": list(x["loc"]), "type": x["type"], "msg": x["msg"]} for x in e.errors()]
            reasons.update(reason_of(x) for x in errs)
            failures.append({"event_id": raw["event_id"], "clip_id": clip, "errors": errs,
                             "raw": json.loads(json.dumps(raw))})

    OUT.mkdir(parents=True, exist_ok=True)
    with open(EVENTS, "w", encoding="utf-8", newline="\n") as f:
        for ev in events:
            f.write(json.dumps(ev) + "\n")
    with open(FAILS, "w", encoding="utf-8", newline="\n") as f:
        for fl in failures:
            f.write(json.dumps(fl) + "\n")

    # ---- agreement with ground truth (metadata-real.csv), on all 400 raw records and on the passed events
    meta = by_path(pd.read_csv(META, usecols=["path", "type", "accident_time", "center_x", "center_y"]), "path",
                   META.name)
    if not set(order) <= set(meta.index):
        fail("metadata-real.csv lacks some of the 400 clips")
    g = meta.loc[order]
    ts = by_path(pd.read_csv(TEST_SET, usecols=["path", "type", "accident_time", "center_x", "center_y"]), "path",
                 TEST_SET.name).loc[order]
    same_gt = bool((g["type"].to_numpy() == ts["type"].to_numpy()).all() and all(
        np.allclose(g[c].to_numpy(float), ts[c].to_numpy(float), rtol=0, atol=1e-12)
        for c in ("accident_time", "center_x", "center_y")))
    cfg = json.loads(SCORER_CONFIG.read_text(encoding="utf-8"))
    sx, sy = cfg["sigma_x"] * cfg.get("spatial_k", 1.0), cfg["sigma_y"] * cfg.get("spatial_k", 1.0)
    passed_ids = {e["event_id"] for e in events}

    def agreement(rows):
        n = len(rows)
        if n == 0:
            return None
        ct = np.array([r["collision_type"] for r in rows], dtype=object)
        th = np.array([r["accident_time_s"] for r in rows], float)
        xy = np.array([r["location_xy"] for r in rows], float)
        gg = meta.loc[[r["evidence"]["clip_id"] for r in rows]]
        err_t = np.abs(th - gg["accident_time"].to_numpy(float))
        dx, dy = xy[:, 0] - gg["center_x"].to_numpy(float), xy[:, 1] - gg["center_y"].to_numpy(float)
        d = np.hypot(dx, dy)
        return {"n": n, "type_agree": float((ct == gg["type"].to_numpy(object)).mean()),
                "time_within_1s": float((err_t <= 1.0).mean()), "time_mae_s": float(err_t.mean()),
                "time_median_s": float(np.median(err_t)),
                "T_sigma_1": float(np.exp(-err_t ** 2 / 2.0).mean()),
                "loc_err_mean": float(d.mean()), "loc_err_median": float(np.median(d)),
                "loc_within_0.1": float((d <= 0.1).mean()),
                "S": float(np.exp(-(dx ** 2 / (2 * sx ** 2) + dy ** 2 / (2 * sy ** 2))).mean())}

    a_all = agreement(raws)
    a_pass = agreement([r for r in raws if r["event_id"] in passed_ids])
    sc = json.loads(SCORE.read_text(encoding="utf-8"))["rows"]["motion_v1"]
    n, k = len(raws), len(events)
    cs = np.array([r["confidence"] for r in raws], float)
    f4 = lambda v: f"{v:.4f}"

    L = [f"EVENT BUILD REPORT (Week 11 step 1) - {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
         "Events built from the EXISTING one-time real cascade run; no model was run; results/real_cascade/ read only.",
         "Validation: event_schema.Event on each raw dict exactly as built (no repair step exists).",
         "",
         "1. INPUTS (sha256)"]
    for pth in (TEST_SET, PRED, TYPE_FILE, CONF, REGISTRY, META, SCORE, SCORER_CONFIG):
        L.append(f"  {pth.relative_to(REPO)}  {sha(pth)}")
    L += [f"  real_test_set.csv sha256 = manifest output_sha256: True (checked)",
          f"  t_hat of predictions.csv = t_hat of clip_predictions.csv on all {n} clips (max |diff| {np.abs(dt).max():g})",
          "",
          "2. MAPPING",
          "  event_id evt_000001.. in real_test_set.csv order; type incident.collision; collision_type = type_motion_v1.csv"
          " type; accident_time_s = t_hat; time_window = (win_start_s, win_end_s); location_xy = (x, y); confidence ="
          " clip_predictions.csv confidence (Classifier seed-0 peak margin, the routing value); source cascade.vlm;"
          " evidence {clip_id, frames [frame_first, frame_last], time_source t_source, qlora_bbox_0_1000 bbox, stages,"
          " type_fallback_reason (motion v1 fallback reason, None if the type was observed)};"
          " rollover None; status unverified (the predictions.csv status column is a processing flag, ignored).",
          f"  camera / zone: {REGISTRY.relative_to(REPO)} (fictional replay registry; SHA-256 of the clip path).",
          "",
          "3. VALIDATION",
          f"  total {n}; passed {k}; failed {n - k}; pass share {k / n:.4f}"]
    L += ["  failure reasons: " + ("none" if not reasons else "; ".join(f"{r} ({c})" for r, c in reasons.most_common()))]
    L += ["",
          "4. CONTENT OF THE EVENTS (all raw records)",
          "  collision_type: " + ", ".join(f"{t} {c}" for t, c in Counter(r["collision_type"] for r in raws).most_common()),
          f"  of which motion v1 fallbacks to rear-end: {int(typ.loc[order, 'fallback'].astype(str).eq('True').sum())} "
          f"({typ.loc[order][typ.loc[order, 'fallback'].astype(str).eq('True')]['fallback_reason'].value_counts().to_dict()})",
          "  time_source: " + ", ".join(f"{t} {c}" for t, c in Counter(r["evidence"]["time_source"] for r in raws).items()),
          f"  confidence: min {cs.min():.4f}, median {np.median(cs):.4f}, mean {cs.mean():.4f}, max {cs.max():.4f}; "
          f"= 0: {int((cs == 0).sum())}. It measures how clear the Classifier's time peak is, not the type or the place.",
          "  invalid QLoRA box (bbox None): " + str(sum(r["evidence"]["qlora_bbox_0_1000"] is None for r in raws)),
          "  zones: " + ", ".join(f"{z} {c}" for z, c in sorted(Counter(r["zone"] for r in raws).items())),
          f"  cameras used: {len(set(r['camera_id'] for r in raws))} of 20",
          "",
          f"5. AGREEMENT WITH GROUND TRUTH ({META.relative_to(REPO)}: type, accident_time, center_x, center_y; equal to"
          f" the real_test_set.csv copy on these 400: {same_gt})"]
    for name, a in (("all 400 raw records", a_all), ("passed events only", a_pass)):
        if a is None:
            L.append(f"  {name}: none")
            continue
        L += [f"  {name} (n {a['n']}):",
              f"    collision_type == type: {f4(a['type_agree'])}",
              f"    |accident_time_s - accident_time| <= 1 s: {f4(a['time_within_1s'])} (MAE {a['time_mae_s']:.3f} s, "
              f"median {a['time_median_s']:.3f} s)",
              f"    location error, Euclidean in normalised image units vs (center_x, center_y): mean "
              f"{f4(a['loc_err_mean'])}, median {f4(a['loc_err_median'])}, share <= 0.1 {f4(a['loc_within_0.1'])}"]
    dC = a_all["type_agree"] - EXPECTED_C
    L += ["",
          "6. CROSS-CHECK WITH THE REAL REPORT (results/real_cascade/run/report.txt, score.json motion_v1)",
          f"  C: events {f4(a_all['type_agree'])} vs expected {EXPECTED_C:.3f} (score.json {f4(sc['C'])}); difference "
          f"{dC:+.4f} -> {'EQUAL' if abs(dC) < 1e-12 else 'DIFFERENT'}",
          f"  T@1: events {f4(a_all['T_sigma_1'])} vs score.json {f4(sc['T_sigma_1'])} -> "
          f"{'EQUAL' if abs(a_all['T_sigma_1'] - sc['T_sigma_1']) < 1e-9 else 'DIFFERENT'}",
          f"  S (sigma_x {sx:.6f}, sigma_y {sy:.6f}): events {f4(a_all['S'])} vs score.json {f4(sc['S'])} -> "
          f"{'EQUAL' if abs(a_all['S'] - sc['S']) < 1e-9 else 'DIFFERENT'}",
          "",
          "7. FILES",
          f"  {EVENTS.relative_to(REPO)}: {k} events",
          f"  {FAILS.relative_to(REPO)}: {n - k} failures",
          f"  {REPORT.relative_to(REPO)}"]
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()

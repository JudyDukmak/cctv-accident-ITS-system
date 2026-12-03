"""Type model, option 4, PART A (oracle): motion rules on the simulator's own 2D boxes and actor ids, plus the shared
rules used by Part B. As results/type_motion/PLAN.txt (the script refuses to run if its sha256 changed).

SYNTHETIC ONLY: reads metadata-synthetic.csv, synthetic_split.csv and the synthetic annotation JSON files (the same
records as box_audit.py / visibility_audit.py). Never opens a real clip, real label or real metadata file. CPU only,
no model, no torch. Writes results/type_motion/oracle_clips.jsonl (one line per clip, all 2,211 clips; no true type)
and refuses to overwrite it. Scoring: type_motion_score.py --part a. Run with .venv-ml.
"""
import csv
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent
OUT = REPO / "results" / "type_motion"
PLAN = OUT / "PLAN.txt"
PLAN_SHA = "5e780e0982b2815d078e60e9b81d8ccaebaab021dc9309cb5545e4145dcfb99a"
TRACKER_YAML = OUT / "bytetrack_paper.yaml"
TRACKER_SHA = "35754eaba135191cb03bbaa61c33a10117bd23765cc13cdb148e796bb99331b5"
DATASET = REPO / "ACCIDENT" / "dataset"
META_SYN = DATASET / "metadata-synthetic.csv"
SPLIT = REPO / "synthetic_split.csv"
ANN_DIR = DATASET / "synthetic_videos" / "annotations"
ORACLE_CLIPS = OUT / "oracle_clips.jsonl"

TYPES = ["head-on", "rear-end", "t-bone", "sideswipe", "single"]
VEHICLE_TAGS = {14: "car", 15: "truck", 16: "bus", 18: "motorcycle", 29: "van"}  # CARLA semantic tags
TAG_NAMES = {12: "pedestrian", 13: "rider", 14: "car", 15: "truck", 16: "bus", 17: "train", 18: "motorcycle",
             19: "bicycle", 20: "static", 21: "dynamic", 22: "other", 29: "van"}
# fixed rule constants (PLAN.txt)
WINDOW_S, MIN_FRAMES, STATIONARY_FRAC = 1.0, 5, 0.10
HEAD_ON_DEG, TBONE_DEG, COS_REAR = 135.0, 45.0, 0.7
FALLBACK = "rear-end"


def fail(msg):
    sys.exit(f"ERROR: {msg}")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_plan():
    for p, h in ((PLAN, PLAN_SHA), (TRACKER_YAML, TRACKER_SHA)):
        if not p.is_file() or sha(p) != h:
            fail(f"{p.name} missing or changed since pre-registration (sha256 differs)")


def refuse(*paths):
    for p in paths:
        if Path(p).exists():
            fail(f"{p} exists; refusing to overwrite")


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def rcsv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def norm(p):
    return p.replace("\\", "/")


# ------------------------------------------------------------------ shared rules (Parts A and B)

def point(b):
    """Bottom-centre of a box (x1, y1, x2, y2)."""
    return ((b[0] + b[2]) / 2.0, float(b[3]))


def angle_deg(u, v):
    nu, nv = math.hypot(*u), math.hypot(*v)
    if nu == 0 or nv == 0:
        return None
    c = max(-1.0, min(1.0, (u[0] * v[0] + u[1] * v[1]) / (nu * nv)))
    return math.degrees(math.acos(c))


def motion(boxes, f_star, fps):
    """Heading of one vehicle over the last 1.0 s before contact. boxes: {frame: (x1, y1, x2, y2)} in pixels."""
    lo = max(0, f_star - int(round(WINDOW_S * fps)))
    fr = sorted(f for f in boxes if lo <= f <= f_star)
    rec = {"window": [lo, f_star], "n_frames": len(fr), "ok": len(fr) >= MIN_FRAMES}
    if not rec["ok"]:
        return rec
    b0, b1 = boxes[fr[0]], boxes[fr[-1]]
    p0, p1 = point(b0), point(b1)
    h = (p1[0] - p0[0], p1[1] - p0[1])
    disp, diag = math.hypot(*h), math.hypot(b1[2] - b1[0], b1[3] - b1[1])
    rec.update({"first": fr[0], "last": fr[-1], "point": [round(p1[0], 2), round(p1[1], 2)],
                "heading": [round(h[0], 3), round(h[1], 3)], "disp_px": round(disp, 3), "diag_px": round(diag, 3),
                "stationary": disp < STATIONARY_FRAC * diag})
    return rec


def classify(tracks, f_star, fps):
    """Type from the involved vehicles' boxes (a list of 0, 1 or 2 {frame: box} dicts), as PLAN.txt."""
    out = {"n_vehicles": len(tracks), "case": "", "failure": "", "theta": None, "phi": None, "abs_cos": None,
           "motions": []}

    def failed(reason):
        out.update(type=FALLBACK, case="failure", failure=reason)
        return out

    if len(tracks) == 0:
        return failed("no involved vehicle")
    if len(tracks) == 1:
        out.update(type="single", case="single")
        return out
    m = [motion(t, f_star, fps) for t in tracks[:2]]
    out["motions"] = m
    if not all(x["ok"] for x in m):
        return failed("too few frames")
    st = [x["stationary"] for x in m]
    p = [x["point"] for x in m]
    h = [x["heading"] for x in m]
    if all(st):
        return failed("both stationary")
    if not any(st):
        th = angle_deg(h[0], h[1])
        out["theta"] = th
        if th >= HEAD_ON_DEG:
            out.update(type="head-on", case="two moving")
        elif th >= TBONE_DEG:
            out.update(type="t-bone", case="two moving")
        else:
            d = (p[1][0] - p[0][0], p[1][1] - p[0][1])
            n0, n1 = math.hypot(*h[0]), math.hypot(*h[1])
            mean = (h[0][0] / n0 + h[1][0] / n1, h[0][1] / n0 + h[1][1] / n1)
            a = angle_deg(d, mean)
            if a is None:
                return failed("degenerate")
            c = abs(math.cos(math.radians(a)))
            out.update(abs_cos=c, type="rear-end" if c >= COS_REAR else "sideswipe", case="two moving")
        return out
    k = 0 if not st[0] else 1  # the mover
    v = (p[1 - k][0] - p[k][0], p[1 - k][1] - p[k][1])
    ph = angle_deg(h[k], v)
    if ph is None:
        return failed("degenerate")
    out["phi"] = ph
    if TBONE_DEG <= ph < HEAD_ON_DEG:
        out.update(type="t-bone", case="one stationary")
    else:
        c = abs(math.cos(math.radians(ph)))
        out.update(abs_cos=c, type="rear-end" if c >= COS_REAR else "sideswipe", case="one stationary")
    return out


# ------------------------------------------------------------------ Part A

def one_clip(args):
    p, m = args
    s = Path(p).stem
    ap = ANN_DIR / f"{s}.json" / f"{s}.json"
    if not ap.is_file():
        return None, f"{p}: annotation file missing ({ap})"
    try:
        d = json.loads(ap.read_text(encoding="utf-8"))
    except ValueError as e:
        return None, f"{p}: annotation JSON does not parse ({e})"
    nf, dur = int(m["no_frames"]), float(m["duration"])
    fps, af, off = nf / dur, int(m["accident_frame"]), int(m["annotations_start_offset"])
    c0 = d["collision"][0]
    it = int(c0["iteration"])
    if it - off != af:
        return None, f"TICK RULE FAILS: {p}: collision[0].iteration {it} != accident_frame {af} + offset {off}"
    base = {int(b["iteration"]): {o["id"]: o for o in b["objects"]} for b in d["base"]}
    ids = list(c0["ids"])
    tags = {}
    for i in ids:
        for t in sorted(base, key=lambda t: abs(t - it)):
            if i in base[t]:
                tags[i] = int(base[t][i]["tag"])
                break
    veh = [i for i in ids if tags.get(i) in VEHICLE_TAGS]
    lo = max(0, af - int(round(WINDOW_S * fps)))
    tracks = []
    for i in veh[:2]:
        boxes = {}
        for f in range(lo, af + 1):
            o = base.get(f + off, {}).get(i)
            if o is not None and o.get("2d_bbox"):
                (x1, y1), (x2, y2) = o["2d_bbox"]
                boxes[f] = (float(x1), float(y1), float(x2), float(y2))
        tracks.append(boxes)
    r = classify(tracks, af, fps)
    rec = {"rgb_path": p, "clip": s, "fps": fps, "contact_frame": af, "collision_tick": it,
           "actor_ids": ids, "actor_tags": [TAG_NAMES.get(tags[i], tags[i]) if i in tags else "never in base" for i in ids],
           "n_vehicle_actors": len(veh), "n_unknown_tag": sum(i not in tags for i in ids),
           "vehicle_ids_used": veh[:2], "pred_type": r.pop("type"), **r}
    return rec, None


def main():
    check_plan()
    refuse(ORACLE_CLIPS)
    meta = {norm(r["rgb_path"]): r for r in rcsv(META_SYN)}
    if len(meta) != 2211 or not all(p.startswith("synthetic_videos/") for p in meta):
        fail(f"{META_SYN.name}: expected 2211 synthetic clips")
    split = {norm(r["rgb_path"]) for r in rcsv(SPLIT)}
    if split != set(meta):
        fail("synthetic_split.csv and metadata-synthetic.csv list different clips")
    todo = [(p, meta[p]) for p in sorted(meta)]
    t0 = time.time()
    print(f"{now()} Part A oracle: {len(todo)} synthetic clips; plan sha256 {PLAN_SHA}", flush=True)
    recs, errs = [], []
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as ex:
        for k, (r, e) in enumerate(ex.map(one_clip, todo, chunksize=8), 1):
            (errs.append(e) if e else recs.append(r))
            if k % 250 == 0:
                print(f"{now()} {k}/{len(todo)} clips read ({time.time() - t0:.0f} s)", flush=True)
    if errs:
        for e in errs[:20]:
            print(e, flush=True)
        fail(f"{len(errs)} clips failed; nothing written")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(ORACLE_CLIPS, "x", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    print(f"{now()} wrote {ORACLE_CLIPS.relative_to(REPO)}: {len(recs)} clips in {time.time() - t0:.0f} s", flush=True)
    print("cases:", dict(Counter(r["case"] for r in recs)), flush=True)
    print("failures:", dict(Counter(r["failure"] for r in recs if r["failure"])), flush=True)
    print("vehicle actors per clip:", dict(Counter(r["n_vehicle_actors"] for r in recs)), flush=True)


if __name__ == "__main__":
    main()

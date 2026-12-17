"""Type model, option 4, VERSION 2: motion rules v2 on YOLO11x + ByteTrack tracks, as results/type_motion_v2/PLAN.txt
(refuses to run if its sha256 changed). SYNTHETIC ONLY. CPU only, no model. Run with .venv-ml. Never overwrites.

  --reference   fold 1 (REFERENCE ONLY: v2 was designed after seeing the fold-1 v1 errors): v2 on the saved v1 tracks
                results/type_motion/tracks.jsonl; writes fold1_reference.txt (v1 Part B, v2, v1 oracle, stage 3
                calibrated, majority side by side), fold1_v2_predictions.csv, fold1_confusion.png, fold1_theta_hist.png.
  --score       folds 0 and 2 (the clean test): v2 on results/type_motion_v2/tracks_f02.jsonl (type_motion_v2_track.py);
                writes predictions_f02.csv, metrics_f02.json, confusion_{f02,f0,f2}_{counts,rownorm}.csv,
                confusion_f02.png, theta_hist_f02.png, report.txt.
  --tracks FILE / --dry-out DIR   code tests only (other input file / output folder).
v2 does NOT use the QLoRA box. Contact frame t_c comes from the pair choice in t-hat +/- 1.0 s.
"""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import type_motion_oracle as O
import type_motion_score as MS
import type_vlm8b as T

OUT = O.REPO / "results" / "type_motion_v2"
PLAN = OUT / "PLAN.txt"
PLAN_SHA = "b0b169df88253789ec256f5b741c870dccd6381eb4bbfe344f8f623c39729133"
V1_TRACKS = O.OUT / "tracks.jsonl"
V1_TRACK_PRED = O.OUT / "track_predictions.csv"
V1_ORACLE_PRED = O.OUT / "oracle_predictions.csv"
F02_TRACKS = OUT / "tracks_f02.jsonl"
DINO = O.REPO / "results" / "type_dinov2" / "predictions_checks.csv"
TYPES = O.TYPES
# fixed constants (PLAN.txt)
MOVE_FRAC, MOVE_SPAN_S, PAIR_S, GAP_MAX = 0.25, 1.0, 1.0, 0.5
HEAD_FROM_S, HEAD_TO_S, MIN_FRAMES, COS_REAR = 1.5, 0.25, 5, 0.7
THETA_HEAD, THETA_TB = 135.0, 45.0
PHI_REAR_LO, PHI_TB_LO, PHI_TB_HI, PHI_REAR_HI = 25.0, 45.0, 135.0, 155.0
FALLBACK = "rear-end"


def check_plan():
    O.check_plan()  # v1 plan and tracker yaml unchanged
    if not PLAN.is_file() or O.sha(PLAN) != PLAN_SHA:
        O.fail(f"{PLAN} missing or changed since pre-registration")


def diag(b):
    return math.hypot(b[2] - b[0], b[3] - b[1])


def edge_gap(a, b):
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return math.hypot(dx, dy)


def dist(p, q):
    return math.hypot(q[0] - p[0], q[1] - p[1])


def track_info(rows, fps):
    """Rule 1: moving if two frames <= 1.0 s apart have points >= 0.25 x median diagonal apart."""
    boxes = {int(r[0]): tuple(r[1:5]) for r in rows}
    fr = sorted(boxes)
    pts = {f: O.point(boxes[f]) for f in fr}
    med = float(np.median([diag(boxes[f]) for f in fr]))
    span = int(round(MOVE_SPAN_S * fps))
    qual_b = []
    for j, fb in enumerate(fr):
        for i in range(j - 1, -1, -1):
            if fb - fr[i] > span:
                break
            if dist(pts[fr[i]], pts[fb]) >= MOVE_FRAC * med:
                qual_b.append(fb)
                break
    return {"boxes": boxes, "frames": fr, "pts": pts, "med_diag": med, "moving": bool(qual_b), "qual_b": qual_b}


def choose_pair(info, f_hat, f0, f1, fps):
    r = int(round(PAIR_S * fps))
    lo, hi = max(f0, f_hat - r), min(f1, f_hat + r)
    ids = sorted(info, key=int)
    inr = {t: {f: b for f, b in info[t]["boxes"].items() if lo <= f <= hi} for t in ids}
    best = None
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            ta, tb = ids[i], ids[j]
            if not (info[ta]["moving"] or info[tb]["moving"]):
                continue
            common = sorted(set(inr[ta]) & set(inr[tb]))
            g_best, f_best = None, None
            for f in common:
                A, B = inr[ta][f], inr[tb][f]
                md = (diag(A) + diag(B)) / 2
                g = edge_gap(A, B) / md if md > 0 else math.inf
                if g_best is None or g < g_best:  # strict: keeps the earliest frame of the smallest gap
                    g_best, f_best = g, f
            if g_best is None:
                continue
            key = (g_best, abs(f_best - f_hat), f_best, int(ta), int(tb))
            if best is None or key < best[0]:
                best = (key, ta, tb)
    n_moving_range = sum(1 for t in ids if info[t]["moving"] and inr[t])
    return best, n_moving_range


def member(inf, t_c, f0, fps):
    """Rule 3: heading of a pair member, or stationary, or failure."""
    if not inf["moving"]:
        return {"state": "stationary", "how": "parked"}
    lo, hi = max(f0, t_c - int(round(HEAD_FROM_S * fps))), t_c - int(round(HEAD_TO_S * fps))
    S = [f for f in inf["frames"] if lo <= f <= hi]
    if len(S) < MIN_FRAMES:
        return {"state": "fail", "how": "too few frames", "n_span": len(S)}
    p0, p1 = inf["pts"][S[0]], inf["pts"][S[-1]]
    h = (p1[0] - p0[0], p1[1] - p0[1])
    if math.hypot(*h) >= MOVE_FRAC * inf["med_diag"]:
        return {"state": "heading", "how": "moving at contact", "heading": h, "n_span": len(S)}
    bs = [b for b in inf["qual_b"] if b <= t_c]
    if bs:
        b = bs[-1]
        a = next(f for f in inf["frames"] if f >= b - int(round(MOVE_SPAN_S * fps)))
        pa, pb = inf["pts"][a], inf["pts"][b]
        return {"state": "heading", "how": "moved earlier", "heading": (pb[0] - pa[0], pb[1] - pa[1]),
                "n_span": len(S), "moved_frames": [a, b]}
    return {"state": "stationary", "how": "moved only after contact", "n_span": len(S)}


def classify_v2(rec):
    fps, f0, f1, fh = float(rec["fps"]), int(rec["f_start"]), int(rec["f_end"]), int(rec["f_hat"])
    info = {t: track_info(rows, fps) for t, rows in rec["tracks"].items() if rows}
    out = {"n_tracks": len(info), "n_moving": sum(v["moving"] for v in info.values()), "case": "", "failure": "",
           "theta": None, "phi": None, "abs_cos": None, "gap": None, "t_c": None, "tc_minus_fhat": None,
           "track_ids": [], "member_how": [], "n_moved_earlier": 0, "n_stationary_members": None}

    def failed(reason):
        out.update(type=FALLBACK, case="failure", failure=reason)
        return out

    best, nmov = choose_pair(info, fh, f0, f1, fps)
    out["n_moving_in_pair_range"] = nmov
    if best is not None:
        out["gap"] = best[0][0]
    if best is None or best[0][0] > GAP_MAX:
        if nmov == 1:
            out.update(type="single", case="single")
            return out
        return failed("no close pair")
    _, ta, tb = best
    t_c = best[0][2]
    out.update(t_c=t_c, tc_minus_fhat=t_c - fh, track_ids=[int(ta), int(tb)])
    ms = [member(info[ta], t_c, f0, fps), member(info[tb], t_c, f0, fps)]
    out["member_how"] = [m["how"] for m in ms]
    out["n_moved_earlier"] = sum(m["how"] == "moved earlier" for m in ms)
    if any(m["state"] == "fail" for m in ms):
        return failed("too few frames")
    out["n_stationary_members"] = sum(m["state"] == "stationary" for m in ms)
    pts = [info[ta]["pts"][t_c], info[tb]["pts"][t_c]]
    hs = [m.get("heading") for m in ms]
    if all(h is None for h in hs):
        return failed("both stationary")
    if all(h is not None for h in hs):
        th = O.angle_deg(hs[0], hs[1])
        if th is None:
            return failed("degenerate")
        out["theta"] = th
        if th >= THETA_HEAD:
            out.update(type="head-on", case="two moving")
        elif th >= THETA_TB:
            out.update(type="t-bone", case="two moving")
        else:
            d = (pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
            n0, n1 = math.hypot(*hs[0]), math.hypot(*hs[1])
            m = (hs[0][0] / n0 + hs[1][0] / n1, hs[0][1] / n0 + hs[1][1] / n1)
            a = O.angle_deg(d, m)
            if a is None:
                return failed("degenerate")
            c = abs(math.cos(math.radians(a)))
            out.update(abs_cos=c, type="rear-end" if c >= COS_REAR else "sideswipe", case="two moving")
        return out
    k = 0 if hs[0] is not None else 1
    v = (pts[1 - k][0] - pts[k][0], pts[1 - k][1] - pts[k][1])
    ph = O.angle_deg(hs[k], v)
    if ph is None:
        return failed("degenerate")
    out["phi"] = ph
    if ph < PHI_REAR_LO or ph > PHI_REAR_HI:
        t = "rear-end"
    elif PHI_TB_LO <= ph <= PHI_TB_HI:
        t = "t-bone"
    else:
        t = "sideswipe"
    out.update(type=t, case="one stationary")
    return out


def apply_all(recs):
    rows = []
    for r in recs:
        c = classify_v2(r)
        rows.append({"rgb_path": r["rgb_path"], "motion_v2": c.pop("type"), **{k: (json.dumps(v) if isinstance(v, list)
                                                                                     else v) for k, v in c.items()}})
    return pd.DataFrame(rows)


def read_tracks(path, expect):
    recs = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    got = [r["rgb_path"] for r in recs]
    if len(set(got)) != len(got) or set(got) != set(expect):
        O.fail(f"{Path(path).name}: must hold each of the {len(expect)} expected clips once (has {len(recs)})")
    return recs


def detail_lines(D):
    L = ["  case by true type (single / two moving / one stationary / failure):"]
    for t in TYPES:
        s = D[D["type"] == t]
        if len(s):
            c = s["case"].value_counts()
            L.append(f"    {t:<10} n {len(s):>5}:  " + " / ".join(str(int(c.get(k, 0))) for k in
                                                              ("single", "two moving", "one stationary", "failure")))
    f = D.loc[D["case"] == "failure", "failure"].value_counts()
    L.append(f"  failures (fallback {FALLBACK}, counted as failures): {int((D['case'] == 'failure').sum())} = "
             + (", ".join(f"{k} {int(v)}" for k, v in f.items()) or "none"))
    hows = Counter(h for v in D["member_how"] for h in json.loads(v))
    L.append("  pair members by heading source: " + ", ".join(f"{k} {v}" for k, v in hows.most_common()))
    L.append(f"  clips with a 'moved earlier' member: {int((D['n_moved_earlier'] > 0).sum())} (members: "
             f"{int(D['n_moved_earlier'].sum())}); clips with one stationary member: "
             f"{int((D['n_stationary_members'] == 1).sum())}; both stationary: {int((D['n_stationary_members'] == 2).sum())}")
    g = D["gap"].dropna()
    L.append(f"  chosen pair gap: median {g.median():.3f}; 0 (overlap) in {int((g == 0).sum())}; above {GAP_MAX} in "
             f"{int((g > GAP_MAX).sum())}; no pair at all in {int(D['gap'].isna().sum())}")
    tc = D["tc_minus_fhat"].dropna()
    if len(tc):
        L.append(f"  t_c - f-hat (frames, 20 fps): median {tc.median():.0f}, 10% {tc.quantile(0.1):.0f}, 90% "
                 f"{tc.quantile(0.9):.0f}")
    L.append(f"  tracks per clip median {D['n_tracks'].median():.0f}; moving tracks per clip median {D['n_moving'].median():.0f}")
    tm = D[D["case"] == "two moving"]
    if len(tm):
        L.append("  theta (two moving) median by true type: " + ", ".join(
            f"{t} {tm.loc[tm['type'] == t, 'theta'].median():.1f}" for t in TYPES if (tm["type"] == t).any()))
    return L


def set_block(D, models, label):
    res = {m: MS.score(D["type"], D[m], D["scenario_id"]) for m in models}
    L = [f"== {label}: {len(D)} clips, {D['scenario_id'].nunique()} scenarios ==", *MS.table_lines(res, models),
         f"  motion_v2 macro over the 4 two-vehicle types (secondary): {MS.f3(res['motion_v2']['macro_two_vehicle_types'])}",
         "  success rule (macro > 0.20 and scenario 95% lower end > 0.20):", *MS.success_lines(res, models),
         "  answer distribution: " + "; ".join(f"{m}: " + ", ".join(f"{t} {v}" for t, v in
                                                                 res[m]["answer_distribution"].items()) for m in models[:2]),
         "  confusion (motion_v2; rows true, columns predicted):", *MS.cm_lines(res["motion_v2"]), *detail_lines(D)]
    return res, L


def split_lines(D, models):
    L = ["  split by t* inside window A (accuracy / macro):"]
    out = {}
    for val, s in D.groupby("t_star_inside"):
        out[str(val)] = {m: MS.S2.metrics(MS.S2.enc(s["type"]), MS.S2.enc(s[m])) for m in models}
        L.append(f"    t_star_inside {val} (n {len(s)}): " + "; ".join(
            f"{m} {out[str(val)][m]['accuracy']:.3f} / {out[str(val)][m]['macro_accuracy']:.3f}" for m in models))
    return out, L


def head(title):
    return [title, f"Written {O.now()} by type_motion_v2.py. v2 PLAN.txt sha256 {PLAN_SHA} (checked).",
            "SYNTHETIC ONLY: no real clip, label or metadata file was opened. No earlier file or result was changed.", ""]


def reference(out, tracks_path):
    files = [out / n for n in ("fold1_reference.txt", "fold1_v2_predictions.csv", "fold1_confusion.png",
                               "fold1_theta_hist.png", "fold1_metrics.json")]
    O.refuse(*files)
    v1 = pd.read_csv(V1_TRACK_PRED)
    recs = read_tracks(tracks_path, set(v1["rgb_path"]))
    P = apply_all(recs)
    orc = pd.read_csv(V1_ORACLE_PRED)[["rgb_path", "motion_oracle"]]
    D = v1[["rgb_path", "scenario_id", "type", "t_star_inside", "motion_track", "stage3_calibrated",
            "majority_scenario_folds"]].rename(columns={"motion_track": "motion_v1_track"})
    D = D.merge(orc, on="rgb_path", validate="1:1").rename(columns={"motion_oracle": "motion_v1_oracle"})
    D = D.merge(P, on="rgb_path", validate="1:1").sort_values("rgb_path").reset_index(drop=True)
    models = ["motion_v2", "motion_v1_track", "motion_v1_oracle", "stage3_calibrated", "majority_scenario_folds"]
    res, B = set_block(D, models, "FOLD 1 (REFERENCE ONLY; v2 designed after seeing these v1 errors)")
    sp, SL = split_lines(D, models)
    D.to_csv(files[1], index=False)
    files[4].write_text(json.dumps({"plan_sha256": PLAN_SHA, "models": res, "split_t_star_inside": sp}, indent=1),
                        encoding="utf-8")
    MS.plot_cms([("v2, fold 1 (reference)", res["motion_v2"]), ("v1 Part B, fold 1", res["motion_v1_track"])],
                files[2], "cell: count / row-normalised rate (colour = rate). Same saved v1 tracks; v2 rules vs v1 rules.")
    MS.plot_angles(D, files[3], "v2 on the fold-1 v1 tracks (reference): angles by true type")
    r2, r1 = res["motion_v2"], res["motion_v1_track"]
    L = head("TYPE OPTION 4, v2 RULES: FOLD-1 REFERENCE (v1 vs v2 on the same saved tracks)")
    L += ["Fold 1 is a REFERENCE ONLY: v2 was designed after seeing the fold-1 v1 Part B errors. The clean test is folds 0 "
          "and 2 (report.txt).",
          "Tracks: results/type_motion/tracks.jsonl (755 clips; v1 run: YOLO11x + ByteTrack, t-hat +/- 2 s). They hold "
          "every tracked box of the 4 classes in the window, which is all v2 needs, so no fold-1 tracker rerun was needed.",
          "", "SIDE BY SIDE (fold 1, 755 clips)",
          f"  {'':<24}{'v1 Part B':>12}{'v2':>12}",
          f"  {'accuracy':<24}{r1['accuracy']:>12.3f}{r2['accuracy']:>12.3f}",
          f"  {'macro accuracy':<24}{r1['macro_accuracy']:>12.3f}{r2['macro_accuracy']:>12.3f}",
          f"  {'scenario 95% interval':<24}{MS.ci(r1['bootstrap_scenario']):>12}  {MS.ci(r2['bootstrap_scenario'])}",
          "  " + f"{'recall':<24}" + " ".join(f"{t}" for t in TYPES),
          f"  {'  v1 Part B':<24}" + " / ".join(MS.f3(r1["recall"].get(t)) for t in TYPES),
          f"  {'  v2':<24}" + " / ".join(MS.f3(r2["recall"].get(t)) for t in TYPES),
          f"  {'failures (fallback)':<24}{int((pd.read_csv(V1_TRACK_PRED)['case'] == 'failure').sum()):>12}"
          f"{int((D['case'] == 'failure').sum()):>12}",
          f"  same answer v1 vs v2: {int((D['motion_v1_track'] == D['motion_v2']).sum())} of {len(D)}", "", *B, "", *SL, "",
          "Files: fold1_v2_predictions.csv, fold1_metrics.json, fold1_confusion.png, fold1_theta_hist.png.",
          MS.CAVEAT_B]
    files[0].write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def f02_clips():
    man = pd.read_csv(T.MANIFEST)
    man = man[(man["window"] == "A") & man["fold"].isin([0, 2])].copy()
    man["rgb_path"] = man["rgb_path"].str.replace("\\", "/", regex=False)
    if len(man) != 1456 or man["rgb_path"].duplicated().any() or not man["rgb_path"].str.startswith("synthetic_videos/").all():
        O.fail("expected 1,456 distinct synthetic fold-0 / fold-2 window-A clips")
    return man.sort_values("rgb_path").reset_index(drop=True)


def score_f02(out, tracks_path):
    names = ["predictions_f02.csv", "metrics_f02.json", "confusion_f02.png", "theta_hist_f02.png", "report.txt"]
    files = {n: out / n for n in names}
    O.refuse(*files.values(), *[out / f"confusion_{s}_{k}.csv" for s in ("f02", "f0", "f2") for k in ("counts", "rownorm")])
    man = f02_clips()
    recs = read_tracks(tracks_path, set(man["rgb_path"]))
    P = apply_all(recs)
    d = pd.read_csv(DINO)
    maj = d[(d["split"] == "scenario_folds") & d["test_group"].astype(str).isin(["0", "2"])][["rgb_path", "majority_type"]]
    maj = maj.rename(columns={"majority_type": "majority_scenario_folds"})
    orc = pd.read_csv(V1_ORACLE_PRED)[["rgb_path", "motion_oracle"]].rename(columns={"motion_oracle": "motion_v1_oracle"})
    D = man[["rgb_path", "fold", "scenario_id", "type", "t_star_inside"]]
    for x in (P, maj, orc):
        D = D.merge(x, on="rgb_path", how="left", validate="1:1")
    if D[["motion_v2", "majority_scenario_folds", "motion_v1_oracle"]].isna().any().any():
        O.fail("a comparison does not cover all 1,456 clips")
    D = D.sort_values("rgb_path").reset_index(drop=True)
    models = ["motion_v2", "motion_v1_oracle", "majority_scenario_folds"]
    L = head("TYPE OPTION 4, v2 RULES: CLEAN TEST ON FOLDS 0 AND 2 (YOLO11x + ByteTrack, window A, t-hat)")
    L += [f"Inputs: {Path(tracks_path).name} ({len(recs)} clips; type_motion_v2_track.py), the manifest (true type, "
          "scenario, fold, t_star_inside), the v1 oracle predictions, the scenario-fold majority answer.",
          "Folds 0 and 2 were never used for any motion-rule design (v1 or v2). Fold 1 is only a reference "
          "(fold1_reference.txt).", ""]
    res = {}
    for key, lab, sub in (("f02", "FOLDS 0 + 2 (CLEAN TEST, PRIMARY)", D), ("f0", "FOLD 0 ALONE (secondary)", D[D["fold"] == 0]),
                          ("f2", "FOLD 2 ALONE (secondary)", D[D["fold"] == 2])):
        r, B = set_block(sub, models, lab)
        res[key] = r
        MS.write_cm(r["motion_v2"], f"confusion_{key}", out)
        L += B
        if key == "f02":
            sp, SL = split_lines(sub, models)
            res["f02_split_t_star_inside"] = sp
            L += SL
        L.append("")
    D.to_csv(files["predictions_f02.csv"], index=False)
    files["metrics_f02.json"].write_text(json.dumps({"plan_sha256": PLAN_SHA, "results": res}, indent=1), encoding="utf-8")
    MS.plot_cms([("v2, folds 0 + 2 (clean test)", res["f02"]["motion_v2"]), ("v2, fold 0", res["f0"]["motion_v2"]),
                 ("v2, fold 2", res["f2"]["motion_v2"])], files["confusion_f02.png"],
                "cell: count / row-normalised rate (colour = rate). YOLO11x + ByteTrack tracks, window A (t-hat +/- 2 s).")
    MS.plot_angles(D, files["theta_hist_f02.png"], "v2, folds 0 + 2 (clean test): angles by true type")
    L += ["Files: predictions_f02.csv, metrics_f02.json, confusion_{f02,f0,f2}_{counts,rownorm}.csv, confusion_f02.png, "
          "theta_hist_f02.png.",
          "Caveats (PLAN.txt): synthetic only; image-plane angles depend on the camera view; t-hat can be far from t*; "
          "folds 0 + 2 have 9 scenarios, each one type, so the scenario interval is wide."]
    files["report.txt"].write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--reference", action="store_true")
    g.add_argument("--score", action="store_true")
    ap.add_argument("--tracks", default=None)
    ap.add_argument("--dry-out", default=None)
    a = ap.parse_args()
    check_plan()
    out = Path(a.dry_out) if a.dry_out else OUT
    out.mkdir(parents=True, exist_ok=True)
    if a.reference:
        reference(out, Path(a.tracks) if a.tracks else V1_TRACKS)
    else:
        score_f02(out, Path(a.tracks) if a.tracks else F02_TRACKS)


if __name__ == "__main__":
    main()

"""Type model, option 4, SCORE: motion rules from vehicle tracks, as results/type_motion/PLAN.txt. SYNTHETIC ONLY.
CPU only, no model. Run with .venv-ml. Never overwrites (refuses if an output exists).

  --part a   oracle: results/type_motion/oracle_clips.jsonl (2,211 clips, from type_motion_oracle.py); scored on all
             2,211 clips and on fold 1 alone; writes oracle_* and oracle_report.txt.
  --part b   detector: results/type_motion/tracks.jsonl (755 fold-1 window-A clips, from type_motion_track.py);
             selects the involved tracks near the QLoRA epoch-1 box centre at t-hat, applies the same rules, compares
             with stage 3 calibrated, stage 2, QLoRA epoch 1 and the majority on the same clips; writes track_* and
             track_report.txt.
  --dry-out DIR  write the outputs to DIR instead of results/type_motion (for code tests on fake inputs only)
  --tracks FILE  read the tracks from FILE instead of results/type_motion/tracks.jsonl (code tests only)

Metrics and bootstraps are the functions of type_vlm8b_stage2_score.py (macro over the true types present; scenario and
clip bootstraps, 2,000 draws, numpy default_rng(0)); success rule: macro > 0.20 and scenario 95% lower end > 0.20.
"""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import type_motion_oracle as O
import type_vlm8b as T
import type_vlm8b_stage2_score as S2

TYPES = O.TYPES
TWO_VEHICLE = ["head-on", "rear-end", "t-bone", "sideswipe"]
REACH_FACTOR = 1.5  # PLAN.txt: second track kept if within 1.5 diagonals of A's box
STAGE3_PRED = T.OUT / "stage3_predictions.csv"
CAVEAT_B = ("Caveats (PLAN.txt): synthetic only; image-plane rules depend on the camera view; Part B uses t-hat, not t* "
            "(fold 1: |t-hat - t*| median 0.46 s, 25% of clips > 3.9 s); fold 1 has 5 scenarios, each one type, so the "
            "scenario interval is wide.")


def f3(v):
    return S2.f3(v)


def ci(b):
    return f"[{b['ci95'][0]:.3f}, {b['ci95'][1]:.3f}]"


def score(y_str, p_str, scen):
    y, p = S2.enc(pd.Series(list(y_str))), S2.enc(pd.Series(list(p_str)))
    r = S2.metrics(y, p)
    r["bootstrap_scenario"] = S2.boot_scenario(y, p, np.asarray(scen))
    r["bootstrap_clip"] = S2.boot_clip(y, p)
    r["success"] = bool(r["macro_accuracy"] > 0.20 and r["bootstrap_scenario"]["ci95"][0] > 0.20)
    r["answer_distribution"] = {t: int((p == i).sum()) for i, t in enumerate(TYPES)}
    two = [r["recall"][t] for t in TWO_VEHICLE if t in r["recall"]]
    r["macro_two_vehicle_types"] = float(np.mean(two)) if two else None
    return r


def majority_of(types):
    c = Counter(types)
    return max(TYPES, key=lambda t: (c.get(t, 0), -TYPES.index(t)))


def table_lines(res, models):
    L = [f"  {'model':<26}{'n':>5}  {'acc':>6} {'macro':>6}  {'scenario 95%':<17}{'clip 95%':<17}"
         f"recall {' / '.join(TYPES)}"]
    for m in models:
        r = res[m]
        L.append(f"  {m:<26}{r['n']:>5}  {r['accuracy']:6.3f} {r['macro_accuracy']:6.3f}  "
                 f"{ci(r['bootstrap_scenario']):<17}{ci(r['bootstrap_clip']):<17}"
                 + " / ".join(f3(r["recall"].get(t)) for t in TYPES))
    return L


def success_lines(res, models):
    L = []
    for m in models:
        r, b = res[m], res[m]["bootstrap_scenario"]
        L.append(f"  {m}: macro {r['macro_accuracy']:.3f}; scenario 95% {ci(b)} ({b['n_units']} scenarios); clip 95% "
                 f"{ci(r['bootstrap_clip'])}; RESULT: {'SUCCESS' if r['success'] else 'NOT MET'} (macro "
                 f"{'above' if r['macro_accuracy'] > 0.20 else 'not above'} 0.20; scenario interval "
                 f"{'excludes' if b['ci95'][0] > 0.20 else 'does not exclude'} 0.20)")
    return L


def cm_lines(r, indent="    "):
    c = np.array(r["confusion"])[:, :5]
    L = [indent + f"{'true \\ pred':<14}" + "".join(f"{t:>11}" for t in TYPES) + f"{'n':>7}"]
    for i, t in enumerate(TYPES):
        if c[i].sum():
            L.append(indent + f"{t:<14}" + "".join(f"{int(v):>11}" for v in c[i]) + f"{int(c[i].sum()):>7}")
    return L


def write_cm(r, stem, out):
    c = np.array(r["confusion"])[:, :5]
    keep = [i for i in range(5) if c[i].sum()]
    cnt = pd.DataFrame(c[keep], index=[TYPES[i] for i in keep], columns=TYPES)
    cnt.index.name = "true"
    cnt.to_csv(out / f"{stem}_counts.csv")
    (cnt.div(cnt.sum(axis=1), axis=0)).round(4).to_csv(out / f"{stem}_rownorm.csv")


def plot_cms(panels, path, foot):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(panels), figsize=(6.6 * len(panels), 4.9), dpi=150, squeeze=False)
    for ax, (title, r) in zip(axes[0], panels):
        c = np.array(r["confusion"], float)[:, :5]
        keep = [i for i in range(5) if c[i].sum()]
        c = c[keep]
        rn = c / c.sum(1, keepdims=True)
        ax.imshow(rn, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(c.shape[0]):
            for j in range(5):
                ax.text(j, i, f"{int(c[i, j])}\n{rn[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                        color="white" if rn[i, j] > 0.55 else "#1a1a1a")
        ax.set_xticks(range(5), [f"pred\n{t}" for t in TYPES], fontsize=8.5)
        ax.set_yticks(range(len(keep)), [f"true {TYPES[i]} (n={int(c[k].sum())})" for k, i in enumerate(keep)],
                      fontsize=8.5)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(-.5, 5), minor=True)
        ax.set_yticks(np.arange(-.5, len(keep)), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0)
        ax.set_title(f"{title}\nacc {r['accuracy']:.3f}, macro {r['macro_accuracy']:.3f}", fontsize=9.5, loc="left")
    fig.text(0.01, 0.01, foot, fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def plot_angles(D, path, title):
    """Small multiples: rows = true types present; left theta (two moving), right phi (one stationary)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [t for t in TYPES if ((D["type"] == t) & D["case"].isin(["two moving", "one stationary"])).any()]
    bins = np.arange(0, 181, 7.5)
    fig, axes = plt.subplots(len(rows), 2, figsize=(10, 1.75 * len(rows) + 0.9), dpi=150, sharex=True, squeeze=False)
    for i, t in enumerate(rows):
        for j, (col, case, lab) in enumerate((("theta", "two moving", "theta: angle between the two headings"),
                                              ("phi", "one stationary", "phi: mover heading vs vector to the stationary"))):
            ax = axes[i, j]
            v = D.loc[(D["type"] == t) & (D["case"] == case), col].dropna().to_numpy(float)
            ax.hist(v, bins=bins, color="#3b6fb6", edgecolor="white", linewidth=0.6)
            for x in (45, 135):
                ax.axvline(x, color="#888888", linewidth=1, linestyle="--")
            ax.set_xlim(0, 180)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8)
            ax.text(0.99, 0.92, f"true {t}: n = {len(v)}", transform=ax.transAxes, ha="right", va="top", fontsize=8.5)
            if i == 0:
                ax.set_title(lab, fontsize=9, loc="left")
            if i == len(rows) - 1:
                ax.set_xlabel("degrees (dashed: rule bands at 45 and 135)", fontsize=8.5)
            if j == 0:
                ax.set_ylabel("clips", fontsize=8.5)
    fig.suptitle(title, fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def detail_lines(D, pred_col):
    L = ["  case by true type (single / two moving / one stationary / failure):"]
    for t in TYPES:
        s = D[D["type"] == t]
        if len(s):
            c = s["case"].value_counts()
            L.append(f"    {t:<10} n {len(s):>5}:  " + " / ".join(f"{int(c.get(k, 0))}" for k in
                                                              ("single", "two moving", "one stationary", "failure")))
    f = D.loc[D["case"] == "failure", "failure"].value_counts()
    L.append(f"  failures (fallback {O.FALLBACK}, counted as failures): {int((D['case'] == 'failure').sum())} = "
             + (", ".join(f"{k} {int(v)}" for k, v in f.items()) or "none"))
    st = D[D["case"].isin(["two moving", "one stationary", "failure"]) & D["n_stationary"].notna()]
    L.append(f"  stationary vehicles (clips with both motions measured, n {len(st)}): 0 stationary "
             f"{int((st['n_stationary'] == 0).sum())}, 1 stationary {int((st['n_stationary'] == 1).sum())}, both "
             f"{int((st['n_stationary'] == 2).sum())}")
    os_ = D[D["case"] == "one stationary"]
    L.append(f"  one-stationary answers: " + ", ".join(f"{k} {int(v)}" for k, v in os_[pred_col].value_counts().items()))
    tm = D[D["case"] == "two moving"]
    L.append(f"  two-moving answers: " + ", ".join(f"{k} {int(v)}" for k, v in tm[pred_col].value_counts().items()))
    L.append("  theta (two moving) median by true type: " + ", ".join(
        f"{t} {tm.loc[tm['type'] == t, 'theta'].median():.1f}" for t in TYPES if (tm["type"] == t).any()))
    return L


def flatten(rec):
    m = rec.get("motions") or []
    out = {"case": rec["case"], "failure": rec["failure"], "n_vehicles": rec["n_vehicles"], "theta": rec["theta"],
           "phi": rec["phi"], "abs_cos": rec["abs_cos"]}
    for k in range(2):
        x = m[k] if k < len(m) else {}
        out[f"v{k + 1}_frames"] = x.get("n_frames")
        out[f"v{k + 1}_stationary"] = x.get("stationary")
        out[f"v{k + 1}_disp_px"] = x.get("disp_px")
        out[f"v{k + 1}_diag_px"] = x.get("diag_px")
    ok = len(m) == 2 and all(x.get("ok") for x in m)
    out["n_stationary"] = sum(bool(x["stationary"]) for x in m) if ok else None
    return out


def header(title, plan_sha):
    return [title, f"Written {O.now()} by type_motion_score.py. PLAN.txt sha256 {plan_sha} (checked).",
            "SYNTHETIC ONLY: no real clip, label or metadata file was opened. No earlier file or result was changed.", ""]


# ------------------------------------------------------------------ Part A

def part_a(out):
    files = {k: out / v for k, v in {"pred": "oracle_predictions.csv", "met": "oracle_metrics.json",
                                     "png": "oracle_confusion.png", "hist": "oracle_theta_hist.png",
                                     "rep": "oracle_report.txt"}.items()}
    cms = [out / f"oracle_confusion_{s}_{k}.csv" for s in ("all", "fold1") for k in ("counts", "rownorm")]
    O.refuse(*files.values(), *cms)
    recs = [json.loads(l) for l in O.ORACLE_CLIPS.read_text(encoding="utf-8").splitlines() if l.strip()]
    meta = {O.norm(r["rgb_path"]): r for r in O.rcsv(O.META_SYN)}
    split = {O.norm(r["rgb_path"]): r for r in O.rcsv(O.SPLIT)}
    paths = [r["rgb_path"] for r in recs]
    if len(recs) != 2211 or len(set(paths)) != 2211 or set(paths) != set(meta):
        O.fail("oracle_clips.jsonl must hold each of the 2,211 synthetic clips once")
    rows = []
    for r in recs:
        p = r["rgb_path"]
        rows.append({"rgb_path": p, "scenario_id": split[p]["scenario_id"], "val_fold": int(split[p]["val_fold"]),
                     "type": meta[p]["type"], "motion_oracle": r["pred_type"], "n_vehicle_actors": r["n_vehicle_actors"],
                     "n_unknown_tag": r["n_unknown_tag"], "actor_tags": json.dumps(r["actor_tags"]), **flatten(r)})
    D = pd.DataFrame(rows).sort_values("rgb_path").reset_index(drop=True)
    if not D["type"].isin(TYPES).all():
        O.fail("unknown true type in metadata")
    res = {}
    for name, sub in (("all", D), ("fold1", D[D["val_fold"] == 1])):
        maj = majority_of(sub["type"])
        sub = sub.assign(majority=maj)
        res[name] = {"n": len(sub), "n_scenarios": int(sub["scenario_id"].nunique()), "majority_type": maj,
                     "models": {m: score(sub["type"], sub[m], sub["scenario_id"]) for m in ("motion_oracle", "majority")}}
        write_cm(res[name]["models"]["motion_oracle"], f"oracle_confusion_{name}", out)
    if res["fold1"]["n"] != 755:
        O.fail(f"fold 1 has {res['fold1']['n']} clips, expected 755")
    D.to_csv(files["pred"], index=False)
    files["met"].write_text(json.dumps({"plan_sha256": O.PLAN_SHA, "results": res}, indent=1), encoding="utf-8")
    plot_cms([("Part A oracle, all 2,211 clips", res["all"]["models"]["motion_oracle"]),
              ("Part A oracle, fold 1 (755 clips)", res["fold1"]["models"]["motion_oracle"])], files["png"],
             "cell: count / row-normalised rate (colour = rate). Simulator 2D boxes and colliding actor ids; contact = t*.")
    plot_angles(D, files["hist"], "Part A oracle, all 2,211 clips: angles by true type")
    L = header("TYPE OPTION 4, PART A: MOTION RULES ON THE SIMULATOR'S OWN BOXES (ORACLE)", O.PLAN_SHA)
    L += ["Inputs: oracle_clips.jsonl (type_motion_oracle.py), metadata-synthetic.csv (true type), synthetic_split.csv "
          "(scenario_id, val_fold). Contact = t* (accident_frame); window = the last 1.0 s (21 frames at 20 fps).",
          "Involved vehicles = colliding actors (collision[0].ids) with a vehicle tag (car, truck, bus, motorcycle, van).",
          "DISCLOSED in PLAN.txt: in the oracle 'single' is decided by the actor tags (single clips have one vehicle + a "
          "'dynamic' object), so the 4 two-vehicle types are the real test; their macro is given as a secondary number.", ""]
    for name, lab in (("all", "ALL 2,211 CLIPS"), ("fold1", "FOLD 1 ALONE (755 clips)")):
        R = res[name]
        sub = D if name == "all" else D[D["val_fold"] == 1]
        m = R["models"]
        L += [f"== {lab}; {R['n_scenarios']} scenarios; majority type of these clips: {R['majority_type']} ==",
              *table_lines(m, ["motion_oracle", "majority"]),
              f"  motion_oracle macro over the 4 two-vehicle types (secondary): "
              f"{f3(m['motion_oracle']['macro_two_vehicle_types'])}",
              "  success rule (macro > 0.20 and scenario 95% lower end > 0.20):",
              *success_lines(m, ["motion_oracle", "majority"]),
              "  answer distribution (motion_oracle): " + ", ".join(
                  f"{t} {v}" for t, v in m["motion_oracle"]["answer_distribution"].items()),
              "  true-type counts: " + ", ".join(f"{t} {v}" for t, v in m["motion_oracle"]["n_per_type"].items()),
              "  confusion (motion_oracle; rows true, columns predicted):", *cm_lines(m["motion_oracle"]),
              *detail_lines(sub, "motion_oracle"), ""]
    L += ["Files: oracle_predictions.csv, oracle_metrics.json, oracle_confusion_{all,fold1}_{counts,rownorm}.csv, "
          "oracle_confusion.png, oracle_theta_hist.png; log run_log_oracle.txt (extraction), run_log_oracle_score.txt.",
          "Caveats (PLAN.txt): synthetic only; image-plane angles depend on the camera view (perspective); base 2d_bbox "
          "covers only the visible pixels, so occlusion can move the bottom-centre point or remove frames; the "
          "one-stationary branch cannot output sideswipe (|cos| >= 0.707 outside 45..135 degrees); fold 1 has 5 "
          "scenarios, each one type, so its scenario interval is wide."]
    files["rep"].write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ------------------------------------------------------------------ Part B

def select(rec, e1, W, H):
    """Involved tracks: nearest to the epoch-1 box centre at f-hat, and the next nearest if within 1.5 of A's diagonals."""
    fh = rec["f_hat"]
    box = T.epoch1_box(e1, W, H)
    ref, src = (((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), "epoch-1 box") if box else ((W / 2, H / 2), "image centre")
    cands = []
    for tid, rows in rec["tracks"].items():
        at = [r for r in rows if r[0] == fh]
        if at:
            b = at[0][1:5]
            c = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
            cands.append((math.hypot(c[0] - ref[0], c[1] - ref[1]), int(tid), c, b))
    cands.sort(key=lambda x: (x[0], x[1]))
    info = {"ref_source": src, "n_candidates": len(cands), "second_dist_in_diag": None}
    if not cands:
        return [], info
    a = cands[0]
    chosen = [a]
    if len(cands) > 1:
        b = cands[1]
        diag = math.hypot(a[3][2] - a[3][0], a[3][3] - a[3][1])
        dd = math.hypot(b[2][0] - a[2][0], b[2][1] - a[2][1])
        info["second_dist_in_diag"] = dd / diag if diag > 0 else None
        if diag > 0 and dd <= REACH_FACTOR * diag:
            chosen.append(b)
    info["track_ids"] = [c[1] for c in chosen]
    tracks = [{r[0]: tuple(r[1:5]) for r in rec["tracks"][str(c[1])]} for c in chosen]
    return tracks, info


def part_b(out, tracks_path):
    files = {k: out / v for k, v in {"pred": "track_predictions.csv", "met": "track_metrics.json",
                                     "cmc": "track_confusion_counts.csv", "cmr": "track_confusion_rownorm.csv",
                                     "png": "track_confusion.png", "hist": "track_theta_hist.png",
                                     "rep": "track_report.txt"}.items()}
    O.refuse(*files.values())
    clips = T.load_clips()
    S = [c[0] for c in clips]
    recs = [json.loads(l) for l in Path(tracks_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    got = [r["rgb_path"] for r in recs]
    if len(recs) != 755 or len(set(got)) != 755 or set(got) != set(S):
        O.fail(f"{Path(tracks_path).name} must hold each of the 755 fold-1 window-A clips once (has {len(recs)})")
    R = {r["rgb_path"]: r for r in recs}
    man = pd.read_csv(T.MANIFEST)
    man = man[(man["fold"] == 1) & (man["window"] == "A")].copy()
    man["rgb_path"] = man["rgb_path"].str.replace("\\", "/", regex=False)
    man = man.set_index("rgb_path")
    rows = []
    for p, mrow, meta, e1 in clips:
        r = R[p]
        W, H = int(meta["width"]), int(meta["height"])
        fps = int(meta["no_frames"]) / float(meta["duration"])
        if r["f_hat"] != int(round(float(man.loc[p, "centre_s"]) * fps)):
            O.fail(f"{p}: f_hat in the tracks file differs from round(t-hat x fps)")
        tr, info = select(r, e1, W, H)
        c = O.classify(tr, r["f_hat"], fps)
        if not tr:
            c["failure"] = "no track at contact"  # PLAN.txt name for Part B (no candidate at f-hat)
        rows.append({"rgb_path": p, "motion_track": c.pop("type"), "ref_source": info["ref_source"],
                     "n_candidates": info["n_candidates"], "second_dist_in_diag": info["second_dist_in_diag"],
                     "track_ids": json.dumps(info.get("track_ids", [])), "n_tracks_clip": len(r["tracks"]), **flatten(c)})
    P = pd.DataFrame(rows)
    comp = pd.read_csv(STAGE3_PRED)[["rgb_path", "scenario_id", "type", "t_star_inside", "stage3_calibrated",
                                     "stage2_greedy", "qlora_epoch1", "majority_scenario_folds"]]
    if len(comp) != 755 or set(comp["rgb_path"]) != set(S):
        O.fail("stage3_predictions.csv does not cover the 755 clips exactly")
    D = comp.merge(P, on="rgb_path", validate="1:1").sort_values("rgb_path").reset_index(drop=True)
    if (D["type"] != D["rgb_path"].map(man["type"])).any():
        O.fail("true type differs between stage3_predictions.csv and the manifest")
    models = ["motion_track", "stage3_calibrated", "stage2_greedy", "qlora_epoch1", "majority_scenario_folds"]
    res = {m: score(D["type"], D[m], D["scenario_id"]) for m in models}
    split = {}
    for val, s in D.groupby("t_star_inside"):
        split[str(val)] = {m: S2.metrics(S2.enc(s["type"]), S2.enc(s[m])) for m in models}
    D.to_csv(files["pred"], index=False)
    files["met"].write_text(json.dumps({"plan_sha256": O.PLAN_SHA, "models": res, "split_t_star_inside": split,
                                        "ref_source": D["ref_source"].value_counts().to_dict()}, indent=1),
                            encoding="utf-8")
    c = np.array(res["motion_track"]["confusion"])[:, :5]
    cnt = pd.DataFrame(c, index=TYPES, columns=TYPES)
    cnt.index.name = "true"
    cnt = cnt[cnt.sum(axis=1) > 0]
    cnt.to_csv(files["cmc"])
    cnt.div(cnt.sum(axis=1), axis=0).round(4).to_csv(files["cmr"])
    plot_cms([("Part B detector (YOLO11x + ByteTrack), fold 1", res["motion_track"]),
              ("stage 3 calibrated (same 755 clips)", res["stage3_calibrated"])], files["png"],
             "cell: count / row-normalised rate (colour = rate). Part B contact = t-hat; involved tracks near the QLoRA "
             "epoch-1 box centre.")
    plot_angles(D, files["hist"], "Part B detector, fold 1 (755 clips): angles by true type")
    L = header("TYPE OPTION 4, PART B: MOTION RULES ON YOLO11x + BYTETRACK TRACKS (fold 1, window A, contact = t-hat)",
               O.PLAN_SHA)
    L += [f"Inputs: {Path(tracks_path).name} ({len(recs)} clips; type_motion_track.py), val_epoch1.csv (reference box), "
          "stage3_predictions.csv (true type, scenario, comparisons).",
          "Reference point: " + ", ".join(f"{k} {v}" for k, v in D["ref_source"].value_counts().items()),
          f"Candidates at f-hat per clip: median {D['n_candidates'].median():.0f}, zero in "
          f"{int((D['n_candidates'] == 0).sum())} clips; tracks per clip median {D['n_tracks_clip'].median():.0f}.", "",
          "== ALL 755 CLIPS ==", *table_lines(res, models),
          f"  motion_track macro over the 4 two-vehicle types (secondary): {f3(res['motion_track']['macro_two_vehicle_types'])}",
          "  success rule (macro > 0.20 and scenario 95% lower end > 0.20):", *success_lines(res, models),
          "  answer distribution: " + "; ".join(f"{m}: " + ", ".join(f"{t} {v}" for t, v in
                                                                      res[m]["answer_distribution"].items()) for m in models[:2]),
          "  confusion (motion_track; rows true, columns predicted):", *cm_lines(res["motion_track"]),
          *detail_lines(D, "motion_track"), "",
          "== SPLIT BY t* INSIDE WINDOW A (accuracy / macro) =="]
    for val, mm in split.items():
        L.append(f"  t_star_inside {val} (n {mm['motion_track']['n']}): " + "; ".join(
            f"{m} {mm[m]['accuracy']:.3f} / {mm[m]['macro_accuracy']:.3f}" for m in models))
    L += ["", "Files: track_predictions.csv, track_metrics.json, track_confusion_{counts,rownorm}.csv, "
          "track_confusion.png, track_theta_hist.png; logs run_log_track.txt, run_log_track_score.txt.", CAVEAT_B]
    files["rep"].write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["a", "b"], required=True)
    ap.add_argument("--dry-out", default=None)
    ap.add_argument("--tracks", default=None)
    a = ap.parse_args()
    O.check_plan()
    out = Path(a.dry_out) if a.dry_out else O.OUT
    out.mkdir(parents=True, exist_ok=True)
    if a.part == "a":
        part_a(out)
    else:
        part_b(out, Path(a.tracks) if a.tracks else O.OUT / "tracks.jsonl")


if __name__ == "__main__":
    main()

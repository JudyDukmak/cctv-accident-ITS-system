"""Checks before the real cascade run (results/real_cascade/PLAN.txt section 6). SYNTHETIC ONLY: no real clip, real
label or real metadata file is opened. Writes JSON results into results/real_cascade/checks/ (refuses to overwrite).

  --motion DIR   run_cascade.py --type motion_v1 output on the 755 fold-1 window-A clips vs
                 results/type_motion/track_predictions.csv (all 755 types equal = PASS), the tracks vs
                 results/type_motion/tracks.jsonl (boxes per track, track ids ignored), and the fps-adapted
                 minimum-frame rule vs the unadapted v1 rule on the same tracks. (.venv-ml)
  --vlm DIR      vlm8b_calibrated vs stage 3 (calibrated type equal; 5 scores within 0.05) and vlm8b_cot vs stage 4b
                 (identical answer text) on the 5 stage-1 clips. (.venv-ml or .venv-vlm)
  --code-tests   the PLAN.txt section-3 adaptations on synthetic clips (CPU, decoding only). (.venv-ml)
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "gpu_check"))
import run_cascade as RC  # noqa: E402

CHK = REPO / "results" / "real_cascade" / "checks"
TRACK_PRED = REPO / "results" / "type_motion" / "track_predictions.csv"
TRACKS = REPO / "results" / "type_motion" / "tracks.jsonl"
S3_PRED = REPO / "results" / "type_vlm8b" / "stage3_predictions.csv"
S3_SCORES = REPO / "results" / "type_vlm8b" / "stage3_scores.jsonl"
S4B = REPO / "results" / "type_vlm8b" / "stage4b_answers_755.jsonl"
SCORE_TOL = 0.05


def rcsv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def jl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def write(name, res):
    out = CHK / name
    if out.exists():
        RC.fail(f"{out} exists; refusing to overwrite")
    out.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("differences", "clips")}, indent=1, default=str))


def motion(d):
    import type_motion_oracle as O
    import type_motion_score as MS
    d = Path(d)
    new = {r["clip"]: r for r in rcsv(d / RC.TYPE_FILES["motion_v1"])}
    ref = {r["rgb_path"]: r for r in rcsv(TRACK_PRED)}
    if len(new) != 755 or set(new) != set(ref):
        RC.fail(f"expected the same 755 clips (new {len(new)}, reference {len(ref)})")
    diffs = []
    for c in sorted(ref):
        a, b = new[c], ref[c]
        det = json.loads(a["detail"])
        same = (a["type"] == b["motion_track"], det["case"] == b["case"],
                (det["failure"] or "") == (b["failure"] if isinstance(b["failure"], str) else ""))
        if not all(same):
            diffs.append({"clip": c, "new": [a["type"], det["case"], det["failure"]],
                          "reference": [b["motion_track"], b["case"], b["failure"]]})
    # tracks: the same boxes per track (ids ignored), and the same window / f-hat
    nt = {r["clip"]: r for r in jl(d / "tracks_motion_v1.jsonl")}
    rt = {r["rgb_path"]: r for r in jl(TRACKS)}
    tr_same, win_same = 0, 0
    for c in ref:
        a, b = nt[c], rt[c]
        canon = lambda t: sorted(sorted(map(tuple, rows)) for rows in t.values())
        tr_same += canon(a["tracks"]) == canon(b["tracks"])
        win_same += (a["f_start"], a["f_end"], a["f_hat"]) == (b["f_start"], b["f_end"], b["f_hat"])
    # minimum-frame rule: adapted (min(5, max(3, floor(0.5 fps)))) vs unadapted v1 (5) on the same new tracks
    import type_vlm8b as T
    clips = {c[0]: c for c in T.load_clips()}
    mf_same, mf_values = 0, set()
    for c in ref:
        p, man, meta, e1 = clips[c]
        fps = int(meta["no_frames"]) / float(meta["duration"])
        mf_values.add(RC.min_frames_for(fps))
        rec = {"f_hat": nt[c]["f_hat"], "tracks": nt[c]["tracks"]}
        tr, _ = MS.select(rec, json.loads(json.dumps({"bbox": e1["bbox"], "valid": e1["valid"]})), int(meta["width"]),
                          int(meta["height"]))
        a = RC.classify_fps(O, tr, rec["f_hat"], fps)
        b = O.classify(tr, rec["f_hat"], fps)
        mf_same += (a["type"], a["case"], a["failure"]) == (b["type"], b["case"], b["failure"])
    res = {"check": "motion v1 equivalence (PLAN.txt section 6, checks 1 and 2)", "n": 755,
           "types_equal": 755 - len(diffs), "type_case_failure_differences": len(diffs),
           "tracks_identical_ids_ignored": tr_same, "window_and_f_hat_equal": win_same,
           "min_frames_rule_values_at_these_fps": sorted(mf_values), "min_frames_for_20fps": RC.min_frames_for(20.0),
           "adapted_vs_unadapted_rule_equal": mf_same,
           "PASS_check1": len(diffs) == 0, "PASS_check2": mf_same == 755 and RC.min_frames_for(20.0) == O.MIN_FRAMES == 5,
           "differences": diffs, "reference_sha256": RC.sha256(TRACK_PRED),
           "new_file_sha256": RC.sha256(d / RC.TYPE_FILES["motion_v1"])}
    write("check_motion.json", res)


def vlm(d):
    d = Path(d)
    place = rcsv(d / "predictions.csv")
    s3p = {r["rgb_path"]: r for r in rcsv(S3_PRED)}
    s3s = {r["rgb_path"]: r for r in jl(S3_SCORES)}
    s4b = {r["rgb_path"]: r for r in jl(S4B)}
    cal = {r["clip"]: r for r in jl(d / "type_vlm8b_calibrated.jsonl")}
    cot = {r["clip"]: r for r in jl(d / "type_vlm8b_cot.jsonl")}
    calc = {r["clip"]: r for r in rcsv(d / RC.TYPE_FILES["vlm8b_calibrated"])}
    cotc = {r["clip"]: r for r in rcsv(d / RC.TYPE_FILES["vlm8b_cot"])}
    clips, ok_cal, ok_cot = [], 0, 0
    for r in place:
        c = r["clip"]
        diff = max(abs(a - b) for a, b in zip(cal[c]["scores"], s3s[c]["scores"]))
        e_cal = calc[c]["type"] == s3p[c]["stage3_calibrated"] and diff <= SCORE_TOL
        e_cot = cot[c]["answer"] == s4b[c]["answer"] and cotc[c]["type"] == (s4b[c]["final_type"] or RC.FALLBACK_TYPE)
        ok_cal += e_cal
        ok_cot += e_cot
        clips.append({"clip_index": int(s3s[c].get("clip_index", -1)) if "clip_index" in s3s[c] else None,
                      "calibrated_equal_stage3": calc[c]["type"] == s3p[c]["stage3_calibrated"],
                      "max_abs_score_diff": diff, "cot_answer_identical_to_stage4b": cot[c]["answer"] == s4b[c]["answer"],
                      "cot_type_equal": cotc[c]["type"] == (s4b[c]["final_type"] or RC.FALLBACK_TYPE),
                      "cal_frames_rule": calc[c]["frames_rule"], "cot_frames_rule": cotc[c]["frames_rule"]})
    res = {"check": "VLM rows on the 5 stage-1 clips (PLAN.txt section 6, check 3)", "n": len(place),
           "calibrated_equal_and_scores_within_tol": ok_cal, "cot_identical": ok_cot, "tolerance": SCORE_TOL,
           "PASS": ok_cal == len(place) == ok_cot == 5, "clips": clips}
    write("check_vlm.json", res)


def code_tests():
    """PLAN.txt section 3 adaptations on 2 synthetic clips (numpy default_rng(0)); not equivalence checks."""
    import tempfile
    import build_qlora_data as bq
    import type_motion_track as MT
    import type_vlm8b as T
    import type_vlm8b_stage1b as B
    import vlm_zero_shot as vz
    clips = T.load_clips()
    pick = sorted(np.random.default_rng(0).choice(len(clips), size=2, replace=False).tolist())
    res = {"check": "code tests of the real-data adaptations on synthetic clips (not equivalence)", "clip_numbers": pick,
           "min_frames_for": {str(f): RC.min_frames_for(f) for f in (3.9, 6.0, 7.99, 8.0, 9.99, 10.0, 14.99, 20.0, 30.0)},
           "tests": []}
    allc = {c["rgb_path"]: c for c in vz.load_clips()}
    tmp = Path(tempfile.mkdtemp(prefix="cascade_codetest_", dir=str(CHK)))
    for j in pick:
        p, man, meta, e1 = clips[j]
        ci = dict(allc[p])
        idx = json.loads(man["frame_indices"])
        t = {"clip_number": j}
        # 1. stretched path forced (TRAIN_DECODED set to an impossible size): 16 frames, 448 x 256, readable .npz
        RC.TRAIN_DECODED, keep = (0, 0), RC.TRAIN_DECODED
        try:
            rule, nrep, size = RC.adapted_frames(vz, bq, p, ci, {0: idx}, tmp)
        finally:
            RC.TRAIN_DECODED = keep
        fi, fr = bq.read_npz(tmp / f"{Path(p).stem}_s0.npz")
        ref_fi, ref_fr = bq.read_npz(REPO / man["frames_path"])
        t["stretch"] = {"rule": rule, "decoded_size": size, "shape": list(fr.shape), "indices_equal": fi == idx,
                        "mean_abs_diff_vs_training_cache": float(np.abs(fr.astype(int) - ref_fr.astype(int)).mean())}
        # 2. end of file: request frames past the last frame of the file
        nf = int(meta["no_frames"])
        got, nrep = RC.decode_tail(vz, {**ci, "no_frames": nf + 10}, [nf - 2, nf - 1, nf + 3], vz.PIXEL_BUDGET)
        t["tail"] = {"n_repeated": nrep, "repeat_equals_last": bool(np.array_equal(np.asarray(got[nf + 3]),
                                                                                    np.asarray(got[nf - 1])))}
        # 3. VLM crop with a wrong metadata width (forces the adapted path): identical to stage 2's B.prepare
        a = B.prepare(p, man, meta, e1, 448)[0]
        b = RC.vlm_prepare(vz, T, B, p, ci, man, {**meta, "width": int(meta["width"]) + 2}, e1, 448)
        t["vlm_crop_adapted"] = {"rule": b[5], "identical_to_stage2": bool(np.array_equal(a, b[0]))}
        # 4. motion decode with a window past the end: adapted, frames up to the last readable frame
        fr_ok, s1, r1 = RC.motion_decode(MT, ci["video"], nf - 5, nf - 1, int(meta["width"]), int(meta["height"]))
        fr_tail, s2, r2 = RC.motion_decode(MT, ci["video"], nf - 5, nf + 20, int(meta["width"]), int(meta["height"]))
        t["motion_tail"] = {"normal_rule": r1, "normal_frames": len(fr_ok), "tail_rule": r2, "tail_frames": len(fr_tail),
                            "same_frames": all(np.array_equal(x, y) for x, y in zip(fr_ok, fr_tail))}
        res["tests"].append(t)
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    T1 = res["tests"]
    res["PASS"] = all(x["stretch"]["shape"] == [16, 256, 448, 3] and x["stretch"]["indices_equal"]
                      and x["tail"]["n_repeated"] == 1 and x["tail"]["repeat_equals_last"]
                      and x["vlm_crop_adapted"]["identical_to_stage2"] and x["motion_tail"]["same_frames"]
                      and x["motion_tail"]["tail_frames"] == 5 for x in T1) and RC.min_frames_for(20.0) == 5
    write("check_code_tests.json", res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion")
    ap.add_argument("--vlm")
    ap.add_argument("--code-tests", action="store_true")
    a = ap.parse_args()
    if a.motion:
        motion(a.motion)
    elif a.vlm:
        vlm(a.vlm)
    elif a.code_tests:
        code_tests()
    else:
        RC.fail("one of --motion DIR, --vlm DIR, --code-tests")

"""Type model, option 1, STAGE 4b extended to all 755 fold-1 clips, AMENDMENT_5 (results/type_vlm8b/AMENDMENT_5.txt).
Same model, loading (AMENDMENT_1, AMENDMENT_2 step 2, AMENDMENT_3, AMENDMENT_4), PROMPT_COT.txt, crop, greedy settings
and parser as the 150-clip run; type_vlm8b_stage4b_amend4.py and the stage-2/3/4 code are imported unchanged.
stage4b_answers_755.jsonl starts as a byte copy of stage4b_answers_150.jsonl (checked by sha256); only the other 605
clips are run and appended. 4b is a DIAGNOSTIC ONLY. SYNTHETIC ONLY.

  --full   (.venv-vlm, GPU) copy the 150 answers if the 755 file does not exist yet, then run the remaining clips,
           resumable -> stage4b_answers_755.jsonl, stage4b_sessions_755.jsonl. Logs seconds per clip and the expected
           end after 20 clips, every 25 and at the end. Power checked every 50 clips.
  --score  (.venv-ml, CPU) stage4b_755_report.txt etc. on all 755 clips, with stage 2, stage 3 calibrated, stage 4a,
           motion v1 Part B, QLoRA epoch 1 and the majority on the same clips; and 4b on the 150 sample clips.
Prints clip numbers, not names or true types (except --score's report).
"""
import json
import os
import shutil
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np

import type_vlm8b as T
import type_vlm8b_stage4b_amend3 as M3
import type_vlm8b_stage4b_amend4 as M4

OUT = T.OUT
AMEND5 = OUT / "AMENDMENT_5.txt"
AMEND5_SHA = "1c4e8b134cabeeba6f303b50b6714de6343b5f25c032beef2061a9bbc1a17920"
ANS150_SHA = "0f2f0aeaad3388dac780b13eaa7b15c138dcd405a07d74a0419642745eb47beb"
EQUIV_SHA = "90b30d959395686fc89ca44a20df2bb9464eba09dc3a65cdb2bf5256cb590313"
GATE_SHA = "c39073da6732f6784ad766d5cedf12daaa369642574daa4c6aa68957d9bcdc99"
S4A_PRED, S4A_SHA = OUT / "stage4a_predictions.csv", "157c9417fc1471fd2f2790955cf35f2edaa31eaf10d016d048fcacc841c3536b"
TRACK_PRED = T.OUT.parent / "type_motion" / "track_predictions.csv"
TRACK_SHA = "971b32d4b9de85815e870f0d4fe99f7dc4adc135fc1d6819b0b21badb210b90d"
ANS755, SESS755 = OUT / "stage4b_answers_755.jsonl", OUT / "stage4b_sessions_755.jsonl"
N_ALL = 755
now, sha = M3.now, M3.sha


def check():
    M4.check()  # amendments 1-4, stage-4 files, the 150-clip sample unchanged
    for f, h in ((AMEND5, AMEND5_SHA), (M4.ANS150, ANS150_SHA), (M4.EQUIV_JSON, EQUIV_SHA), (M4.SMOKE_GATE, GATE_SHA)):
        if not f.is_file() or sha(f) != h:
            T.fail(f"{f.name} missing or changed since AMENDMENT_5 was written")
    for f, what in ((M4.EQUIV_JSON, "AMENDMENT_4 equivalence check"), (M4.SMOKE_GATE, "AMENDMENT_4 4b smoke gate")):
        if not json.loads(f.read_text(encoding="utf-8")).get("pass"):
            T.fail(f"the {what} did not pass")


def check_prefix():
    """stage4b_answers_755.jsonl must start with the exact bytes of stage4b_answers_150.jsonl."""
    a, b = M4.ANS150.read_bytes(), ANS755.read_bytes()
    if not b.startswith(a):
        T.fail(f"{ANS755.name} does not start with the 150 answers of {M4.ANS150.name}")


# ------------------------------------------------------------------ run the remaining clips

def full():
    import datetime
    import torch
    import vlm_zero_shot as vz
    from transformers import AutoProcessor
    import type_vlm8b_stage4a_run as A
    import type_vlm8b_stage4b_run as K4
    check()
    A.check4()
    if not ANS755.exists():
        shutil.copyfile(M4.ANS150, ANS755)
        if sha(ANS755) != ANS150_SHA:
            T.fail(f"the copy {ANS755.name} does not match {M4.ANS150.name}")
        print(f"{now()} copied the 150 answers of {M4.ANS150.name} to {ANS755.name} (sha256 {ANS150_SHA})", flush=True)
    check_prefix()
    R3 = M4.patch_loader()
    clips = T.load_clips()
    if len(clips) != N_ALL:
        T.fail(f"{len(clips)} fold-1 clips, expected {N_ALL}")
    done = R3.read_done(ANS755)
    if not set(done) <= {c[0] for c in clips}:
        T.fail(f"{ANS755.name} has clips outside the 755")
    todo = [(j, clips[j]) for j in range(len(clips)) if clips[j][0] not in done]
    proc = AutoProcessor.from_pretrained(T.REPO_ID, revision=T.REV)
    ctx = K4.setup_b(proc)
    sess = {"start": now(), "run": "4b (AMENDMENT_5, all 755 clips; the 150 sample answers reused)",
            "done_before": len(done), "todo": len(todo), "stage4_plan_sha256": A.PLAN4_SHA, "prompt_cot_sha256": A.COT_SHA,
            "amendment_3_sha256": M3.AMEND3_SHA, "amendment_4_sha256": M4.AMEND4_SHA, "amendment_5_sha256": AMEND5_SHA,
            "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"), "step": R3.STEP2, "max_new_tokens": K4.MAX_NEW_COT}
    print(f"{now()} 4b: {len(done)} of the {N_ALL} clips already done, {len(todo)} to do", flush=True)
    if not todo:
        print("nothing to do", flush=True)
        return
    sess["power_start"] = R3.wait_for_mains(vz, "start")
    model = R3.load_model(sess)
    torch.cuda.empty_cache()
    n, t0 = 0, time.time()
    try:
        with open(ANS755, "a", encoding="utf-8") as f:
            for k, (j, (p, man, meta, e1)) in enumerate(todo):
                if k > 0 and k % M4.POWER_EVERY == 0:
                    R3.wait_for_mains(vz, f"after {k} clips this session")
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                t1 = time.time()
                row = K4.process_b(model, proc, ctx, p, man, meta, e1)
                row.update(rgb_path=p, clip_index=j, clip_s=time.time() - t1,
                           peak_alloc_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                           peak_reserved_gb=torch.cuda.max_memory_reserved() / 2 ** 30, time=now())
                f.write(json.dumps(row) + "\n")
                f.flush()
                os.fsync(f.fileno())
                n += 1
                if n == M4.LOG_AT or n % M4.LOG_EVERY == 0 or n == len(todo):
                    el = time.time() - t0
                    eta = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=el / n * (len(todo) - n))
                    print(f"{now()} {len(done) + n}/{N_ALL} done; this session {n} of {len(todo)} in {el / 60:.1f} min "
                          f"({el / n:.1f} s/clip); expected end of the 755-clip run "
                          f"{eta.strftime('%Y-%m-%dT%H:%M:%SZ')}; last clip #{j}: {row['new_tokens']} new tokens, peak "
                          f"{row['peak_alloc_gb']:.2f} GB", flush=True)
    finally:
        sess.update(end=now(), done_this_session=n, seconds_this_session=time.time() - t0,
                    done_total=len(R3.read_done(ANS755)), power_end=vz.power()[1])
        with open(SESS755, "a", encoding="utf-8") as fs:
            fs.write(json.dumps(sess, default=str) + "\n")
        print(f"{now()} session end: {n} clips this session; {sess['done_total']}/{N_ALL} in {ANS755.name}; power "
              f"{sess['power_end']}", flush=True)


# ------------------------------------------------------------------ scoring on all 755 clips

SCORE_FILES = ["stage4b_755_predictions.csv", "stage4b_755_metrics.json", "stage4b_755_confusion.png",
               "stage4b_755_report.txt", "stage4b_755_confusion_counts.csv", "stage4b_755_confusion_rownorm.csv"]
MODELS = ["stage4b_cot", "stage2_greedy", "stage3_calibrated", "stage4a_uncalibrated", "stage4a_calibrated",
          "motion_v1_partB", "qlora_epoch1", "majority_scenario_folds"]
LABELS = {"stage4b_cot": "4b: crop, PROMPT_COT.txt, greedy", "stage2_greedy": "Stage 2: crop, PROMPT.txt, greedy",
          "stage3_calibrated": "Stage 3: answer scores, calibrated",
          "stage4a_calibrated": "Stage 4a: full frame, answer scores, calibrated",
          "motion_v1_partB": "Motion v1 Part B: YOLO11x + ByteTrack rules", "qlora_epoch1": "QLoRA epoch 1"}


def same(a, b):
    return [None if not isinstance(v, str) else v for v in a] == [None if not isinstance(v, str) else v for v in b]


def score():
    import pandas as pd
    import type_vlm8b_stage2_score as S2
    import type_vlm8b_stage4_score as SC
    from type_vlm8b_stage4b_run import parse_last
    SC.check4()
    check()
    for f, h in ((S4A_PRED, S4A_SHA), (TRACK_PRED, TRACK_SHA)):
        if not f.is_file() or sha(f) != h:
            T.fail(f"{f.name} missing or changed since AMENDMENT_5 was written")
    T.refuse(*[OUT / n for n in SCORE_FILES])
    check_prefix()
    clips = T.load_clips()
    S = M4.read_sample(clips)
    D = S2.load()  # 755 clips sorted by rgb_path: true type, scenario, stage-2 answer, majority, QLoRA epoch 1, crop cover
    paths = list(D["rgb_path"])
    if len(D) != N_ALL or paths != sorted(paths):
        T.fail("the 755 fold-1 clips are not as expected")
    A3 = SC.read_rows(M4.STAGE3_SCORES, set(paths)).set_index("rgb_path").loc[paths].reset_index()
    logp, q, unc, cal = SC.calib(A3)  # q = mean p over the 755 stage-3 clips (no labels), as stage 3
    if list(A3["argmax_type"]) != unc:
        T.fail("stage-3 argmax in the scores file differs from the recomputed argmax")
    D["stage3_calibrated"] = cal
    D["stage2_greedy"] = D["final_type"]
    P4 = pd.read_csv(S4A_PRED)
    if len(P4) != N_ALL or set(P4["rgb_path"]) != set(paths) or P4["rgb_path"].duplicated().any():
        T.fail(f"{S4A_PRED.name} does not cover the 755 clips once")
    P4 = P4.set_index("rgb_path").loc[paths]
    if not same(P4["stage3_calibrated"], D["stage3_calibrated"]):
        T.fail(f"stage3_calibrated in {S4A_PRED.name} differs from the recomputed one")
    D["stage4a_uncalibrated"], D["stage4a_calibrated"] = P4["stage4a_uncalibrated"].to_numpy(), P4["stage4a_calibrated"].to_numpy()
    TP = pd.read_csv(TRACK_PRED)
    if len(TP) != N_ALL or set(TP["rgb_path"]) != set(paths) or TP["rgb_path"].duplicated().any():
        T.fail(f"{TRACK_PRED.name} does not cover the 755 clips once")
    TP = TP.set_index("rgb_path").loc[paths]
    for c in ("stage2_greedy", "stage3_calibrated", "qlora_epoch1", "majority_scenario_folds", "type"):
        if not same(TP[c], D[c]):
            T.fail(f"{c} in {TRACK_PRED.name} differs from the one recomputed here")
    D["motion_v1_partB"] = TP["motion_track"].to_numpy()
    A = SC.read_rows(ANS755, set(paths)).set_index("rgb_path").loc[paths].reset_index()
    re_parsed = [parse_last(a)[0] for a in A["answer"]]
    if [None if pd.isna(v) else v for v in A["parsed_type"]] != re_parsed:
        T.fail("stored parsed types differ from a re-parse of the answers")
    D["stage4b_cot"] = [None if pd.isna(v) else v for v in A["final_type"]]
    for c in ("answer", "parse_ok", "parse_reason", "new_tokens", "hit_token_limit", "stopped_at_eos", "gen_s",
              "s_per_new_token", "clip_s", "peak_alloc_gb", "peak_reserved_gb", "input_tokens", "last_json"):
        D[f"b_{c}"] = A[c].to_numpy()
    D["in_sample150"] = D["rgb_path"].isin(set(S["rgb_path"]))
    st = [SC.step2_text(a) for a in D["b_answer"]]
    D["step2_marker"] = [s[1] for s in st]
    D["relation"] = [SC.relation(s[0]) for s in st]
    y, scen = S2.enc(D["type"]), D["scenario_id"].to_numpy()
    res = {"n": len(D), "amendment_5_sha256": AMEND5_SHA, "models": SC.model_block(D, MODELS, y, scen),
           "splits": {"true_box_vs_crop": SC.crop_split(D, MODELS, y)}, "stage3_q_all_755": dict(zip(T.TYPES, q.tolist()))}
    # the 150 sample clips (from the 755 file) must reproduce the 150-clip result exactly
    D1 = D[D["in_sample150"]].reset_index(drop=True)
    if len(D1) != M4.N_SAMPLE:
        T.fail(f"{len(D1)} sample clips found")
    res["sample150"] = SC.model_block(D1, MODELS, S2.enc(D1["type"]), D1["scenario_id"].to_numpy())
    old = json.loads((OUT / "stage4b_metrics.json").read_text(encoding="utf-8"))["models"]
    for m in ("stage4b_cot", "stage2_greedy", "stage3_calibrated"):
        for k in ("accuracy", "macro_accuracy"):
            if abs(res["sample150"][m][k] - old[m][k]) > 1e-12:
                T.fail(f"{m} {k} on the 150 sample clips differs from stage4b_metrics.json")
    res["sample150_check"] = "4b, stage 2 and stage 3 calibrated on the 150 sample clips equal stage4b_metrics.json"
    D2 = D[~D["in_sample150"]].reset_index(drop=True)
    res["new605"] = {m: S2.metrics(S2.enc(D2["type"]), S2.enc(D2[m])) for m in MODELS[:3]}
    res["answer_distribution"] = {m: {**{t: int((D[m] == t).sum()) for t in T.TYPES},
                                      "invalid": int(sum(not isinstance(v, str) for v in D[m]))} for m in MODELS}
    inv = D[~D["b_parse_ok"].astype(bool)]
    res["invalid"] = {"count": int(len(inv)), "by_reason": inv["b_parse_reason"].value_counts().to_dict(),
                      "hit_token_limit": int(inv["b_hit_token_limit"].sum()),
                      "examples": [{"clip": SC.Path_stem(r["rgb_path"]), "reason": r["b_parse_reason"],
                                    "new_tokens": int(r["b_new_tokens"]), "hit_token_limit": bool(r["b_hit_token_limit"]),
                                    "answer_end": r["b_answer"][-300:]} for _, r in inv.head(10).iterrows()]}
    nt = D["b_new_tokens"].astype(int)
    res["generation"] = {"new_tokens_mean": float(nt.mean()), "new_tokens_median": float(nt.median()),
                         "new_tokens_max": int(nt.max()), "hit_token_limit": int(D["b_hit_token_limit"].sum()),
                         "stopped_at_eos": int(D["b_stopped_at_eos"].sum()), "gen_s_mean": float(D["b_gen_s"].mean()),
                         "gen_s_max": float(D["b_gen_s"].max()), "s_per_token_mean": float(D["b_s_per_new_token"].mean()),
                         "clip_s_mean": float(D["b_clip_s"].mean()), "total_h": float(D["b_clip_s"].sum() / 3600),
                         "peak_alloc_gb_max": float(D["b_peak_alloc_gb"].max()),
                         "peak_reserved_gb_max": float(D["b_peak_reserved_gb"].max())}
    res["same_prediction_4b_vs"] = {m: int(sum((a if isinstance(a, str) else "invalid") ==
                                               (b if isinstance(b, str) else "invalid")
                                               for a, b in zip(D["stage4b_cot"], D[m]))) for m in MODELS[1:]}
    tab = {t: {r: int(((D["type"] == t) & (D["relation"] == r)).sum()) for r in SC.RELS} for t in T.TYPES}
    match = {t: (float(sum(tab[t][r] for r in SC.EXPECTED[t]) / max(sum(tab[t].values()), 1)) if SC.EXPECTED[t] else None)
             for t in T.TYPES}
    res["perception"] = {"table": tab, "share_matching_expected": match,
                         "step2_marker_missing": int((~D["step2_marker"].astype(bool)).sum()),
                         "relation_vs_answer": {r: {t: int(((D["relation"] == r) & (D["stage4b_cot"] == t)).sum())
                                                    for t in T.TYPES} for r in SC.RELS}}
    pick = sorted(np.random.default_rng(0).choice(len(D), size=20, replace=False).tolist())
    res["random_20"] = [{"index": j, "clip": SC.Path_stem(D.loc[j, "rgb_path"]), "true_type": D.loc[j, "type"],
                         "parsed": D.loc[j, "stage4b_cot"], "relation": D.loc[j, "relation"],
                         "in_sample150": bool(D.loc[j, "in_sample150"]), "answer": D.loc[j, "b_answer"]} for j in pick]
    res["sessions_150"], res["sessions_755"] = SC.sessions(M4.SESS150), SC.sessions(SESS755)
    keep = ["rgb_path", "scenario_id", "type", "day_night", "t_star_inside", "crop_cover", "in_sample150", "b_parse_ok",
            "b_parse_reason", "b_new_tokens", "b_hit_token_limit", "relation", "step2_marker"] + MODELS
    D[keep].to_csv(OUT / "stage4b_755_predictions.csv", index=False)
    R = res["models"]
    SC.write_cm(R["stage4b_cot"], SC.COLS6, "stage4b_755_confusion")
    SC.plot_panels([(R[m]["confusion"], f"{LABELS[m]}: accuracy {R[m]['accuracy']:.3f}, macro {R[m]['macro_accuracy']:.3f}",
                     SC.COLS6) for m in LABELS],
                   2, OUT / "stage4b_755_confusion.png",
                   "cell: count / row-normalised rate (colour = rate); all 755 fold-1 window-A clips (AMENDMENT_5); an "
                   "invalid answer counts as wrong")
    (OUT / "stage4b_755_metrics.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    report(res)


def report(res):
    import type_vlm8b_stage2_score as S2
    import type_vlm8b_stage4_score as SC
    g, R = res["generation"], res["models"]
    L = ["TYPE MODEL, OPTION 1 (ZERO-SHOT QWEN3-VL-8B): STAGE 4b REPORT, PROMPT ONLY (CHAIN-OF-THOUGHT), ALL 755 FOLD-1 "
         "CLIPS (AMENDMENT_5)",
         f"Synthetic only; no real file. As STAGE4_PLAN.txt (sha256 {SC.PLAN4_SHA}), PROMPT_COT.txt sha256 {SC.COT_SHA}, "
         f"PLAN.txt sha256 {T.PLAN_SHA}, PROMPT.txt sha256 {T.PROMPT_SHA}; loading AMENDMENT_1, AMENDMENT_2 step 2, "
         f"AMENDMENT_3 (sha256 {M3.AMEND3_SHA}), AMENDMENT_4 (sha256 {M4.AMEND4_SHA}); extension AMENDMENT_5 (sha256 "
         f"{AMEND5_SHA}). 4b is a DIAGNOSTIC ONLY, not a candidate type source. Earlier files and results unchanged; "
         "nothing committed.", "",
         "Run 4b changes only the prompt: PROMPT_COT.txt instead of PROMPT.txt; the crop exactly as stage 2 (448 x 448), "
         "scene 'not given', greedy generate with max_new_tokens 384; type parsed from the LAST JSON object of the answer.",
         "The 150 answers of the stratified sample (AMENDMENT_4, stage4b_answers_150.jsonl) are reused unchanged; the other "
         "605 clips were run with the same settings. stage4b_answers_755.jsonl starts with the exact bytes of the 150 file "
         "(checked).", "", "1. RUN"]
    for name, ss in (("150-clip run", res["sessions_150"]), ("605-clip extension", res["sessions_755"])):
        for s in ss:
            L.append(f"  {name} session {s['start']} -> {s.get('end')}: {s.get('done_this_session')} clips in "
                     f"{s.get('seconds_this_session', 0) / 60:.1f} min (done before {s['done_before']}; total after "
                     f"{s.get('done_total')}); load {s.get('load_s', 0):.1f} s; GPU after load "
                     f"{s.get('mem_after_cpu_modules_alloc_gb', 0):.2f} GB; power start '{s.get('power_start')}', end "
                     f"'{s.get('power_end')}'")
    L += [f"  generation (755): new tokens mean {g['new_tokens_mean']:.1f}, median {g['new_tokens_median']:.0f}, max "
          f"{g['new_tokens_max']}; stopped at EOS {g['stopped_at_eos']}; hit the 384-token limit {g['hit_token_limit']}; "
          f"generate mean {g['gen_s_mean']:.1f} s (max {g['gen_s_max']:.1f}); {g['s_per_token_mean']:.3f} s per new token; "
          f"per clip {g['clip_s_mean']:.1f} s; total {g['total_h']:.2f} h; max peak GPU allocated "
          f"{g['peak_alloc_gb_max']:.2f} GB (reserved {g['peak_reserved_gb_max']:.2f} GB)", "",
          f"2. SCORE, 4b ON ALL {res['n']} CLIPS (an invalid answer counts as wrong)"]
    r = R["stage4b_cot"]
    L += [f"  stage4b_cot: accuracy {r['accuracy']:.3f}; macro accuracy {r['macro_accuracy']:.3f}",
          "    per-type recall: " + "; ".join(f"{t} {r['recall'][t]:.3f} (n={r['n_per_type'][t]})" for t in r["recall"]),
          "    answer distribution: " + ", ".join(f"{t} {v}" for t, v in res["answer_distribution"]["stage4b_cot"].items()),
          "    confusion matrix (rows true, columns predicted; counts / row-normalised):"] + SC.cm_lines(r, SC.COLS6, "      ")
    iv = res["invalid"]
    L += [f"  4b invalid answers: {iv['count']} (by reason {iv['by_reason']}; of these, hit the token limit "
          f"{iv['hit_token_limit']}); first {len(iv['examples'])} examples (last 300 characters):"]
    for e in iv["examples"]:
        L.append(f"    {e['clip']}: {e['reason']}; new tokens {e['new_tokens']}; hit limit {e['hit_token_limit']}; "
                 f"...{e['answer_end']!r}")
    L += ["  same answer as 4b on: " + "; ".join(f"{m} {v} / {res['n']}" for m, v in res["same_prediction_4b_vs"].items()),
          "  files: stage4b_755_confusion_counts.csv, stage4b_755_confusion_rownorm.csv (4b), stage4b_755_confusion.png "
          "(4b, stage 2, stage 3 calibrated, stage 4a calibrated, motion v1 Part B, QLoRA epoch 1)", "",
          f"3. COMPARISON ON THE SAME {res['n']} CLIPS (scenario and clip 95% bootstrap intervals of macro accuracy; 2,000 "
          "draws, seed 0)"] + SC.table_lines(R, MODELS)
    L += ["    sources: stage2_greedy = stage-2 answer after the scene rule; stage3_calibrated recomputed from "
          "stage3_scores.jsonl (q from its 755 clips); stage4a_* from stage4a_predictions.csv (q from the 4a run); "
          "motion_v1_partB = motion_track of results/type_motion/track_predictions.csv; qlora_epoch1 = pred_type of "
          "results/qlora_train/val_epoch1.csv (equal to the column in track_predictions.csv, checked); "
          "majority_scenario_folds = majority type of folds 0 and 2 (macro 0.20 by construction).",
          "  answer distribution: " + "; ".join(f"{m}: " + ", ".join(f"{t} {v}" for t, v in res["answer_distribution"][m].items())
                                                for m in MODELS[1:-1]), "",
          f"4. 4b ON THE 150-CLIP STRATIFIED SAMPLE (AMENDMENT_4) AND ON THE OTHER 605 CLIPS",
          f"  {res['sample150_check']} (the 150-clip result, stage4b_report.txt). On the stratified sample accuracy is not "
          "comparable with accuracy on all 755; macro accuracy is."] + SC.table_lines(res["sample150"], MODELS)
    L.append("  on the 605 clips outside the sample (descriptive; not a separate test):")
    for m, rr in res["new605"].items():
        L.append(f"    {m}: n {rr['n']}; accuracy {rr['accuracy']:.3f}; macro {rr['macro_accuracy']:.3f}; recall "
                 + " / ".join(f"{t} {S2.f3(rr['recall'].get(t))}" for t in T.TYPES))
    L += ["", "5. SPLIT: true box vs the crop (macro accuracy / accuracy; n)"]
    L += SC.split_lines(res["splits"]["true_box_vs_crop"], MODELS, MODELS[:1])
    pc = res["perception"]
    L += ["  (types are unevenly represented within a split group; compare models within a group.)", "",
          "6. PERCEPTION CHECK (descriptive; keyword rules fixed in STAGE4_PLAN.txt; negations not handled)",
          f"  step-2 marker missing in {pc['step2_marker_missing']} answers (whole answer before the last JSON used)",
          "  stated relation (columns) by true type (rows): counts / row share; expected: head-on opposite, rear-end same, "
          "t-bone crossing, sideswipe same or opposite",
          "    " + " " * 12 + "".join(f"{r:>14}" for r in SC.RELS) + "   share as expected"]
    for t in T.TYPES:
        n = max(sum(pc["table"][t].values()), 1)
        sh = pc["share_matching_expected"][t]
        L.append(f"    {t:<12}" + "".join(f"{str(pc['table'][t][r]) + ' / ' + format(pc['table'][t][r] / n, '.2f'):>14}"
                                       for r in SC.RELS) + f"   {'n/a' if sh is None else format(sh, '.3f')}")
    L += ["  stated relation (rows) by the 4b answer (columns): counts",
          "    " + " " * 12 + "".join(f"{t:>11}" for t in T.TYPES)]
    for r in SC.RELS:
        L.append(f"    {r:<12}" + "".join(f"{pc['relation_vs_answer'][r][t]:>11}" for t in T.TYPES))
    L += ["", "7. SUCCESS RULE (PLAN.txt): macro accuracy above 0.20 with the 95% scenario bootstrap interval excluding 0.20 "
          "(2,000 draws, seed 0); clip interval reported next to it. 4b is a diagnostic only (AMENDMENT_4, AMENDMENT_5)."]
    L += SC.success_lines(R, MODELS)
    L += ["  " + SC.CAVEATS, "",
          f"8. 20 RANDOM ANSWERS (numpy default_rng(0).choice({res['n']}, 20, replace=False) over the 755 clips sorted by "
          "rgb_path)"]
    for e in res["random_20"]:
        L += [f"  [{e['index']}] {e['clip']}: true {e['true_type']}; parsed {e['parsed']}; stated relation {e['relation']}; "
              f"in the 150 sample {e['in_sample150']}", "    " + e["answer"].replace("\n", "\n    ")]
    L += ["", "9. FILES: AMENDMENT_5.txt, stage4b_answers_755.jsonl (full answers; no true types), stage4b_sessions_755.jsonl, "
          "stage4b_755_predictions.csv, stage4b_755_metrics.json, stage4b_755_confusion_*.csv/png, "
          "run_log_type_cot_755_*.txt; scripts type_vlm8b_stage4b_amend5.py, run_type_cot_755.ps1. The 150-clip files "
          "(stage4b_answers_150.jsonl, stage4b_report.txt, ...) are unchanged."]
    (OUT / "stage4b_755_report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    modes = {"--full": full, "--score": score}
    m = [a for a in sys.argv[1:] if a in modes]
    if len(m) != 1:
        T.fail("usage: type_vlm8b_stage4b_amend5.py --full | --score")
    modes[m[0]]()

"""Type model, option 1, STAGE 4 SCORE, as results/type_vlm8b/STAGE4_PLAN.txt. SYNTHETIC ONLY. CPU only, no model.
Run with .venv-ml:  --part a  (4a full frame vs stage 3 crop; scores of the 5 answer strings, uncalibrated and
calibrated) or  --part b  (4b chain-of-thought prompt vs stage 2; greedy answers; perception check).
Metrics, bootstraps (2,000 draws, default_rng(0)) and the crop split reuse type_vlm8b_stage2_score.py. Each part needs
its run file complete (755 clips) and refuses to overwrite any of its outputs.
"""
import json
import re
import sys

import numpy as np
import pandas as pd

import type_vlm8b as T
import type_vlm8b_stage2_score as S2

OUT = T.OUT
TYPES = T.TYPES
COLS6 = TYPES + ["invalid"]
PLAN4_SHA = "d27e75056819bae4576b223d4c6cf6efeeecda539d18c964da5ee5fc0d3f3807"
COT_SHA = "85f87cfea6c1aee22b3eabf6373255ae114e8b27173eb7632e288de333b3af5d"
CAVEATS = ("Caveats (STAGE4_PLAN.txt, as stage 3): fold 1 has 5 scenarios, each one type, so the scenario interval is wide "
           "and the clip interval (clips treated as independent) too narrow; the fold-1 type mix (rear-end 277, t-bone 184, "
           "head-on 174, sideswipe 107, single 13) is not the real one; synthetic images differ from real ones; clip names "
           "contain the true type but the model never sees them.")


def check4():
    import hashlib
    T.check_plan()
    for f, h in (("STAGE4_PLAN.txt", PLAN4_SHA), ("PROMPT_COT.txt", COT_SHA)):
        if hashlib.sha256((OUT / f).read_bytes()).hexdigest() != h:
            T.fail(f"{f} changed since STAGE4_SHA256.txt")


def read_rows(path, clips):
    if not path.is_file():
        T.fail(f"{path.name} missing")
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    A = pd.DataFrame(rows)
    if len(A) != 755 or A["rgb_path"].duplicated().any() or set(A["rgb_path"]) != set(clips):
        T.fail(f"{path.name} must hold each of the 755 fold-1 clips once (has {len(rows)} rows)")
    return A


def sessions(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.is_file() else []


def model_block(D, models, y, scen):
    res = {}
    for m in models:
        p = S2.enc(D[m])
        r = S2.metrics(y, p)
        r["bootstrap_scenario"] = S2.boot_scenario(y, p, scen)
        r["bootstrap_clip"] = S2.boot_clip(y, p)
        r["success"] = bool(r["macro_accuracy"] > 0.20 and r["bootstrap_scenario"]["ci95"][0] > 0.20)
        res[m] = r
    return res


def crop_split(D, models, y):
    out = {}
    for val in sorted(D["crop_cover"].unique()):
        s = (D["crop_cover"] == val).to_numpy()
        out[val] = {m: S2.metrics(y[s], S2.enc(D[m])[s]) for m in models}
    return out


def ci(b):
    return f"[{b['ci95'][0]:.3f}, {b['ci95'][1]:.3f}]"


def cm_lines(r, cols, indent="    "):
    L = [indent + " " * 16 + "".join(f"{c:>14}" for c in cols)]
    for i, t in enumerate(TYPES):
        row = r["confusion"][i][:len(cols)]
        n = sum(r["confusion"][i])
        L.append(f"{indent}{'true ' + t:<16}" + "".join(f"{f'{v} / {v / n:.2f}':>14}" for v in row))
    return L


def table_lines(res_models, models):
    L = [f"    {'model':<28}{'accuracy':>9}{'macro':>8}   {'scenario CI':<17}{'clip CI':<17}per-type recall "
         + "/".join(TYPES)]
    for m in models:
        r = res_models[m]
        L.append(f"    {m:<28}{r['accuracy']:>9.3f}{r['macro_accuracy']:>8.3f}   {ci(r['bootstrap_scenario']):<17}"
                 f"{ci(r['bootstrap_clip']):<17}" + " / ".join(S2.f3(r["recall"].get(t)) for t in TYPES))
    return L


def success_lines(res_models, models):
    L = []
    for m in models:
        r = res_models[m]
        b = r["bootstrap_scenario"]
        L.append(f"  {m}: macro {r['macro_accuracy']:.3f}; scenario 95% {ci(b)} (mean {b['mean']:.3f}); clip 95% "
                 f"{ci(r['bootstrap_clip'])}; RESULT: {'SUCCESS' if r['success'] else 'NOT MET'} (macro "
                 f"{'above' if r['macro_accuracy'] > 0.20 else 'not above'} 0.20; scenario interval "
                 f"{'excludes' if b['ci95'][0] > 0.20 else 'does not exclude'} 0.20)")
    return L


def split_lines(split, models, detail):
    L = []
    for val, mm in split.items():
        L.append(f"  {val} (n {mm[models[0]]['n']}): " + "; ".join(
            f"{m} {mm[m]['macro_accuracy']:.3f} / {mm[m]['accuracy']:.3f}" for m in models))
        for m in detail:
            r = mm[m]
            L.append(f"    {m} recall: " + ", ".join(f"{t} {r['recall'][t]:.3f} (n={r['n_per_type'][t]})" for t in r["recall"]))
    return L


def plot_panels(panels, ncols, path, foot):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nrows = (len(panels) + ncols - 1) // ncols
    ncol_cells = max(len(p[2]) for p in panels)
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.3 * ncol_cells * ncols + 2.2, 4.6 * nrows), dpi=150, squeeze=False)
    for k, (cm, title, cols) in enumerate(panels):
        ax = axes[k // ncols][k % ncols]
        c = np.array(cm, float)[:, :len(cols)]
        n = np.array(cm, float).sum(1, keepdims=True)
        rn = c / n
        ax.imshow(rn, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(5):
            for j in range(len(cols)):
                ax.text(j, i, f"{int(c[i, j])}\n{rn[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                        color="white" if rn[i, j] > 0.55 else "#1a1a1a")
        ax.set_xticks(range(len(cols)), [f"pred\n{t}" for t in cols], fontsize=8.5)
        ax.set_yticks(range(5), [f"true {t} (n={int(n[i, 0])})" if k % ncols == 0 else "" for i, t in enumerate(TYPES)],
                      fontsize=8.5)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(-.5, len(cols)), minor=True)
        ax.set_yticks(np.arange(-.5, 5), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0)
        ax.set_title(title, fontsize=9.5, loc="left")
    fig.text(0.01, 0.005, foot, fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def write_cm(r, cols, stem):
    c = np.array(r["confusion"], float)[:, :len(cols)]
    n = np.array(r["confusion"], float).sum(1, keepdims=True)
    idx = [f"true {t}" for t in TYPES]
    pd.DataFrame(c.astype(int), index=idx, columns=[f"pred {t}" for t in cols]).to_csv(OUT / f"{stem}_counts.csv")
    pd.DataFrame(c / n, index=idx, columns=[f"pred {t}" for t in cols]).to_csv(OUT / f"{stem}_rownorm.csv")


def header(title):
    return [title,
            "Synthetic only (755 fold-1 window-A clips); no real file. As STAGE4_PLAN.txt (sha256 "
            f"{PLAN4_SHA}); PROMPT_COT.txt sha256 {COT_SHA}; PLAN.txt sha256 {T.PLAN_SHA}; PROMPT.txt sha256 "
            f"{T.PROMPT_SHA}. Same model and loading as stage 3 (AMENDMENT_1; AMENDMENT_2 step 2). Earlier files and "
            "results unchanged; nothing committed.", ""]


def session_lines(ss, smoke_rows, smoke_fmt):
    L = []
    for r in smoke_rows:
        L.append("  smoke " + smoke_fmt(r))
    for s in ss:
        L.append(f"  session {s['start']} -> {s.get('end')}: {s.get('done_this_session')} clips in "
                 f"{s.get('seconds_this_session', 0) / 60:.1f} min (done before {s['done_before']}; total after "
                 f"{s.get('done_total')}); load {s.get('load_s', 0):.1f} s, GPU after load "
                 f"{s.get('mem_after_load_alloc_gb', 0):.2f} GB, 4-bit modules {s.get('linear4bit_modules')}; power start "
                 f"'{s.get('power_start')}', end '{s.get('power_end')}'")
    return L


# ------------------------------------------------------------------ part a

def calib(A):
    S = np.array(A["scores"].tolist(), float)
    if any(list(t) != TYPES for t in A["types"]):
        T.fail("score order differs from TYPES")
    m = S.max(1, keepdims=True)
    logp = S - (m + np.log(np.exp(S - m).sum(1, keepdims=True)))
    q = np.exp(logp).mean(0)
    return logp, q, [TYPES[i] for i in logp.argmax(1)], [TYPES[i] for i in (logp - np.log(q)).argmax(1)]


def part_a():
    names = ["stage4a_q.json", "stage4a_predictions.csv", "stage4a_metrics.json", "stage4a_confusion.png",
             "stage4a_report.txt"] + [f"stage4a_confusion_{k}_{s}.csv" for k in ("uncalibrated", "calibrated")
                                      for s in ("counts", "rownorm")]
    T.refuse(*[OUT / n for n in names])
    D = S2.load()
    clips = set(D["rgb_path"])
    A4 = read_rows(OUT / "stage4a_scores.jsonl", clips).set_index("rgb_path").loc[D["rgb_path"]].reset_index()
    A3 = read_rows(OUT / "stage3_scores.jsonl", clips).set_index("rgb_path").loc[D["rgb_path"]].reset_index()
    if set(zip(A4["frame_w"], A4["frame_h"])) != {(512, 288)} or any(list(g) != [8, 18, 32] for g in A4["video_grid_thw"]):
        T.fail("4a frame size or grid differs from STAGE4_PLAN.txt")
    out = {}
    for tag, A in (("stage4a", A4), ("stage3", A3)):
        logp, q, unc, cal = calib(A)
        if tag == "stage4a" and list(A["argmax_type"]) != unc:
            T.fail("4a argmax in the scores file differs from the recomputed argmax")
        D[f"{tag}_uncalibrated"], D[f"{tag}_calibrated"] = unc, cal
        for i, t in enumerate(TYPES):
            D[f"{tag}_p_{t}"] = np.exp(logp[:, i])
        out[tag] = {"q": q, "P": np.exp(logp)}
    models = ["stage4a_uncalibrated", "stage4a_calibrated", "stage3_uncalibrated", "stage3_calibrated",
              "majority_scenario_folds"]
    y = S2.enc(D["type"])
    scen = D["scenario_id"].to_numpy()
    res = {"n": len(D), "q": {k: dict(zip(TYPES, v["q"].tolist())) for k, v in out.items()},
           "models": model_block(D, models, y, scen), "splits": {"true_box_vs_crop": crop_split(D, models, y)}}
    res["answer_distribution"] = {m: {t: int((D[m] == t).sum()) for t in TYPES} for m in models[:4]}
    res["mean_p_by_true_type"] = {k: {t: dict(zip(TYPES, v["P"][y == i].mean(0).tolist())) for i, t in enumerate(TYPES)}
                                  for k, v in out.items()}
    res["same_prediction_4a_vs_stage3"] = {k: int((D[f"stage4a_{k}"] == D[f"stage3_{k}"]).sum())
                                           for k in ("uncalibrated", "calibrated")}
    P4 = out["stage4a"]["P"]
    res["max_p_4a"] = {"mean": float(P4.max(1).mean()), "median": float(np.median(P4.max(1))),
                       "share_above_0.9": float((P4.max(1) > 0.9).mean())}
    res["mass_4a"] = {"min": float(A4["mass"].min()), "median": float(A4["mass"].median())}
    res["timing_4a"] = {"score_s_mean": float(A4["score_s"].mean()), "prep_s_mean": float(A4["prep_s"].mean()),
                        "clip_s_mean": float(A4["clip_s"].mean()), "peak_alloc_gb_max": float(A4["peak_alloc_gb"].max()),
                        "peak_reserved_gb_max": float(A4["peak_reserved_gb"].max()),
                        "input_tokens": A4["input_tokens"].value_counts().sort_index().to_dict()}
    res["sessions"] = sessions(OUT / "stage4a_sessions.jsonl")
    smoke = [json.loads(l) for l in (OUT / "stage4a_smoke.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    (OUT / "stage4a_q.json").write_text(json.dumps(
        {"types": TYPES, "q": out["stage4a"]["q"].tolist(), "log_q": np.log(out["stage4a"]["q"]).tolist(), "n_clips": len(D),
         "source": "mean softmax over the 5 answer-string scores, stage 4a (full frame 512 x 288, PROMPT.txt), 755 fold-1 "
                   "window-A synthetic clips; no labels used",
         "note": "recorded only; q for the real run is not decided here"}, indent=1), encoding="utf-8")
    keep = ["rgb_path", "scenario_id", "type", "day_night", "t_star_inside", "crop_cover"] + \
           [f"{k}_p_{t}" for k in ("stage4a", "stage3") for t in TYPES] + models
    D[keep].to_csv(OUT / "stage4a_predictions.csv", index=False)
    R = res["models"]
    for k in ("uncalibrated", "calibrated"):
        if R[f"stage4a_{k}"]["n_invalid"]:
            T.fail("invalid predictions in a score-based model")
        write_cm(R[f"stage4a_{k}"], TYPES, f"stage4a_confusion_{k}")
    plot_panels([(R[m]["confusion"], f"{lab}: accuracy {R[m]['accuracy']:.3f}, macro {R[m]['macro_accuracy']:.3f}", TYPES)
                 for m, lab in (("stage3_uncalibrated", "Stage 3 crop, uncalibrated"),
                                ("stage3_calibrated", "Stage 3 crop, calibrated"),
                                ("stage4a_uncalibrated", "4a full frame, uncalibrated"),
                                ("stage4a_calibrated", "4a full frame, calibrated"))],
                2, OUT / "stage4a_confusion.png",
                "cell: count / row-normalised rate (colour = rate); 755 fold-1 synthetic clips; scores of the 5 answer "
                "strings; calibrated = argmax(log p - log q), q from the same run")
    (OUT / "stage4a_metrics.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    report_a(res, smoke, models)


def report_a(res, smoke, models):
    tm = res["timing_4a"]
    L = header("TYPE MODEL, OPTION 1 (ZERO-SHOT QWEN3-VL-8B): STAGE 4a REPORT, VIEW ONLY (FULL FRAME vs STAGE 3 CROP)")
    L += ["Run 4a changes only the view: the full 1920 x 1080 frame resized to 512 x 288 (aspect kept; grid [8, 18, 32]) "
          "instead of the 448 x 448 crop. PROMPT.txt unchanged (its sentence 'cropped around the area of the collision' "
          "is not true for the full frame; kept because only the view changes), scene 'not given'. Scoring exactly as "
          "stage 3; q from this run.", "", "1. RUN"]
    L += session_lines(res["sessions"], smoke, lambda r: (
        f"clip #{r['clip_index']}: argmax {r['argmax_type']}; {r['clip_s']:.2f} s; peak {r['peak_alloc_gb']:.2f} GB"))
    L += [f"  per clip: scoring mean {tm['score_s_mean']:.2f} s, frames mean {tm['prep_s_mean']:.2f} s, total mean "
          f"{tm['clip_s_mean']:.2f} s; max peak GPU allocated {tm['peak_alloc_gb_max']:.2f} GB (reserved "
          f"{tm['peak_reserved_gb_max']:.2f} GB); input tokens {tm['input_tokens']}",
          f"  mass: min {res['mass_4a']['min']:.4f}, median {res['mass_4a']['median']:.4f}; max p per clip: mean "
          f"{res['max_p_4a']['mean']:.3f}, median {res['max_p_4a']['median']:.3f}, share above 0.9 "
          f"{res['max_p_4a']['share_above_0.9']:.3f}",
          f"  same prediction as stage 3 on: uncalibrated {res['same_prediction_4a_vs_stage3']['uncalibrated']} / 755, "
          f"calibrated {res['same_prediction_4a_vs_stage3']['calibrated']} / 755", "",
          "2. BIAS q (mean p over the 755 clips; no labels; 4a recorded in stage4a_q.json; not decided for the real run)"]
    for k, q in res["q"].items():
        L.append(f"  {k}: " + "; ".join(f"{t} {v:.4g}" for t, v in q.items()))
    L.append("  mean p by true type (rows true; columns answer):")
    for k, mp in res["mean_p_by_true_type"].items():
        L.append(f"    {k}" + " " * (12 - len(k)) + "".join(f"{t:>11}" for t in TYPES))
        for a in TYPES:
            L.append(f"    {a:<12}" + "".join(f"{mp[a][b]:>11.3f}" for b in TYPES))
    L += ["", "3. SCORE (755 clips)"]
    R = res["models"]
    for m in models[:4]:
        r = R[m]
        L += [f"  {m}: accuracy {r['accuracy']:.3f}; macro accuracy {r['macro_accuracy']:.3f}",
              "    per-type recall: " + "; ".join(f"{t} {r['recall'][t]:.3f} (n={r['n_per_type'][t]})" for t in r["recall"]),
              "    answer distribution: " + ", ".join(f"{t} {v}" for t, v in res["answer_distribution"][m].items()),
              "    confusion matrix (rows true, columns predicted; counts / row-normalised):"] + cm_lines(r, TYPES, "      ")
    L += ["  files: stage4a_confusion_{uncalibrated,calibrated}_{counts,rownorm}.csv, stage4a_confusion.png (2 x 2: stage 3 "
          "crop top, 4a full frame bottom)", "",
          "  COMPARISON on the same 755 clips (scenario and clip 95% bootstrap intervals of macro accuracy; 2,000 draws, "
          "seed 0; q fixed in the bootstrap):"] + table_lines(R, models)
    L += ["    (majority_scenario_folds = the majority type of folds 0 and 2; a constant answer has macro accuracy 0.20.)", "",
          "4. SPLIT: true box vs the stage-2 crop (macro accuracy / accuracy; n)"]
    L += split_lines(res["splits"]["true_box_vs_crop"], models, models[:4])
    L += ["  (types are unevenly represented within a split group; compare models within a group.)", "",
          "5. SUCCESS RULE (PLAN.txt): macro accuracy above 0.20 with the 95% scenario bootstrap interval excluding 0.20 "
          "(2,000 draws, seed 0); clip interval reported next to it"]
    L += success_lines(R, models[:4])
    L += ["  Accuracy vs macro accuracy: the benchmark scores type by accuracy, calibration aims at macro accuracy; both "
          "are reported; the choice for the real run is left to the supervisor.",
          "  " + CAVEATS + " q is estimated on the same clips that are scored (no labels) and kept fixed in the bootstrap.",
          "", "6. FILES: STAGE4_PLAN.txt, STAGE4_SHA256.txt, stage4a_smoke.jsonl, stage4a_scores.jsonl, "
          "stage4a_sessions.jsonl, stage4a_q.json, stage4a_predictions.csv, stage4a_metrics.json, stage4a_confusion_*.csv/png, "
          "run_log_stage4*_*.txt; scripts type_vlm8b_stage4a_run.py, type_vlm8b_stage4_score.py."]
    (OUT / "stage4a_report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ------------------------------------------------------------------ part b

REL = {"same": r"\bsame direction",
       "opposite": r"\bopposite\b|\boncoming\b",
       "crossing": r"\bcross(?:ing|es|ed)?\b|\bperpendicular|\b90\s*(?:°|degrees?|-degree)|\bright angle"}
EXPECTED = {"head-on": {"opposite"}, "rear-end": {"same"}, "t-bone": {"crossing"}, "sideswipe": {"same", "opposite"},
            "single": set()}
RELS = ["same", "opposite", "crossing", "unclear"]


def step2_text(ans):
    """(text, marker found) as STAGE4_PLAN.txt."""
    blocks = list(re.finditer(r"\{[^{}]*\}", ans))
    json_start = blocks[-1].start() if blocks else len(ans)
    m2 = re.search(r"step\s*2", ans, flags=re.I)
    if not m2:
        return ans[:json_start], False
    m3 = re.search(r"step\s*3", ans[m2.end():], flags=re.I)
    end = m2.end() + m3.start() if m3 else (json_start if json_start > m2.start() else len(ans))
    return ans[m2.start():end], True


def relation(text):
    hit = [k for k, rx in REL.items() if re.search(rx, text, flags=re.I)]
    return hit[0] if len(hit) == 1 else "unclear"


def part_b():
    from type_vlm8b_stage4b_run import parse_last
    names = ["stage4b_predictions.csv", "stage4b_metrics.json", "stage4b_confusion.png", "stage4b_report.txt",
             "stage4b_confusion_counts.csv", "stage4b_confusion_rownorm.csv"]
    T.refuse(*[OUT / n for n in names])
    D = S2.load()
    A = read_rows(OUT / "stage4b_answers.jsonl", set(D["rgb_path"])).set_index("rgb_path").loc[D["rgb_path"]].reset_index()
    re_parsed = [parse_last(a)[0] for a in A["answer"]]
    if [None if pd.isna(v) else v for v in A["parsed_type"]] != re_parsed:
        T.fail("stored parsed types differ from a re-parse of the answers")
    D["stage4b_cot"] = [None if pd.isna(v) else v for v in A["final_type"]]
    D["stage2_greedy"] = D["final_type"]
    for c in ("answer", "parse_ok", "parse_reason", "new_tokens", "hit_token_limit", "stopped_at_eos", "gen_s",
              "s_per_new_token", "clip_s", "peak_alloc_gb", "peak_reserved_gb", "input_tokens", "last_json"):
        D[f"b_{c}"] = A[c].to_numpy()
    st = [step2_text(a) for a in D["b_answer"]]
    D["step2_marker"] = [s[1] for s in st]
    D["relation"] = [relation(s[0]) for s in st]
    models = ["stage4b_cot", "stage2_greedy", "majority_scenario_folds"]
    y = S2.enc(D["type"])
    scen = D["scenario_id"].to_numpy()
    res = {"n": len(D), "models": model_block(D, models, y, scen), "splits": {"true_box_vs_crop": crop_split(D, models, y)}}
    res["answer_distribution"] = {m: {**{t: int((D[m] == t).sum()) for t in TYPES},
                                      "invalid": int(D[m].isna().sum())} for m in models[:2]}
    inv = D[~D["b_parse_ok"].astype(bool)]
    res["invalid"] = {"count": int(len(inv)), "by_reason": inv["b_parse_reason"].value_counts().to_dict(),
                      "hit_token_limit": int(inv["b_hit_token_limit"].sum()),
                      "examples": [{"clip": Path_stem(r["rgb_path"]), "reason": r["b_parse_reason"],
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
    res["same_prediction_4b_vs_stage2"] = int((D["stage4b_cot"].fillna("invalid") == D["stage2_greedy"].fillna("invalid")).sum())
    # perception check
    tab = {t: {r: int(((D["type"] == t) & (D["relation"] == r)).sum()) for r in RELS} for t in TYPES}
    match = {t: (float(sum(tab[t][r] for r in EXPECTED[t]) / max(sum(tab[t].values()), 1)) if EXPECTED[t] else None)
             for t in TYPES}
    res["perception"] = {"table": tab, "share_matching_expected": match, "step2_marker_missing": int((~D["step2_marker"]).sum()),
                         "relation_vs_answer": {r: {t: int(((D["relation"] == r) & (D["stage4b_cot"] == t)).sum())
                                                    for t in TYPES} for r in RELS}}
    pick = sorted(np.random.default_rng(0).choice(len(D), size=20, replace=False).tolist())
    res["random_20"] = [{"index": j, "clip": Path_stem(D.loc[j, "rgb_path"]), "true_type": D.loc[j, "type"],
                         "parsed": D.loc[j, "stage4b_cot"], "relation": D.loc[j, "relation"],
                         "answer": D.loc[j, "b_answer"]} for j in pick]
    res["sessions"] = sessions(OUT / "stage4b_sessions.jsonl")
    smoke = [json.loads(l) for l in (OUT / "stage4b_smoke.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    keep = ["rgb_path", "scenario_id", "type", "day_night", "t_star_inside", "crop_cover", "stage4b_cot", "b_parse_ok",
            "b_parse_reason", "b_new_tokens", "b_hit_token_limit", "relation", "step2_marker", "stage2_greedy",
            "majority_scenario_folds"]
    D[keep].to_csv(OUT / "stage4b_predictions.csv", index=False)
    R = res["models"]
    write_cm(R["stage4b_cot"], COLS6, "stage4b_confusion")
    plot_panels([(R[m]["confusion"], f"{lab}: accuracy {R[m]['accuracy']:.3f}, macro {R[m]['macro_accuracy']:.3f}", COLS6)
                 for m, lab in (("stage2_greedy", "Stage 2: crop, PROMPT.txt"), ("stage4b_cot", "4b: crop, PROMPT_COT.txt"))],
                2, OUT / "stage4b_confusion.png",
                "cell: count / row-normalised rate (colour = rate); 755 fold-1 synthetic clips; greedy answers; an invalid "
                "answer counts as wrong")
    (OUT / "stage4b_metrics.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    report_b(res, smoke, models)


def Path_stem(p):
    return p.rsplit("/", 1)[-1].rsplit(".", 1)[0]


def report_b(res, smoke, models):
    g = res["generation"]
    L = header("TYPE MODEL, OPTION 1 (ZERO-SHOT QWEN3-VL-8B): STAGE 4b REPORT, PROMPT ONLY (CHAIN-OF-THOUGHT vs STAGE 2)")
    L += ["Run 4b changes only the prompt: PROMPT_COT.txt instead of PROMPT.txt; the crop exactly as stage 2 (448 x 448), "
          "scene 'not given', greedy generate with max_new_tokens 384. Type parsed from the LAST JSON object of the answer.",
          "", "1. RUN"]
    L += session_lines(res["sessions"], smoke, lambda r: (
        f"clip #{r['clip_index']}: parse_ok {r['parse_ok']}; new tokens {r['new_tokens']}; {r['clip_s']:.1f} s; peak "
        f"{r['peak_alloc_gb']:.2f} GB"))
    L += [f"  generation: new tokens mean {g['new_tokens_mean']:.1f}, median {g['new_tokens_median']:.0f}, max "
          f"{g['new_tokens_max']}; stopped at EOS {g['stopped_at_eos']}; hit the 384-token limit {g['hit_token_limit']}; "
          f"generate mean {g['gen_s_mean']:.1f} s (max {g['gen_s_max']:.1f}); {g['s_per_token_mean']:.3f} s per new token; "
          f"per clip {g['clip_s_mean']:.1f} s; total {g['total_h']:.2f} h; max peak GPU allocated {g['peak_alloc_gb_max']:.2f} GB "
          f"(reserved {g['peak_reserved_gb_max']:.2f} GB)", "",
          "2. SCORE (755 clips; an invalid answer counts as wrong)"]
    R = res["models"]
    for m in models[:2]:
        r = R[m]
        L += [f"  {m}: accuracy {r['accuracy']:.3f}; macro accuracy {r['macro_accuracy']:.3f}",
              "    per-type recall: " + "; ".join(f"{t} {r['recall'][t]:.3f} (n={r['n_per_type'][t]})" for t in r["recall"]),
              "    answer distribution: " + ", ".join(f"{t} {v}" for t, v in res["answer_distribution"][m].items()),
              "    confusion matrix (rows true, columns predicted; counts / row-normalised):"] + cm_lines(r, COLS6, "      ")
    iv = res["invalid"]
    L += [f"  4b invalid answers: {iv['count']} (by reason {iv['by_reason']}; of these, hit the token limit "
          f"{iv['hit_token_limit']}); first {len(iv['examples'])} examples (last 300 characters):"]
    for e in iv["examples"]:
        L.append(f"    {e['clip']}: {e['reason']}; new tokens {e['new_tokens']}; hit limit {e['hit_token_limit']}; ...{e['answer_end']!r}")
    L += [f"  same answer as stage 2 on {res['same_prediction_4b_vs_stage2']} / 755 clips",
          "  files: stage4b_confusion_counts.csv, stage4b_confusion_rownorm.csv, stage4b_confusion.png (stage 2 | 4b)", "",
          "  COMPARISON on the same 755 clips (scenario and clip 95% bootstrap intervals of macro accuracy; 2,000 draws, "
          "seed 0):"] + table_lines(R, models)
    L += ["    (majority_scenario_folds = the majority type of folds 0 and 2; a constant answer has macro accuracy 0.20.)", "",
          "3. SPLIT: true box vs the crop (macro accuracy / accuracy; n)"]
    L += split_lines(res["splits"]["true_box_vs_crop"], models, models[:2])
    pc = res["perception"]
    L += ["  (types are unevenly represented within a split group; compare models within a group.)", "",
          "4. PERCEPTION CHECK (descriptive; keyword rules fixed in STAGE4_PLAN.txt; negations not handled)",
          f"  step-2 marker missing in {pc['step2_marker_missing']} answers (whole answer before the last JSON used)",
          "  stated relation (columns) by true type (rows): counts / row share; expected: head-on opposite, rear-end same, "
          "t-bone crossing, sideswipe same or opposite",
          "    " + " " * 12 + "".join(f"{r:>14}" for r in RELS) + "   share as expected"]
    for t in TYPES:
        n = max(sum(pc["table"][t].values()), 1)
        sh = pc["share_matching_expected"][t]
        L.append(f"    {t:<12}" + "".join(f"{f'{pc[chr(116) + chr(97) + chr(98) + chr(108) + chr(101)][t][r]} / {pc['table'][t][r] / n:.2f}':>14}"
                                       for r in RELS) + f"   {'n/a' if sh is None else f'{sh:.3f}'}")
    L += ["  stated relation (rows) by the 4b answer (columns): counts",
          "    " + " " * 12 + "".join(f"{t:>11}" for t in TYPES)]
    for r in RELS:
        L.append(f"    {r:<12}" + "".join(f"{pc['relation_vs_answer'][r][t]:>11}" for t in TYPES))
    L += ["", "5. SUCCESS RULE (PLAN.txt): macro accuracy above 0.20 with the 95% scenario bootstrap interval excluding 0.20 "
          "(2,000 draws, seed 0); clip interval reported next to it"]
    L += success_lines(R, models[:2])
    L += ["  " + CAVEATS, "",
          "6. 20 RANDOM ANSWERS (numpy default_rng(0).choice(755, 20, replace=False) over the clips sorted by rgb_path)"]
    for e in res["random_20"]:
        L += [f"  [{e['index']}] {e['clip']}: true {e['true_type']}; parsed {e['parsed']}; stated relation {e['relation']}",
              "    " + e["answer"].replace("\n", "\n    ")]
    L += ["", "7. FILES: STAGE4_PLAN.txt, STAGE4_SHA256.txt, PROMPT_COT.txt, stage4b_smoke.jsonl, stage4b_answers.jsonl "
          "(full answers; no true types), stage4b_sessions.jsonl, stage4b_predictions.csv, stage4b_metrics.json, "
          "stage4b_confusion_*.csv/png, run_log_stage4*_*.txt; scripts type_vlm8b_stage4b_run.py, type_vlm8b_stage4_score.py."]
    (OUT / "stage4b_report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    check4()
    part = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else None
    if part == "a":
        part_a()
    elif part == "b":
        part_b()
    else:
        T.fail("usage: type_vlm8b_stage4_score.py --part a|b")

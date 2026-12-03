"""Type model, option 1, STAGE 3 SCORE: calibration of the zero-shot Qwen3-VL-8B answer scores, as
results/type_vlm8b/STAGE3_PLAN.txt. SYNTHETIC ONLY. CPU only, no model. Run with .venv-ml.

Uncalibrated prediction = argmax p; q = mean p over the 755 clips (no labels); calibrated = argmax(log p - log q),
with log p = scores - logsumexp(scores) (no underflow). Metrics, bootstraps (q kept fixed) and the crop split reuse
type_vlm8b_stage2_score.py, so they are computed exactly as stage 2. Comparison on the same clips: stage 2 greedy,
QLoRA epoch 1, majority baseline. Refuses to overwrite any output.
"""
import json

import numpy as np
import pandas as pd

import type_vlm8b as T
import type_vlm8b_stage2_score as S2

OUT = T.OUT
SCORES, SESSIONS, SMOKE = OUT / "stage3_scores.jsonl", OUT / "stage3_sessions.jsonl", OUT / "stage3_smoke.jsonl"
Q_JSON, PRED_CSV, MET_JSON = OUT / "stage3_q.json", OUT / "stage3_predictions.csv", OUT / "stage3_metrics.json"
CM = {k: (OUT / f"stage3_confusion_{k}_counts.csv", OUT / f"stage3_confusion_{k}_rownorm.csv")
      for k in ("uncalibrated", "calibrated")}
CM_PNG, REPORT = OUT / "stage3_confusion.png", OUT / "stage3_report.txt"
TYPES = T.TYPES
MODELS = ["stage3_uncalibrated", "stage3_calibrated", "stage2_greedy", "qlora_epoch1", "majority_scenario_folds",
          "majority_leave_one_map_out"]


def logsumexp(a):
    m = a.max(1, keepdims=True)
    return m + np.log(np.exp(a - m).sum(1, keepdims=True))


def load():
    D = S2.load()  # fold-1 rows, stage-2 answers, crop_cover, comparison predictions (checks 755 clips)
    rows = [json.loads(l) for l in SCORES.read_text(encoding="utf-8").splitlines() if l.strip()]
    A = pd.DataFrame(rows)
    if len(A) != 755 or set(A["rgb_path"]) != set(D["rgb_path"]) or A["rgb_path"].duplicated().any():
        T.fail(f"stage3_scores.jsonl must hold each of the 755 clips once (has {len(A)} rows)")
    if any(list(t) != TYPES for t in A["types"]):
        T.fail("score order differs from TYPES")
    A = A.rename(columns={c: f"s3_{c}" for c in A.columns if c != "rgb_path"})
    return D.merge(A, on="rgb_path", validate="1:1").sort_values("rgb_path").reset_index(drop=True)


def plot(cms, titles, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=150)
    for k, (ax, cm, title) in enumerate(zip(axes, cms, titles)):
        c = np.array(cm, float)[:, :5]
        rn = c / c.sum(1, keepdims=True)
        ax.imshow(rn, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{int(c[i, j])}\n{rn[i, j]:.2f}", ha="center", va="center", fontsize=9,
                        color="white" if rn[i, j] > 0.55 else "#1a1a1a")
        ax.set_xticks(range(5), [f"pred\n{t}" for t in TYPES], fontsize=9)
        ax.set_yticks(range(5), [f"true {t} (n={int(c[i].sum())})" if k == 0 else "" for i, t in enumerate(TYPES)],
                      fontsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(-.5, 5), minor=True)
        ax.set_yticks(np.arange(-.5, 5), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0)
        ax.set_title(title, fontsize=10, loc="left")
    fig.text(0.01, 0.01, "cell: count / row-normalised rate (colour = rate); 755 fold-1 synthetic clips; "
                         "no invalid answers (scores of the 5 strings)", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main():
    T.check_plan()
    T.refuse(Q_JSON, PRED_CSV, MET_JSON, CM_PNG, REPORT, *[p for v in CM.values() for p in v])
    D = load()
    S = np.array(D["s3_scores"].tolist(), float)
    logp = S - logsumexp(S)
    P = np.exp(logp)
    q = P.mean(0)
    logq = np.log(q)
    D["stage3_uncalibrated"] = [TYPES[i] for i in logp.argmax(1)]
    D["stage3_calibrated"] = [TYPES[i] for i in (logp - logq).argmax(1)]
    D["stage2_greedy"] = D["final_type"]
    if not (D["stage3_uncalibrated"] == D["s3_argmax_type"]).all():
        T.fail("argmax from the scores file differs from the recomputed argmax")
    for i, t in enumerate(TYPES):
        D[f"p_{t}"] = P[:, i]
    y = S2.enc(D["type"])
    scen = D["scenario_id"].to_numpy()
    res = {"n": len(D), "q": dict(zip(TYPES, q.tolist())), "log_q": dict(zip(TYPES, logq.tolist())), "models": {},
           "splits": {}}
    for m in MODELS:
        p = S2.enc(D[m])
        r = S2.metrics(y, p)
        r["bootstrap_scenario"] = S2.boot_scenario(y, p, scen)
        r["bootstrap_clip"] = S2.boot_clip(y, p)
        r["success"] = bool(r["macro_accuracy"] > 0.20 and r["bootstrap_scenario"]["ci95"][0] > 0.20)
        res["models"][m] = r
    res["splits"]["true_box_vs_crop"] = {}
    for val in sorted(D["crop_cover"].unique()):
        s = (D["crop_cover"] == val).to_numpy()
        res["splits"]["true_box_vs_crop"][val] = {m: S2.metrics(y[s], S2.enc(D[m])[s]) for m in MODELS}
    res["answer_distribution"] = {m: {t: int((D[m] == t).sum()) for t in TYPES} for m in MODELS[:3]}
    agree = D["stage3_uncalibrated"] == D["stage2_greedy"]
    res["agreement_uncalibrated_vs_stage2"] = {"n_agree": int(agree.sum()), "n": len(D), "rate": float(agree.mean())}
    res["differences_uncalibrated_vs_stage2"] = [
        {"clip": r["clip"], "stage2_raw": r["raw_answer"], "stage2_final": r["final_type"],
         "uncalibrated": r["stage3_uncalibrated"], "p": {t: round(float(r[f"p_{t}"]), 4) for t in TYPES},
         "score_uncal_minus_stage2": float(r["s3_scores"][TYPES.index(r["stage3_uncalibrated"])]
                                           - r["s3_scores"][TYPES.index(r["final_type"])]),
         "first_token_logprob_equal": bool(r["s3_token_logprobs"][r["stage3_uncalibrated"]][0]
                                           == r["s3_token_logprobs"][r["final_type"]][0])}
        for _, r in D[~agree].iterrows()]
    top2 = np.sort(S, 1)[:, -1] - np.sort(S, 1)[:, -2]
    res["near_ties_top2_gap_below_1e-3"] = int((top2 < 1e-3).sum())
    res["calibration_changed"] = int((D["stage3_uncalibrated"] != D["stage3_calibrated"]).sum())
    res["change_matrix_uncal_to_cal"] = {a: {b: int(((D["stage3_uncalibrated"] == a) & (D["stage3_calibrated"] == b)).sum())
                                             for b in TYPES} for a in TYPES}
    res["mean_p_by_true_type"] = {t: dict(zip(TYPES, P[(y == i)].mean(0).tolist())) for i, t in enumerate(TYPES)}
    res["max_p"] = {"mean": float(P.max(1).mean()), "median": float(np.median(P.max(1))),
                    "share_above_0.9": float((P.max(1) > 0.9).mean())}
    mass = D["s3_mass"].to_numpy()
    res["mass"] = {"min": float(mass.min()), "median": float(np.median(mass)), "mean": float(mass.mean())}
    res["timing"] = {"score_s_mean": float(D["s3_score_s"].mean()), "score_s_max": float(D["s3_score_s"].max()),
                     "prep_s_mean": float(D["s3_prep_s"].mean()),
                     "peak_alloc_gb_max": float(D["s3_peak_alloc_gb"].max()),
                     "peak_reserved_gb_max": float(D["s3_peak_reserved_gb"].max())}
    res["sessions"] = [json.loads(l) for l in SESSIONS.read_text(encoding="utf-8").splitlines() if l.strip()]
    res["smoke"] = [{k: r[k] for k in ("clip", "argmax_type", "greedy_raw", "stage2_final_type",
                                       "greedy_tokens_equal_argmax_candidate", "max_abs_logprob_diff", "mass")}
                    for r in (json.loads(l) for l in SMOKE.read_text(encoding="utf-8").splitlines() if l.strip())]
    # files
    Q_JSON.write_text(json.dumps({"types": TYPES, "q": q.tolist(), "log_q": logq.tolist(), "n_clips": len(D),
                                  "source": "mean softmax over the 5 answer-string scores, 755 fold-1 window-A synthetic "
                                            "clips (stage3_scores.jsonl); no labels used",
                                  "note": "recorded only; q for the real run is not decided here (STAGE3_PLAN.txt)"},
                                 indent=1), encoding="utf-8")
    keep = ["rgb_path", "scenario_id", "type", "day_night", "t_star_inside", "crop_cover"] + [f"p_{t}" for t in TYPES] \
        + ["s3_mass"] + MODELS
    D[keep].to_csv(PRED_CSV, index=False)
    idx = [f"true {t}" for t in TYPES]
    for k, m in (("uncalibrated", "stage3_uncalibrated"), ("calibrated", "stage3_calibrated")):
        c = np.array(res["models"][m]["confusion"], float)
        if c[:, 5].sum() != 0:
            T.fail("invalid predictions in a score-based model")
        c = c[:, :5]
        pd.DataFrame(c.astype(int), index=idx, columns=[f"pred {t}" for t in TYPES]).to_csv(CM[k][0])
        pd.DataFrame(c / c.sum(1, keepdims=True), index=idx, columns=[f"pred {t}" for t in TYPES]).to_csv(CM[k][1])
    U, Cc = res["models"]["stage3_uncalibrated"], res["models"]["stage3_calibrated"]
    plot([U["confusion"], Cc["confusion"]],
         [f"Uncalibrated (argmax p): accuracy {U['accuracy']:.3f}, macro {U['macro_accuracy']:.3f}",
          f"Calibrated (argmax log p - log q): accuracy {Cc['accuracy']:.3f}, macro {Cc['macro_accuracy']:.3f}"], CM_PNG)
    MET_JSON.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    write_report(res)


def ci(b):
    return f"[{b['ci95'][0]:.3f}, {b['ci95'][1]:.3f}]"


def write_report(res):
    tm = res["timing"]
    ag = res["agreement_uncalibrated_vs_stage2"]
    L = ["TYPE MODEL, OPTION 1 (ZERO-SHOT QWEN3-VL-8B ON A CROP): STAGE 3 REPORT, CALIBRATION",
         "Synthetic only (755 fold-1 window-A clips); no real file. As STAGE3_PLAN.txt: same model, loading (AMENDMENT_1, "
         "AMENDMENT_2 step 2), clips, crops and PROMPT.txt as stage 2. Calibration after Zhao et al., \"Calibrate Before "
         "Use\", ICML 2021 (arXiv 2102.09690), variant: bias q = mean answer probabilities over the unlabeled clips "
         "instead of a content-free input. PLAN.txt, PROMPT.txt, the amendments, STAGE2_NOTE.txt and earlier results "
         "unchanged; nothing committed.",
         f"PLAN.txt sha256 {T.PLAN_SHA}; PROMPT.txt sha256 {T.PROMPT_SHA}.", "",
         "1. RUN"]
    for s in res["smoke"]:
        L.append(f"  smoke {s['clip']}: argmax {s['argmax_type']}; greedy {s['greedy_raw']!r}; stage 2 "
                 f"{s['stage2_final_type']}; greedy tokens = argmax candidate {s['greedy_tokens_equal_argmax_candidate']}; "
                 f"max |log-prob difference| {s['max_abs_logprob_diff']:.2e}; mass {s['mass']:.4f}")
    for s in res["sessions"]:
        L.append(f"  session {s['start']} -> {s.get('end')}: {s.get('done_this_session')} clips in "
                 f"{s.get('seconds_this_session', 0) / 60:.1f} min (done before {s['done_before']}; total after "
                 f"{s.get('done_total')}); load {s.get('load_s', 0):.1f} s, GPU after load "
                 f"{s.get('mem_after_load_alloc_gb', 0):.2f} GB, 4-bit modules {s.get('linear4bit_modules')}; power start "
                 f"'{s.get('power_start')}', end '{s.get('power_end')}'")
    L += [f"  per clip: scoring mean {tm['score_s_mean']:.2f} s (max {tm['score_s_max']:.2f}), frames mean "
          f"{tm['prep_s_mean']:.2f} s; max peak GPU allocated {tm['peak_alloc_gb_max']:.2f} GB (reserved "
          f"{tm['peak_reserved_gb_max']:.2f} GB)",
          f"  mass (model probability that the answer is exactly one of the 5 strings): min {res['mass']['min']:.4f}, "
          f"median {res['mass']['median']:.4f}, mean {res['mass']['mean']:.4f}",
          f"  max p per clip: mean {res['max_p']['mean']:.3f}, median {res['max_p']['median']:.3f}, share above 0.9 "
          f"{res['max_p']['share_above_0.9']:.3f}",
          f"  CHECK uncalibrated vs stage-2 greedy answer: agree on {ag['n_agree']} of {ag['n']} clips ({ag['rate']:.4f}); "
          f"{ag['n'] - ag['n_agree']} differences:"]
    for d in res["differences_uncalibrated_vs_stage2"]:
        L.append(f"    {d['clip']}: stage 2 {d['stage2_raw']!r} -> {d['stage2_final']}; uncalibrated {d['uncalibrated']}; p {d['p']}; "
                 f"score difference {d['score_uncal_minus_stage2']:.2e}; first-token log-probabilities equal "
                 f"{d['first_token_logprob_equal']}")
    L.append(f"    clips whose top two scores differ by less than 1e-3: {res['near_ties_top2_gap_below_1e-3']}. Where the "
             "first answer tokens of two types have equal log-probabilities (equal bf16 logits), greedy decoding takes the "
             "lower token id (torch argmax returns the first maximum; 's' of sideswipe is id 82, the lowest first token), "
             "while the summed score is decided by later-token log-probabilities that differ from 0 by less than 1e-6 "
             "(float rounding). Such differences are ties at the model's precision, not scoring errors.")
    L += ["", "2. BIAS q (mean p over the 755 clips; no labels used; recorded in stage3_q.json; NOT decided for the real run)",
          "  " + "; ".join(f"{t} {v:.4f}" for t, v in res["q"].items()),
          f"  calibration changed {res['calibration_changed']} of 755 predictions; uncalibrated (rows) -> calibrated "
          "(columns):",
          "    " + " " * 12 + "".join(f"{t:>11}" for t in TYPES)]
    for a in TYPES:
        L.append(f"    {a:<12}" + "".join(f"{res['change_matrix_uncal_to_cal'][a][b]:>11}" for b in TYPES))
    L += ["  mean p by true type (rows true; columns answer):",
          "    " + " " * 12 + "".join(f"{t:>11}" for t in TYPES)]
    for a in TYPES:
        L.append(f"    {a:<12}" + "".join(f"{res['mean_p_by_true_type'][a][b]:>11.3f}" for b in TYPES))
    L += ["", "3. SCORE (755 clips)"]
    for m, name in (("stage3_uncalibrated", "UNCALIBRATED (argmax p)"), ("stage3_calibrated", "CALIBRATED (argmax log p - log q)")):
        r = res["models"][m]
        L += [f"  {name}: accuracy {r['accuracy']:.3f}; macro accuracy {r['macro_accuracy']:.3f}",
              "    per-type recall: " + "; ".join(f"{t} {r['recall'][t]:.3f} (n={r['n_per_type'][t]})" for t in r["recall"]),
              "    answer distribution: " + ", ".join(f"{t} {v}" for t, v in res["answer_distribution"][m].items()),
              "    confusion matrix (rows true, columns predicted; counts / row-normalised):",
              "      " + " " * 16 + "".join(f"{c:>14}" for c in TYPES)]
        for i, t in enumerate(TYPES):
            row = r["confusion"][i][:5]
            n = sum(row)
            L.append(f"      {'true ' + t:<16}" + "".join(f"{f'{v} / {v / n:.2f}':>14}" for v in row))
    L += ["  files: stage3_confusion_{uncalibrated,calibrated}_{counts,rownorm}.csv, stage3_confusion.png (side by side)", "",
          "  COMPARISON on the same 755 clips (scenario and clip 95% bootstrap intervals of macro accuracy; 2,000 draws, "
          "seed 0; for the calibrated model q is kept fixed):",
          f"    {'model':<28}{'accuracy':>9}{'macro':>8}   {'scenario CI':<17}{'clip CI':<17}per-type recall "
          + "/".join(TYPES)]
    for m in MODELS:
        r = res["models"][m]
        L.append(f"    {m:<28}{r['accuracy']:>9.3f}{r['macro_accuracy']:>8.3f}   {ci(r['bootstrap_scenario']):<17}"
                 f"{ci(r['bootstrap_clip']):<17}" + " / ".join(S2.f3(r["recall"].get(t)) for t in TYPES))
    L += ["    (stage2_greedy = the stage-2 answers; majority_scenario_folds = the majority type of folds 0 and 2; "
          "majority_leave_one_map_out = the majority type of the other maps; a constant answer has macro accuracy 0.20.)",
          "", "4. SPLIT: true box vs crop (macro accuracy / accuracy; n)"]
    for val, mm in res["splits"]["true_box_vs_crop"].items():
        n = mm[MODELS[0]]["n"]
        L.append(f"  {val} (n {n}): " + "; ".join(f"{m} {mm[m]['macro_accuracy']:.3f} / {mm[m]['accuracy']:.3f}"
                                                for m in MODELS))
        for m in MODELS[:2]:
            r = mm[m]
            L.append(f"    {m} recall: " + ", ".join(f"{t} {r['recall'][t]:.3f} (n={r['n_per_type'][t]})" for t in r["recall"]))
    L += ["  (types are unevenly represented within a split group; compare models within a group.)", "",
          "5. SUCCESS RULE (PLAN.txt): macro accuracy above 0.20 with the 95% scenario bootstrap interval excluding 0.20 "
          "(2,000 draws, seed 0); clip interval reported next to it (STAGE2_NOTE.txt)"]
    for m in ("stage3_uncalibrated", "stage3_calibrated"):
        r = res["models"][m]
        b = r["bootstrap_scenario"]
        L.append(f"  {m}: macro {r['macro_accuracy']:.3f}; scenario 95% {ci(b)} (mean {b['mean']:.3f}); clip 95% "
                 f"{ci(r['bootstrap_clip'])}; RESULT: {'SUCCESS' if r['success'] else 'NOT MET'} (macro "
                 f"{'above' if r['macro_accuracy'] > 0.20 else 'not above'} 0.20; scenario interval "
                 f"{'excludes' if b['ci95'][0] > 0.20 else 'does not exclude'} 0.20)")
    L += ["  Accuracy vs macro accuracy: the benchmark scores type by accuracy, while calibration aims at balance across "
          "types (macro accuracy). Both are reported above; which one decides the real run is left to the supervisor.",
          "  Caveats: q is estimated on the same 755 clips that are scored (no labels used, but not held out); q is kept "
          "fixed in the bootstrap, so the intervals leave out the variation of q; fold 1 has 5 scenarios, each one type, "
          "so the scenario interval is wide and the clip interval (clips treated as independent) too narrow; the fold-1 "
          "type mix (rear-end 277, t-bone 184, head-on 174, sideswipe 107, single 13) is not the real one, so a q from "
          "these clips carries this mix; synthetic images differ from real ones. Clip names contain the true type; the "
          "model never saw them.", "",
          "6. FILES: STAGE3_PLAN.txt; stage3_smoke.jsonl; stage3_scores.jsonl (per clip: 5 scores, p, per-token "
          "log-probabilities, prefix log-probability, mass, timing, peak GPU memory; no true types); stage3_sessions.jsonl; "
          "stage3_q.json; stage3_predictions.csv; stage3_metrics.json; stage3_confusion_*.csv/png; run_log_stage3_*.txt; "
          "scripts type_vlm8b_stage3_run.py, type_vlm8b_stage3_score.py."]
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()

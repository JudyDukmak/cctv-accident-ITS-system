"""Type model, option 1, STAGE 4b with AMENDMENT_4 (results/type_vlm8b/AMENDMENT_4.txt).
Loading: as AMENDMENT_1 + AMENDMENT_2 step 2, then AMENDMENT_3 (lm_head computed on the CPU), then AMENDMENT_4: the
input embedding (embed_tokens, the other module AMENDMENT_2 step 2 offloads, also [151936, 4096] bf16 = 1.16 GiB)
looked up on the CPU instead of accelerate copying its whole weight to the GPU at every forward. After both, no module
is offloaded. Same weights and dtypes; an embedding lookup is an exact row copy, so the numbers do not change.
Sample (AMENDMENT_4): 4b runs on a stratified random sample of 150 of the 755 fold-1 clips (stage4b_sample150.json).
The stage-3 / stage-4 code is imported unchanged; only R3.load_model is wrapped at run time.
SYNTHETIC ONLY. Writes no true type, except --score.

  --sample  (any venv, CPU) draw the 150-clip sample -> stage4b_sample150.json (refuses to overwrite). Prints counts.
  --equiv   (.venv-vlm, GPU) equivalence check on the 5 stage-1 clips with the OLD PROMPT.txt and the stage-2 crop, as
            AMENDMENT_3 -> stage4b_amend4_equiv.jsonl / .json. Exit 0 pass, 3 fail, 1 error.
  --smoke   (.venv-vlm, GPU) the 4b smoke test (5 stage-1 clips, PROMPT_COT.txt) -> stage4b_smoke_amend4.jsonl; gate:
            peak GPU allocated <= 7.5 GB on every clip and >= 4 of 5 answers parse -> stage4b_amend4_smoke_gate.json.
  --full    (.venv-vlm, GPU) the 150 sample clips, resumable -> stage4b_answers_150.jsonl, stage4b_sessions_150.jsonl.
            Logs seconds per clip and the expected end after 20 clips (and every 25). Power checked every 50 clips.
  --score   (.venv-ml, CPU) stage4b_report.txt etc. on the 150 clips, with stage 2 and stage 3 on the same clips.
Prints clip numbers, not names or true types (except --score's report).
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np

import type_vlm8b as T
import type_vlm8b_stage4b_amend3 as M3

OUT = T.OUT
AMEND4 = OUT / "AMENDMENT_4.txt"
AMEND4_SHA = "37002037105d20885cba970cef242b2fd6b1101d07e1a8fbbf256e54eb24523d"
SAMPLE = OUT / "stage4b_sample150.json"
SAMPLE_SHA = "c1423a78021f7f6ab4572b4a48a14ea336dc6bd0c6201170e4b13fbb7a35d098"
EQUIV_JSONL, EQUIV_JSON = OUT / "stage4b_amend4_equiv.jsonl", OUT / "stage4b_amend4_equiv.json"
SMOKE, SMOKE_GATE = OUT / "stage4b_smoke_amend4.jsonl", OUT / "stage4b_amend4_smoke_gate.json"
ANS150, SESS150 = OUT / "stage4b_answers_150.jsonl", OUT / "stage4b_sessions_150.jsonl"
STAGE3_SCORES = OUT / "stage3_scores.jsonl"
N_SAMPLE, SEED = 150, 0
PEAK_MAX, MIN_PARSE, SCORE_TOL = M3.PEAK_MAX, M3.MIN_PARSE, M3.SCORE_TOL
POWER_EVERY, LOG_AT, LOG_EVERY = 50, 20, 25
now, sha, write_json, require = M3.now, M3.sha, M3.write_json, M3.require


def check():
    M3.check()  # stage-4 files and amendments 1-3 unchanged
    for f, h in ((AMEND4, AMEND4_SHA), (SAMPLE, SAMPLE_SHA)):
        if not f.is_file() or sha(f) != h:
            T.fail(f"{f.name} missing or changed since it was written")


# ------------------------------------------------------------------ loading fix

def offloaded(model):
    """Names of the modules that still have an accelerate hook with offload=True."""
    return [n for n, m in model.named_modules() if getattr(getattr(m, "_hf_hook", None), "offload", False)]


def stored_weight(module, what):
    import torch
    hook = getattr(module, "_hf_hook", None)
    if hook is None or not getattr(hook, "offload", False):
        T.fail(f"{what} has no offload hook; the model was not loaded as AMENDMENT_2 step 2")
    wm = hook.weights_map
    ds = getattr(wm, "dataset", wm)
    keys = [k for k in iter(wm) if k.endswith("weight")]
    if len(keys) != 1:
        T.fail(f"expected one stored {what} weight, found {keys}")
    w = ds[keys[0]]
    if w.device.type != "cpu" or w.dtype != torch.bfloat16:
        T.fail(f"stored {what} weight is {w.device} {w.dtype}")
    return hook, keys[0], w


def make_cpu_embedding(w, padding_idx):
    import torch

    class CpuEmbedding(torch.nn.Module):
        """Embedding lookup on the CPU with the stored bf16 weight; the rows go to the device of the token ids."""

        def __init__(self):
            super().__init__()
            self.weight = w  # plain tensor attribute (not a parameter / buffer): nothing moves it to the GPU
            self.num_embeddings, self.embedding_dim = w.shape
            self.padding_idx = padding_idx
            self.calls, self.positions = 0, 0

        def forward(self, ids):
            dev = ids.device
            self.calls += 1
            self.positions += int(ids.numel())
            return torch.nn.functional.embedding(ids.to("cpu"), self.weight, self.padding_idx).to(dev)

    return CpuEmbedding()


def cpu_embed(model):
    """AMENDMENT_4: replace the offloaded embed_tokens by a CPU lookup with the same stored weight."""
    from accelerate.hooks import remove_hook_from_module
    emb = model.get_input_embeddings()
    names = [n for n, m in model.named_modules() if m is emb]
    if len(names) != 1:
        T.fail(f"input embedding found under {names}")
    name = names[0]
    for k in ("max_norm", "scale_grad_by_freq", "sparse"):
        if getattr(emb, k, None) not in (None, False):
            T.fail(f"embed_tokens has {k}={getattr(emb, k)}; AMENDMENT_4 assumes the defaults")
    hook, key, w = stored_weight(emb, "embed_tokens")
    if tuple(w.shape) != (emb.num_embeddings, emb.embedding_dim):
        T.fail(f"stored embed_tokens weight shape {tuple(w.shape)}")
    remove_hook_from_module(emb)
    new = make_cpu_embedding(w.contiguous(), emb.padding_idx)
    parent, child = name.rsplit(".", 1)
    setattr(model.get_submodule(parent), child, new)
    if model.get_input_embeddings() is not new:
        T.fail("get_input_embeddings() does not return the CPU embedding after the swap")
    return {"module": name, "stored_key": key, "shape": list(w.shape), "dtype": str(w.dtype), "device": str(w.device),
            "padding_idx": emb.padding_idx, "hook_removed": type(hook).__name__}


def patch_loader():
    import torch
    import type_vlm8b_stage3_run as R3
    orig = R3.load_model

    def load_model_amend4(sess):
        model = orig(sess)
        sess["lm_head_amendment_3"] = M3.cpu_head(model)
        sess["embed_amendment_4"] = cpu_embed(model)
        left = offloaded(model)
        if left:
            T.fail(f"modules still offloaded after AMENDMENT_3 + 4: {left}")
        torch.cuda.empty_cache()
        sess.update(amendment_3_sha256=M3.AMEND3_SHA, amendment_4_sha256=AMEND4_SHA,
                    lm_head="computed on the CPU (AMENDMENT_3)", embed_tokens="looked up on the CPU (AMENDMENT_4)",
                    offloaded_after=left, mem_after_cpu_modules_alloc_gb=torch.cuda.memory_allocated() / 2 ** 30)
        print(f"{now()} AMENDMENT_3 + 4: lm_head and embed_tokens on the CPU ({sess['embed_amendment_4']}); "
              f"offloaded modules left {left}; GPU allocated {sess['mem_after_cpu_modules_alloc_gb']:.2f} GB", flush=True)
        return model

    R3.load_model = load_model_amend4
    return R3


# ------------------------------------------------------------------ sample

def draw_sample():
    T.refuse(SAMPLE)
    clips = T.load_clips()
    types = [c[1]["type"] for c in clips]
    if set(types) != set(T.TYPES):
        T.fail(f"unexpected types {sorted(set(types))}")
    others = [t for t in T.TYPES if t != "single"]
    n_single = types.count("single")
    base, extra = divmod(N_SAMPLE - n_single, len(others))
    quota = {t: base + (1 if i < extra else 0) for i, t in enumerate(others)}
    quota["single"] = n_single
    rng = np.random.default_rng(SEED)
    pick = []
    for t in T.TYPES:  # fixed order; "single" (all clips, no draw) is last
        idx = [j for j, tt in enumerate(types) if tt == t]
        if quota[t] > len(idx):
            T.fail(f"quota {quota[t]} for {t} exceeds its {len(idx)} clips")
        pick += idx if quota[t] == len(idx) else [int(v) for v in rng.choice(idx, size=quota[t], replace=False)]
    pick = sorted(pick)
    if len(pick) != N_SAMPLE or len(set(pick)) != N_SAMPLE:
        T.fail("sample size wrong")
    obj = {"written": now(), "n": N_SAMPLE, "of": len(clips), "seed": SEED,
           "rule": ("stratified by true type: all single clips; the rest split as evenly as possible over head-on, "
                    "rear-end, t-bone, sideswipe (remainder to the earliest of these in that order); within a type, "
                    "numpy default_rng(0).choice(indices of that type in the 755 sorted by rgb_path, size, "
                    "replace=False), types drawn in the order head-on, rear-end, t-bone, sideswipe from one generator"),
           "quota_per_type": quota, "n_per_type_in_fold1": {t: types.count(t) for t in T.TYPES},
           "clip_index": pick, "rgb_path": [clips[j][0] for j in pick]}
    SAMPLE.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    print(f"{now()} wrote {SAMPLE.name}: {N_SAMPLE} clips; quota {quota}; sha256 {sha(SAMPLE)}")


def read_sample(clips):
    S = json.loads(SAMPLE.read_text(encoding="utf-8"))
    if len(S["clip_index"]) != N_SAMPLE or [clips[j][0] for j in S["clip_index"]] != S["rgb_path"]:
        T.fail(f"{SAMPLE.name} does not match the 755 clips")
    return S


# ------------------------------------------------------------------ equivalence check and smoke gate

def equiv():
    import torch
    import vlm_zero_shot as vz
    from transformers import AutoProcessor
    check()
    T.refuse(EQUIV_JSONL, EQUIV_JSON)
    R3 = patch_loader()
    summ = {"start": now(), "amendment_3_sha256": M3.AMEND3_SHA, "amendment_4_sha256": AMEND4_SHA,
            "tolerance": SCORE_TOL, "pass": False, "reason": "", "clips": []}
    try:
        proc = AutoProcessor.from_pretrained(T.REPO_ID, revision=T.REV)
        pre, cand = R3.candidates(proc.tokenizer)
        clips = T.load_clips()
        pick = M3.pick5(clips)
        s2, s3 = R3.read_done(OUT / "stage2_answers.jsonl"), R3.read_done(OUT / "stage3_scores.jsonl")
        text_in = T.prompt_text("not given")
        summ["power_start"] = R3.wait_for_mains(vz, "start")
        sess = {}
        model = R3.load_model(sess)
        summ.update({k: sess[k] for k in ("load_s", "mem_after_load_alloc_gb", "linear4bit_modules",
                                          "mem_after_cpu_modules_alloc_gb", "lm_head_amendment_3", "embed_amendment_4",
                                          "offloaded_after")})
        with open(EQUIV_JSONL, "x", encoding="utf-8") as f:
            for j in pick:
                p, man, meta, e1 = clips[j]
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                x, prep, ci = R3.build(proc, p, man, meta, e1, text_in)
                n_in = int(x["input_ids"].shape[1])
                model.model.rope_deltas = None
                t0 = time.perf_counter()
                with torch.no_grad():
                    out = model.generate(**x, max_new_tokens=T.MAX_NEW, do_sample=False, use_cache=True,
                                         temperature=None, top_p=None, top_k=None)
                gen_s = time.perf_counter() - t0
                raw = proc.batch_decode(out[:, n_in:].cpu(), skip_special_tokens=True)[0]
                (scores, tok_lp, prefix_lp), sc_s = R3.timed_score(model, x, pre, cand)
                sv = [scores[t] for t in T.TYPES]
                ref = s3[p]["scores"]
                diff = [abs(a - b) for a, b in zip(sv, ref)]
                row = {"clip_index": j, "rgb_path": p, "answer": raw, "stage2_answer": s2[p]["raw_answer"],
                       "answer_equal": raw == s2[p]["raw_answer"], "scores": sv, "stage3_scores": ref,
                       "abs_diff": diff, "max_abs_diff": max(diff), "scores_within_tol": max(diff) <= SCORE_TOL,
                       "new_tokens": int(out.shape[1] - n_in), "gen_s": gen_s, "score_s": sc_s,
                       "peak_alloc_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
                       "peak_reserved_gb": torch.cuda.max_memory_reserved() / 2 ** 30, "time": now()}
                f.write(json.dumps(row) + "\n")
                f.flush()
                summ["clips"].append({k: row[k] for k in ("clip_index", "answer_equal", "max_abs_diff",
                                                          "scores_within_tol", "peak_alloc_gb", "gen_s")})
                print(f"{now()} clip #{j} of 755: answer equal to stage 2 {row['answer_equal']} ({raw!r}); max |score - "
                      f"stage 3| {row['max_abs_diff']:.4f}; generate {gen_s:.1f} s, scoring {sc_s:.1f} s; peak "
                      f"{row['peak_alloc_gb']:.2f} GB", flush=True)
                del x, out
        eq = sum(c["answer_equal"] for c in summ["clips"])
        tol = sum(c["scores_within_tol"] for c in summ["clips"])
        summ["pass"] = eq == 5 and tol == 5
        summ["reason"] = (f"answers equal to stage 2 on {eq}/5 clips; scores within {SCORE_TOL} of stage 3 on {tol}/5 "
                          f"clips (max difference {max(c['max_abs_diff'] for c in summ['clips']):.4f})")
        emb = model.get_input_embeddings()
        summ["cpu_calls"] = {"lm_head_calls": model.lm_head.calls, "lm_head_positions": model.lm_head.positions,
                             "embed_calls": emb.calls, "embed_positions": emb.positions}
    except Exception as e:  # recorded, then re-raised (exit 1)
        summ["reason"] = f"error: {type(e).__name__}: {e}"
        summ["end"] = now()
        write_json(EQUIV_JSON, summ)
        raise
    summ["end"] = now()
    write_json(EQUIV_JSON, summ)
    print(f"{now()} EQUIVALENCE CHECK {'PASSED' if summ['pass'] else 'FAILED'}: {summ['reason']}", flush=True)
    sys.exit(0 if summ["pass"] else 3)


def smoke():
    import type_vlm8b_stage4a_run as A
    import type_vlm8b_stage4b_run as K4
    check()
    require(EQUIV_JSON, "the AMENDMENT_4 equivalence check")
    T.refuse(SMOKE, SMOKE_GATE)
    patch_loader()
    gate = {"start": now(), "amendment_4_sha256": AMEND4_SHA, "peak_max_gb": PEAK_MAX, "min_parse": MIN_PARSE,
            "pass": False, "reason": ""}
    try:
        A.drive("4b", dict(K4.FILES_B, smoke=SMOKE), K4.setup_b, K4.process_b, K4.describe_b, True)
    except Exception as e:
        gate.update(reason=f"error: {type(e).__name__}: {e}", end=now())
        write_json(SMOKE_GATE, gate)
        raise
    rows = [json.loads(l) for l in SMOKE.read_text(encoding="utf-8").splitlines() if l.strip()]
    n_ok = sum(bool(r["parse_ok"]) for r in rows)
    peak = max((r["peak_alloc_gb"] for r in rows), default=None)
    gate.update(n_clips=len(rows), n_parse_ok=n_ok, peak_alloc_gb_max=peak,
                clip_s=[round(r["clip_s"], 1) for r in rows], new_tokens=[r["new_tokens"] for r in rows],
                s_per_new_token=[round(r["s_per_new_token"], 4) for r in rows], end=now())
    gate["pass"] = len(rows) == 5 and peak is not None and peak <= PEAK_MAX and n_ok >= MIN_PARSE
    gate["reason"] = (f"{len(rows)} clips; peak GPU allocated {peak:.2f} GB (limit {PEAK_MAX}); {n_ok}/5 answers parse "
                      f"(need {MIN_PARSE})") if peak is not None else f"{len(rows)} clips written"
    write_json(SMOKE_GATE, gate)
    print(f"{now()} 4b SMOKE GATE {'PASSED' if gate['pass'] else 'FAILED'}: {gate['reason']}; seconds per clip "
          f"{gate['clip_s']}; new tokens {gate['new_tokens']}", flush=True)
    sys.exit(0 if gate["pass"] else 3)


# ------------------------------------------------------------------ full run on the 150 clips

def full():
    import datetime
    import torch
    import vlm_zero_shot as vz
    from transformers import AutoProcessor
    import type_vlm8b_stage4a_run as A
    import type_vlm8b_stage4b_run as K4
    check()
    A.check4()
    require(EQUIV_JSON, "the AMENDMENT_4 equivalence check")
    require(SMOKE_GATE, "the AMENDMENT_4 4b smoke gate")
    R3 = patch_loader()
    clips = T.load_clips()
    S = read_sample(clips)
    want = set(S["rgb_path"])
    done = R3.read_done(ANS150)
    if not set(done) <= want:
        T.fail(f"{ANS150.name} has clips outside the 150-clip sample")
    todo = [(j, clips[j]) for j in S["clip_index"] if clips[j][0] not in done]
    proc = AutoProcessor.from_pretrained(T.REPO_ID, revision=T.REV)
    ctx = K4.setup_b(proc)
    sess = {"start": now(), "run": "4b (AMENDMENT_4, 150-clip sample)", "done_before": len(done), "todo": len(todo),
            "stage4_plan_sha256": A.PLAN4_SHA, "prompt_cot_sha256": A.COT_SHA, "amendment_3_sha256": M3.AMEND3_SHA,
            "amendment_4_sha256": AMEND4_SHA, "sample_sha256": SAMPLE_SHA,
            "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"), "step": R3.STEP2, "max_new_tokens": K4.MAX_NEW_COT}
    print(f"{now()} 4b: {len(done)} of the {N_SAMPLE} sample clips already done, {len(todo)} to do", flush=True)
    if not todo:
        print("nothing to do", flush=True)
        return
    sess["power_start"] = R3.wait_for_mains(vz, "start")
    model = R3.load_model(sess)
    torch.cuda.empty_cache()
    n, t0 = 0, time.time()
    try:
        with open(ANS150, "a", encoding="utf-8") as f:
            for k, (j, (p, man, meta, e1)) in enumerate(todo):
                if k > 0 and k % POWER_EVERY == 0:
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
                if n == LOG_AT or n % LOG_EVERY == 0 or n == len(todo):
                    el = time.time() - t0
                    eta = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=el / n * (len(todo) - n))
                    print(f"{now()} {len(done) + n}/{N_SAMPLE} done; this session {n} in {el / 60:.1f} min "
                          f"({el / n:.1f} s/clip); expected end of the {N_SAMPLE}-clip run "
                          f"{eta.strftime('%Y-%m-%dT%H:%M:%SZ')}; last clip {row['new_tokens']} new tokens, peak "
                          f"{row['peak_alloc_gb']:.2f} GB", flush=True)
    finally:
        sess.update(end=now(), done_this_session=n, seconds_this_session=time.time() - t0,
                    done_total=len(R3.read_done(ANS150)), power_end=vz.power()[1])
        with open(SESS150, "a", encoding="utf-8") as fs:
            fs.write(json.dumps(sess, default=str) + "\n")
        print(f"{now()} session end: {n} clips this session; {sess['done_total']}/{N_SAMPLE} in {ANS150.name}; power "
              f"{sess['power_end']}", flush=True)


# ------------------------------------------------------------------ scoring on the 150 clips

SCORE_FILES = ["stage4b_predictions.csv", "stage4b_metrics.json", "stage4b_confusion.png", "stage4b_report.txt",
               "stage4b_confusion_counts.csv", "stage4b_confusion_rownorm.csv"]
MODELS = ["stage4b_cot", "stage2_greedy", "stage3_uncalibrated", "stage3_calibrated", "majority_scenario_folds"]


def score():
    import pandas as pd
    import type_vlm8b_stage2_score as S2
    import type_vlm8b_stage4_score as SC
    from type_vlm8b_stage4b_run import parse_last
    SC.check4()
    check()
    T.refuse(*[OUT / n for n in SCORE_FILES])
    clips = T.load_clips()
    S = read_sample(clips)
    D7 = S2.load()  # 755 clips sorted by rgb_path: true type, scenario, stage-2 answer, majority baseline, crop cover
    A3 = SC.read_rows(STAGE3_SCORES, set(D7["rgb_path"])).set_index("rgb_path").loc[D7["rgb_path"]].reset_index()
    logp, q, unc, cal = SC.calib(A3)  # q = mean p over all 755 stage-3 clips (no labels), as stage 3
    if list(A3["argmax_type"]) != unc:
        T.fail("stage-3 argmax in the scores file differs from the recomputed argmax")
    D7["stage3_uncalibrated"], D7["stage3_calibrated"] = unc, cal
    D7["stage2_greedy"] = D7["final_type"]
    D = D7[D7["rgb_path"].isin(set(S["rgb_path"]))].reset_index(drop=True)
    if len(D) != N_SAMPLE:
        T.fail(f"{len(D)} sample clips found in the 755")
    rows = [json.loads(l) for l in ANS150.read_text(encoding="utf-8").splitlines() if l.strip()]
    A = pd.DataFrame(rows)
    if len(A) != N_SAMPLE or A["rgb_path"].duplicated().any() or set(A["rgb_path"]) != set(S["rgb_path"]):
        T.fail(f"{ANS150.name} must hold each of the {N_SAMPLE} sample clips once (has {len(A)} rows)")
    A = A.set_index("rgb_path").loc[D["rgb_path"]].reset_index()
    re_parsed = [parse_last(a)[0] for a in A["answer"]]
    if [None if pd.isna(v) else v for v in A["parsed_type"]] != re_parsed:
        T.fail("stored parsed types differ from a re-parse of the answers")
    D["stage4b_cot"] = [None if pd.isna(v) else v for v in A["final_type"]]
    for c in ("answer", "parse_ok", "parse_reason", "new_tokens", "hit_token_limit", "stopped_at_eos", "gen_s",
              "s_per_new_token", "clip_s", "peak_alloc_gb", "peak_reserved_gb", "input_tokens", "last_json"):
        D[f"b_{c}"] = A[c].to_numpy()
    st = [SC.step2_text(a) for a in D["b_answer"]]
    D["step2_marker"] = [s[1] for s in st]
    D["relation"] = [SC.relation(s[0]) for s in st]
    y = S2.enc(D["type"])
    scen = D["scenario_id"].to_numpy()
    res = {"n": len(D), "sample": {k: S[k] for k in ("rule", "seed", "quota_per_type", "n_per_type_in_fold1")},
           "sample_sha256": SAMPLE_SHA, "models": SC.model_block(D, MODELS, y, scen),
           "splits": {"true_box_vs_crop": SC.crop_split(D, MODELS, y)}}
    y7, scen7 = S2.enc(D7["type"]), D7["scenario_id"].to_numpy()
    res["reference_all_755"] = SC.model_block(D7, MODELS[1:], y7, scen7)
    res["stage3_q_all_755"] = dict(zip(T.TYPES, q.tolist()))
    res["answer_distribution"] = {m: {**{t: int((D[m] == t).sum()) for t in T.TYPES}, "invalid": int(D[m].isna().sum())}
                                  for m in MODELS[:4]}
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
    res["same_prediction_4b_vs"] = {m: int((D["stage4b_cot"].fillna("invalid") == D[m].fillna("invalid")).sum())
                                    for m in MODELS[1:4]}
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
                         "answer": D.loc[j, "b_answer"]} for j in pick]
    res["sessions"] = SC.sessions(SESS150)
    res["equivalence_check"] = json.loads(EQUIV_JSON.read_text(encoding="utf-8"))
    res["smoke_gate"] = json.loads(SMOKE_GATE.read_text(encoding="utf-8"))
    smoke_rows = [json.loads(l) for l in SMOKE.read_text(encoding="utf-8").splitlines() if l.strip()]
    keep = ["rgb_path", "scenario_id", "type", "day_night", "t_star_inside", "crop_cover", "stage4b_cot", "b_parse_ok",
            "b_parse_reason", "b_new_tokens", "b_hit_token_limit", "relation", "step2_marker"] + MODELS[1:]
    D[keep].to_csv(OUT / "stage4b_predictions.csv", index=False)
    R = res["models"]
    SC.write_cm(R["stage4b_cot"], SC.COLS6, "stage4b_confusion")
    SC.plot_panels([(R[m]["confusion"], f"{lab}: accuracy {R[m]['accuracy']:.3f}, macro {R[m]['macro_accuracy']:.3f}",
                     SC.COLS6)
                    for m, lab in (("stage2_greedy", "Stage 2: crop, PROMPT.txt, greedy"),
                                   ("stage4b_cot", "4b: crop, PROMPT_COT.txt, greedy"),
                                   ("stage3_uncalibrated", "Stage 3: answer scores, uncalibrated"),
                                   ("stage3_calibrated", "Stage 3: answer scores, calibrated"))],
                   2, OUT / "stage4b_confusion.png",
                   f"cell: count / row-normalised rate (colour = rate); the {N_SAMPLE}-clip stratified sample of fold 1 "
                   "(AMENDMENT_4); an invalid answer counts as wrong")
    (OUT / "stage4b_metrics.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    report(res, smoke_rows)


def report(res, smoke_rows):
    import type_vlm8b_stage4_score as SC
    g, R, sm = res["generation"], res["models"], res["sample"]
    eq, gate = res["equivalence_check"], res["smoke_gate"]
    L = ["TYPE MODEL, OPTION 1 (ZERO-SHOT QWEN3-VL-8B): STAGE 4b REPORT, PROMPT ONLY (CHAIN-OF-THOUGHT), ON A 150-CLIP "
         "SAMPLE (AMENDMENT_4)",
         f"Synthetic only; no real file. As STAGE4_PLAN.txt (sha256 {SC.PLAN4_SHA}), PROMPT_COT.txt sha256 {SC.COT_SHA}, "
         f"PLAN.txt sha256 {T.PLAN_SHA}, PROMPT.txt sha256 {T.PROMPT_SHA}; loading AMENDMENT_1, AMENDMENT_2 step 2, "
         f"AMENDMENT_3 (sha256 {M3.AMEND3_SHA}) and AMENDMENT_4 (sha256 {AMEND4_SHA}). 4b is a DIAGNOSTIC ONLY, not a "
         "candidate type source (AMENDMENT_4). Earlier files and results unchanged; nothing committed.", "",
         "Run 4b changes only the prompt: PROMPT_COT.txt instead of PROMPT.txt; the crop exactly as stage 2 (448 x 448), "
         "scene 'not given', greedy generate with max_new_tokens 384; type parsed from the LAST JSON object of the answer.",
         f"SAMPLE (stage4b_sample150.json, sha256 {res['sample_sha256']}): {res['n']} of the 755 fold-1 clips; "
         f"{sm['rule']}. Per type: " + ", ".join(f"{t} {sm['quota_per_type'][t]} of {sm['n_per_type_in_fold1'][t]}"
                                                 for t in T.TYPES) + ".",
         "  Because the sample is stratified, its type mix is not fold 1's: accuracy on the sample is not comparable "
         "with accuracy on all 755 clips; macro accuracy (mean per-type recall) is. Stage 2 and stage 3 are scored on "
         "the same 150 clips (and, for reference, on all 755).", "", "1. CHECKS AND RUN",
         f"  Equivalence check (AMENDMENT_4 loading; OLD PROMPT.txt; stage-2 crop; 5 stage-1 clips): "
         f"{'PASSED' if eq['pass'] else 'FAILED'} - {eq['reason']}."]
    for c in eq["clips"]:
        L.append(f"    clip #{c['clip_index']}: answer equal {c['answer_equal']}; max |score - stage 3| "
                 f"{c['max_abs_diff']:.4f}; peak {c['peak_alloc_gb']:.2f} GB")
    L.append(f"  4b smoke gate (stage4b_smoke_amend4.jsonl): {'PASSED' if gate['pass'] else 'FAILED'} - {gate['reason']}.")
    for r in smoke_rows:
        L.append(f"    smoke clip #{r['clip_index']}: parse_ok {r['parse_ok']}; new tokens {r['new_tokens']}; "
                 f"{r['clip_s']:.1f} s; peak {r['peak_alloc_gb']:.2f} GB")
    for s in res["sessions"]:
        L.append(f"  session {s['start']} -> {s.get('end')}: {s.get('done_this_session')} clips in "
                 f"{s.get('seconds_this_session', 0) / 60:.1f} min (done before {s['done_before']}; total after "
                 f"{s.get('done_total')}); load {s.get('load_s', 0):.1f} s; GPU after load "
                 f"{s.get('mem_after_cpu_modules_alloc_gb', 0):.2f} GB; power start '{s.get('power_start')}', end "
                 f"'{s.get('power_end')}'")
    L += [f"  generation: new tokens mean {g['new_tokens_mean']:.1f}, median {g['new_tokens_median']:.0f}, max "
          f"{g['new_tokens_max']}; stopped at EOS {g['stopped_at_eos']}; hit the 384-token limit {g['hit_token_limit']}; "
          f"generate mean {g['gen_s_mean']:.1f} s (max {g['gen_s_max']:.1f}); {g['s_per_token_mean']:.3f} s per new token; "
          f"per clip {g['clip_s_mean']:.1f} s; total {g['total_h']:.2f} h; max peak GPU allocated "
          f"{g['peak_alloc_gb_max']:.2f} GB (reserved {g['peak_reserved_gb_max']:.2f} GB)", "",
          f"2. SCORE ({res['n']} sample clips; an invalid answer counts as wrong)"]
    for m in MODELS[:4]:
        r = R[m]
        L += [f"  {m}: accuracy {r['accuracy']:.3f}; macro accuracy {r['macro_accuracy']:.3f}",
              "    per-type recall: " + "; ".join(f"{t} {r['recall'][t]:.3f} (n={r['n_per_type'][t]})" for t in r["recall"]),
              "    answer distribution: " + ", ".join(f"{t} {v}" for t, v in res["answer_distribution"][m].items()),
              "    confusion matrix (rows true, columns predicted; counts / row-normalised):"] + SC.cm_lines(r, SC.COLS6, "      ")
    iv = res["invalid"]
    L += [f"  4b invalid answers: {iv['count']} (by reason {iv['by_reason']}; of these, hit the token limit "
          f"{iv['hit_token_limit']}); first {len(iv['examples'])} examples (last 300 characters):"]
    for e in iv["examples"]:
        L.append(f"    {e['clip']}: {e['reason']}; new tokens {e['new_tokens']}; hit limit {e['hit_token_limit']}; "
                 f"...{e['answer_end']!r}")
    L += ["  same answer as 4b on: " + "; ".join(f"{m} {v} / {res['n']}" for m, v in res["same_prediction_4b_vs"].items()),
          "  files: stage4b_confusion_counts.csv, stage4b_confusion_rownorm.csv (4b), stage4b_confusion.png (stage 2 | 4b; "
          "stage 3 uncalibrated | calibrated)", "",
          f"  COMPARISON on the same {res['n']} clips (scenario and clip 95% bootstrap intervals of macro accuracy; 2,000 "
          "draws, seed 0; stage-3 q fixed from all 755 clips):"] + SC.table_lines(R, MODELS)
    L += ["    (majority_scenario_folds = the majority type of folds 0 and 2; a constant answer has macro accuracy 0.20.)",
          "  REFERENCE, stage 2 / stage 3 / majority on all 755 fold-1 clips (same bootstraps):"]
    L += SC.table_lines(res["reference_all_755"], MODELS[1:]) + ["", "3. SPLIT: true box vs the crop (macro accuracy / "
                                                                  "accuracy; n)"]
    L += SC.split_lines(res["splits"]["true_box_vs_crop"], MODELS, MODELS[:1])
    pc = res["perception"]
    L += ["  (types are unevenly represented within a split group; compare models within a group.)", "",
          "4. PERCEPTION CHECK (descriptive; keyword rules fixed in STAGE4_PLAN.txt; negations not handled)",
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
    L += ["", "5. SUCCESS RULE (PLAN.txt): macro accuracy above 0.20 with the 95% scenario bootstrap interval excluding 0.20 "
          "(2,000 draws, seed 0); clip interval reported next to it. 4b is a diagnostic only (AMENDMENT_4)."]
    L += SC.success_lines(R, MODELS[:4])
    L += ["  " + SC.CAVEATS + " On the 150-clip sample the scenario bootstrap still has only the 5 fold-1 scenarios; the "
          "sample keeps all 13 single clips (one scenario), so single recall rests on 13 clips.", "",
          f"6. 20 RANDOM ANSWERS (numpy default_rng(0).choice({res['n']}, 20, replace=False) over the sample clips sorted "
          "by rgb_path)"]
    for e in res["random_20"]:
        L += [f"  [{e['index']}] {e['clip']}: true {e['true_type']}; parsed {e['parsed']}; stated relation {e['relation']}",
              "    " + e["answer"].replace("\n", "\n    ")]
    L += ["", "7. FILES: STAGE4_PLAN.txt, PROMPT_COT.txt, AMENDMENT_3.txt, AMENDMENT_4.txt, stage4b_sample150.json, "
          "stage4b_amend4_equiv.jsonl/.json, stage4b_smoke_amend4.jsonl, stage4b_amend4_smoke_gate.json, "
          "stage4b_answers_150.jsonl (full answers; no true types), stage4b_sessions_150.jsonl, stage4b_predictions.csv, "
          "stage4b_metrics.json, stage4b_confusion_*.csv/png, amend4_debug.json, run_log_amend4_*.txt, "
          "run_log_type_cot_150_*.txt; scripts type_vlm8b_stage4b_amend4.py, type_vlm8b_amend4_debug.py, "
          "run_type_cot_150.ps1."]
    (OUT / "stage4b_report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    modes = {"--sample": draw_sample, "--equiv": equiv, "--smoke": smoke, "--full": full, "--score": score}
    m = [a for a in sys.argv[1:] if a in modes]
    if len(m) != 1:
        T.fail("usage: type_vlm8b_stage4b_amend4.py --sample | --equiv | --smoke | --full | --score")
    modes[m[0]]()

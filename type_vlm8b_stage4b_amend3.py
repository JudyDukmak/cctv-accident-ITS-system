"""Type model, option 1, STAGE 4b with AMENDMENT_3 (results/type_vlm8b/AMENDMENT_3.txt): lm_head computed on the CPU
instead of accelerate copying its 1.16 GiB weight to the GPU. Everything else as AMENDMENT_1 + AMENDMENT_2 step 2 and
STAGE4_PLAN.txt. The stage-3 / stage-4 code is imported unchanged; only R3.load_model is wrapped at run time.
SYNTHETIC ONLY. Writes no true type, except --score (the unchanged stage-4 scorer).

  --equiv   (.venv-vlm, GPU) equivalence check on the 5 stage-1 clips with the OLD PROMPT.txt and the stage-2 crop:
            greedy answers must equal stage2_answers.jsonl on all 5, and the 5 answer-string scores must be within 0.05
            of stage3_scores.jsonl. -> stage4b_amend3_equiv.jsonl / .json. Exit 0 pass, 3 fail, 1 error.
  --smoke   (.venv-vlm, GPU) the 4b smoke test (5 clips, PROMPT_COT.txt) -> stage4b_smoke_amend3.jsonl; gate: peak GPU
            allocated <= 7.5 GB on every clip and >= 4 of 5 answers parse -> stage4b_amend3_smoke_gate.json. Exit 0 /
            3 / 1. Requires a passed equivalence check.
  --full    (.venv-vlm, GPU) all 755 clips, resumable -> stage4b_answers.jsonl, stage4b_sessions.jsonl. Requires the
            passed equivalence check and smoke gate.
  --score   (.venv-ml, CPU) type_vlm8b_stage4_score.py part b (unchanged), then appends an AMENDMENT 3 section to
            stage4b_report.txt.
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

OUT = T.OUT
AMEND3 = OUT / "AMENDMENT_3.txt"
AMEND3_SHA = "a14e8dd6d72706eadbe7ad1ee020c19da2f2d15dfba6aa37d0092411ec6b2aea"
EQUIV_JSONL, EQUIV_JSON = OUT / "stage4b_amend3_equiv.jsonl", OUT / "stage4b_amend3_equiv.json"
SMOKE, SMOKE_GATE = OUT / "stage4b_smoke_amend3.jsonl", OUT / "stage4b_amend3_smoke_gate.json"
PEAK_MAX, MIN_PARSE, SCORE_TOL = 7.5, 4, 0.05


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check():
    import type_vlm8b_stage4a_run as A
    A.check4()  # PLAN.txt, PROMPT.txt, STAGE4_PLAN.txt, PROMPT_COT.txt (sha as STAGE4_SHA256.txt), amendments 1-2
    if not AMEND3.is_file() or sha(AMEND3) != AMEND3_SHA:
        T.fail("AMENDMENT_3.txt missing or changed since it was written")


def cpu_head(model):
    """AMENDMENT_3: replace the offloaded lm_head by a module that computes the logits on the CPU (same bf16 weight)."""
    import torch
    from accelerate.hooks import remove_hook_from_module

    class CpuLMHead(torch.nn.Module):
        def __init__(self, w):
            super().__init__()
            self.weight = w  # plain tensor attribute (not a parameter / buffer): nothing moves it to the GPU
            self.out_features, self.in_features = w.shape
            self.calls, self.positions = 0, 0

        def forward(self, h):
            dev = h.device
            x = h.detach().to("cpu", dtype=self.weight.dtype)
            self.calls += 1
            self.positions += int(np.prod(x.shape[:-1]))
            return torch.nn.functional.linear(x, self.weight).to(dev)

    lm = model.lm_head
    hook = getattr(lm, "_hf_hook", None)
    if hook is None or not getattr(hook, "offload", False):
        T.fail("lm_head has no offload hook; the model was not loaded as AMENDMENT_2 step 2")
    if getattr(lm, "bias", None) is not None:
        T.fail("lm_head has a bias; AMENDMENT_3 assumes none")
    wm = hook.weights_map
    ds = getattr(wm, "dataset", wm)
    keys = [k for k in iter(wm) if k.endswith("weight")]
    if len(keys) != 1:
        T.fail(f"expected one stored lm_head weight, found {keys}")
    w = ds[keys[0]]
    if w.device.type != "cpu" or w.dtype != torch.bfloat16 or tuple(w.shape) != (lm.out_features, lm.in_features):
        T.fail(f"stored lm_head weight is {w.device} {w.dtype} {tuple(w.shape)}")
    remove_hook_from_module(lm)
    model.lm_head = CpuLMHead(w.contiguous())
    return {"stored_key": keys[0], "shape": list(w.shape), "dtype": str(w.dtype), "device": str(w.device),
            "hook_removed": type(hook).__name__}


def patch_loader():
    import torch
    import type_vlm8b_stage3_run as R3
    orig = R3.load_model

    def load_model_amend3(sess):
        model = orig(sess)
        sess["lm_head_amendment_3"] = cpu_head(model)
        torch.cuda.empty_cache()
        sess.update(amendment_3_sha256=AMEND3_SHA, lm_head="computed on the CPU (AMENDMENT_3)",
                    mem_after_cpu_head_alloc_gb=torch.cuda.memory_allocated() / 2 ** 30)
        print(f"{now()} AMENDMENT_3: lm_head computed on the CPU ({sess['lm_head_amendment_3']}); GPU allocated "
              f"{sess['mem_after_cpu_head_alloc_gb']:.2f} GB", flush=True)
        return model

    R3.load_model = load_model_amend3
    return R3


def pick5(clips):
    return sorted(np.random.default_rng(1).choice(len(clips), size=5, replace=False).tolist())


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")


def equiv():
    import torch
    import vlm_zero_shot as vz
    from transformers import AutoProcessor
    check()
    T.refuse(EQUIV_JSONL, EQUIV_JSON)
    R3 = patch_loader()
    summ = {"start": now(), "amendment_3_sha256": AMEND3_SHA, "tolerance": SCORE_TOL, "pass": False, "reason": "",
            "clips": []}
    try:
        proc = AutoProcessor.from_pretrained(T.REPO_ID, revision=T.REV)
        pre, cand = R3.candidates(proc.tokenizer)
        clips = T.load_clips()
        pick = pick5(clips)
        s2, s3 = R3.read_done(OUT / "stage2_answers.jsonl"), R3.read_done(OUT / "stage3_scores.jsonl")
        text_in = T.prompt_text("not given")
        summ["power_start"] = R3.wait_for_mains(vz, "start")
        sess = {}
        model = R3.load_model(sess)
        summ.update({k: sess[k] for k in ("load_s", "mem_after_load_alloc_gb", "linear4bit_modules",
                                          "mem_after_cpu_head_alloc_gb", "lm_head_amendment_3")})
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
        summ["head_calls"] = {"calls": model.lm_head.calls, "positions": model.lm_head.positions}
    except Exception as e:  # recorded, then re-raised (exit 1)
        summ["reason"] = f"error: {type(e).__name__}: {e}"
        summ["end"] = now()
        write_json(EQUIV_JSON, summ)
        raise
    summ["end"] = now()
    write_json(EQUIV_JSON, summ)
    print(f"{now()} EQUIVALENCE CHECK {'PASSED' if summ['pass'] else 'FAILED'}: {summ['reason']}", flush=True)
    sys.exit(0 if summ["pass"] else 3)


def require(path, what):
    if not path.is_file() or not json.loads(path.read_text(encoding="utf-8")).get("pass"):
        T.fail(f"{what} has not passed ({path.name}); refusing to run")


def smoke():
    import type_vlm8b_stage4a_run as A
    import type_vlm8b_stage4b_run as K4
    check()
    require(EQUIV_JSON, "the equivalence check")
    T.refuse(SMOKE, SMOKE_GATE)
    patch_loader()
    gate = {"start": now(), "amendment_3_sha256": AMEND3_SHA, "peak_max_gb": PEAK_MAX, "min_parse": MIN_PARSE,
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
                end=now())
    gate["pass"] = len(rows) == 5 and peak is not None and peak <= PEAK_MAX and n_ok >= MIN_PARSE
    gate["reason"] = (f"{len(rows)} clips; peak GPU allocated {peak:.2f} GB (limit {PEAK_MAX}); {n_ok}/5 answers parse "
                      f"(need {MIN_PARSE})") if peak is not None else f"{len(rows)} clips written"
    write_json(SMOKE_GATE, gate)
    print(f"{now()} 4b SMOKE GATE {'PASSED' if gate['pass'] else 'FAILED'}: {gate['reason']}; seconds per clip "
          f"{gate['clip_s']}; new tokens {gate['new_tokens']}", flush=True)
    sys.exit(0 if gate["pass"] else 3)


def full():
    import type_vlm8b_stage4a_run as A
    import type_vlm8b_stage4b_run as K4
    check()
    require(EQUIV_JSON, "the equivalence check")
    require(SMOKE_GATE, "the 4b smoke gate")
    patch_loader()
    A.drive("4b", K4.FILES_B, K4.setup_b, K4.process_b, K4.describe_b, False)


def score():
    import type_vlm8b_stage4_score as SC
    SC.check4()
    check()
    SC.part_b()
    eq = json.loads(EQUIV_JSON.read_text(encoding="utf-8"))
    gate = json.loads(SMOKE_GATE.read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in SMOKE.read_text(encoding="utf-8").splitlines() if l.strip()]
    L = ["", "AMENDMENT 3 (added by type_vlm8b_stage4b_amend3.py --score)",
         f"  The 4b answers were produced with lm_head computed on the CPU (AMENDMENT_3.txt, sha256 {AMEND3_SHA}); "
         "everything else as AMENDMENT_1, AMENDMENT_2 step 2 and STAGE4_PLAN.txt.",
         f"  Equivalence check (old PROMPT.txt, stage-2 crop, 5 stage-1 clips): {'PASSED' if eq['pass'] else 'FAILED'} - "
         f"{eq['reason']}."]
    for c in eq["clips"]:
        L.append(f"    clip #{c['clip_index']}: answer equal {c['answer_equal']}; max |score - stage 3| "
                 f"{c['max_abs_diff']:.4f}; peak {c['peak_alloc_gb']:.2f} GB")
    L.append(f"  4b smoke test (stage4b_smoke_amend3.jsonl; the 'smoke' lines above are empty because the unchanged "
             f"scorer reads the old, empty stage4b_smoke.jsonl): {'PASSED' if gate['pass'] else 'FAILED'} - {gate['reason']}.")
    for r in rows:
        L.append(f"    clip #{r['clip_index']}: parse_ok {r['parse_ok']}; new tokens {r['new_tokens']}; {r['clip_s']:.1f} s; "
                 f"peak {r['peak_alloc_gb']:.2f} GB")
    with open(OUT / "stage4b_report.txt", "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    modes = {"--equiv": equiv, "--smoke": smoke, "--full": full, "--score": score}
    m = [a for a in sys.argv[1:] if a in modes]
    if len(m) != 1:
        T.fail("usage: type_vlm8b_stage4b_amend3.py --equiv | --smoke | --full | --score")
    modes[m[0]]()

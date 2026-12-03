"""Type model, option 1, STAGE 3 RUN: score the 5 answer strings for every fold-1 window-A clip (calibration input), as
results/type_vlm8b/STAGE3_PLAN.txt. Same model, loading (AMENDMENT_1, AMENDMENT_2 step 2), clips, crops and PROMPT.txt
as stage 2. SYNTHETIC ONLY. Writes NO true type: calibration and scoring are type_vlm8b_stage3_score.py.

Per clip: one prefill of prompt + the shared prefix {"type": " (4 tokens) with a fresh cache, then each candidate's
remaining tokens fed with that cache (cropped back after each). score = sum of the answer-token log-probabilities
after the prefix, including the closing "}. p = softmax(scores).

  --smoke  5 clips (numpy default_rng(1), the stage-1 clips): scores + greedy generate (as stage 2) on the same clips,
           comparing greedy tokens with the argmax candidate and the per-token log-probabilities of the two paths.
           Writes stage3_smoke.jsonl (refuses to overwrite).
  (none)   all 755 clips, resumable: one JSON line per clip appended to stage3_scores.jsonl; clips already there are
           skipped; one line per session in stage3_sessions.jsonl. Power checked at start and every 50 clips.
Run with .venv-vlm, HF_HUB_OFFLINE=1.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np

import type_vlm8b as T
import type_vlm8b_stage1b as B
import type_vlm8b_stage1c as C

OUT = T.OUT
SCORES, SESSIONS, SMOKE = OUT / "stage3_scores.jsonl", OUT / "stage3_sessions.jsonl", OUT / "stage3_smoke.jsonl"
PLAN3, NOTE2 = OUT / "STAGE3_PLAN.txt", OUT / "STAGE2_NOTE.txt"
STEP2 = C.STEPS[1]  # {"step": 2, "cpu": ["embed_tokens", "lm_head"], "size": 448}
SCENE = "not given"
POWER_EVERY, PAUSE_S = 50, 60
PREFIX = '{"type": "'


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def wait_for_mains(vz, where):
    on, ptxt = vz.power()
    while not on:
        print(f"{now()} {where}: ON BATTERY ({ptxt}); pausing, next check in {PAUSE_S} s", flush=True)
        time.sleep(PAUSE_S)
        on, ptxt = vz.power()
    return ptxt


def read_done(path):
    done = {}
    if path.is_file():
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                T.fail(f"{path.name} line {n} is not valid JSON; fix by hand before resuming")
            if r["rgb_path"] in done:
                T.fail(f"{path.name}: {r['rgb_path']} appears twice")
            done[r["rgb_path"]] = r
    return done


def candidates(tok):
    """Token ids of the shared prefix and of each answer's tokens after it (checked as in STAGE3_PLAN.txt)."""
    pre = tok(PREFIX, add_special_tokens=False)["input_ids"]
    cand = {}
    for t in T.TYPES:
        ids = tok('{"type": "%s"}' % t, add_special_tokens=False)["input_ids"]
        if ids[:len(pre)] != pre or tok.decode(ids[len(pre):]) != t + '"}':
            T.fail(f"tokenisation of {t!r} does not split at the shared prefix: {ids}")
        cand[t] = ids[len(pre):]
    if len(pre) != 4:
        T.fail(f"shared prefix is {len(pre)} tokens, expected 4")
    return pre, cand


def score_clip(model, x, pre, cand):
    """Return per-type scores, per-token log-probs and prefix log-prob, using one prefill and its cache."""
    import torch
    from transformers import DynamicCache
    dev = x["input_ids"].device
    pre_t = torch.tensor([pre], device=dev, dtype=x["input_ids"].dtype)
    xi = dict(x)
    xi["input_ids"] = torch.cat([x["input_ids"], pre_t], 1)
    xi["attention_mask"] = torch.cat([x["attention_mask"], torch.ones_like(pre_t, dtype=x["attention_mask"].dtype)], 1)
    if "mm_token_type_ids" in x:
        xi["mm_token_type_ids"] = torch.cat([x["mm_token_type_ids"], torch.zeros_like(pre_t, dtype=x["mm_token_type_ids"].dtype)], 1)
    model.model.rope_deltas = None
    cache = DynamicCache(config=model.config)
    with torch.no_grad():
        o = model(**xi, past_key_values=cache, use_cache=True, logits_to_keep=len(pre) + 1)
    lp = torch.log_softmax(o.logits[0].float(), -1)  # rows predict pre[0..3] and the first answer token
    prefix_lp = [float(lp[i, pre[i]]) for i in range(len(pre))]
    first = lp[len(pre)]
    L = cache.get_seq_length()
    if L != xi["input_ids"].shape[1]:
        T.fail(f"cache length {L} != prefill length {xi['input_ids'].shape[1]}")
    scores, tok_lp = {}, {}
    for t, ids in cand.items():
        tl = [float(first[ids[0]])]
        if len(ids) > 1:
            feed = torch.tensor([ids[:-1]], device=dev, dtype=x["input_ids"].dtype)
            with torch.no_grad():
                oc = model(input_ids=feed, past_key_values=cache, use_cache=True)
            lc = torch.log_softmax(oc.logits[0].float(), -1)
            tl += [float(lc[i, ids[i + 1]]) for i in range(len(ids) - 1)]
            cache.crop(-(cache.get_seq_length() - L))
            if cache.get_seq_length() != L:
                T.fail(f"cache crop failed: {cache.get_seq_length()} != {L}")
        tok_lp[t] = tl
        scores[t] = float(sum(tl))
    del cache, o
    return scores, tok_lp, prefix_lp


def softmax(v):
    v = np.asarray(v, float)
    e = np.exp(v - v.max())
    return e / e.sum()


def build(proc, p, man, meta, e1, text_in):
    import torch
    import vlm_smoke_test as smoke
    t1 = time.time()
    frames, idx, fps, clip, ci = B.prepare(p, man, meta, e1, STEP2["size"])
    prep = time.time() - t1
    inputs, _, _ = smoke.build_inputs(proc, frames, idx, fps, clip, prompt_text_in=text_in)
    x = {k: v.to("cuda") for k, v in inputs.items()}
    x["pixel_values_videos"] = x["pixel_values_videos"].to(torch.bfloat16)
    return x, prep, ci


def row_for(p, x, scores, tok_lp, prefix_lp, prep, sc_s, ci):
    import torch
    sv = [scores[t] for t in T.TYPES]
    pr = softmax(sv)
    pl = float(sum(prefix_lp))
    return {"rgb_path": p, "clip": Path(p).stem, "types": T.TYPES, "scores": sv, "p": pr.tolist(),
            "argmax_type": T.TYPES[int(np.argmax(pr))], "token_logprobs": tok_lp, "prefix_token_logprobs": prefix_lp,
            "prefix_logprob": pl, "mass": float(np.exp(pl) * np.exp(sv).sum()),
            "input_tokens": int(x["input_ids"].shape[1]), "video_grid_thw": x["video_grid_thw"].tolist()[0],
            "prep_s": prep, "score_s": sc_s, "peak_alloc_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / 2 ** 30, "crop_side": ci["side"],
            "crop_left": ci["left"], "crop_top": ci["top"], "scene_layout": SCENE, "time": now()}


def setup():
    import vlm_zero_shot as vz
    from transformers import AutoProcessor
    T.check_plan()
    for a in (C.AMEND1, C.AMEND2, NOTE2, PLAN3):
        if not a.is_file():
            T.fail(f"{a.name} missing")
    proc = AutoProcessor.from_pretrained(T.REPO_ID, revision=T.REV)
    pre, cand = candidates(proc.tokenizer)
    return vz, proc, pre, cand


def load_model(sess):
    rs = {"step": STEP2["step"]}
    model = C.load(STEP2["cpu"], rs)
    n4 = rs["linear4bit_modules"]
    sess.update({k: rs[k] for k in ("load_s", "mem_after_load_alloc_gb", "linear4bit_modules", "device_map",
                                    "fields_differing_from_saved_except_skip_list")})
    if n4["visual"] != 0 or n4["language_model"] != 252:
        T.fail(f"4-bit module counts {n4} differ from 0 vision / 252 language")
    return model


def timed_score(model, x, pre, cand):
    import torch
    torch.cuda.synchronize()
    t = time.perf_counter()
    r = score_clip(model, x, pre, cand)
    torch.cuda.synchronize()
    return r, time.perf_counter() - t


def smoke():
    import torch
    T.refuse(SMOKE)
    vz, proc, pre, cand = setup()
    clips = T.load_clips()
    pick = sorted(np.random.default_rng(1).choice(len(clips), size=5, replace=False).tolist())
    sess = {"start": now(), "mode": "smoke", "power_start": wait_for_mains(vz, "start"),
            "amendment_1_sha256": B.sha(C.AMEND1), "amendment_2_sha256": B.sha(C.AMEND2),
            "stage3_plan_sha256": B.sha(PLAN3), "prefix_ids": pre, "candidate_ids": cand}
    print(json.dumps(sess), flush=True)
    model = load_model(sess)
    print(f"{now()} loaded in {sess['load_s']:.1f} s; GPU {sess['mem_after_load_alloc_gb']:.2f} GB; "
          f"4-bit {sess['linear4bit_modules']}", flush=True)
    s2 = read_done(OUT / "stage2_answers.jsonl")
    text_in = T.prompt_text(SCENE)
    with open(SMOKE, "w", encoding="utf-8") as f:
        for j in pick:
            p, man, meta, e1 = clips[j]
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            x, prep, ci = build(proc, p, man, meta, e1, text_in)
            (scores, tok_lp, prefix_lp), sc_s = timed_score(model, x, pre, cand)
            row = row_for(p, x, scores, tok_lp, prefix_lp, prep, sc_s, ci)
            # greedy generate, as stage 2, with raw logits
            n_in = int(x["input_ids"].shape[1])
            model.model.rope_deltas = None
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            with torch.no_grad():
                g = model.generate(**x, max_new_tokens=T.MAX_NEW, do_sample=False, use_cache=True, temperature=None,
                                   top_p=None, top_k=None, output_logits=True, return_dict_in_generate=True)
            torch.cuda.synchronize()
            gen_s = time.perf_counter() - t2
            gids = g.sequences[0, n_in:].tolist()
            glp = [float(torch.log_softmax(g.logits[i][0].float(), -1)[gids[i]]) for i in range(len(gids))]
            raw = proc.batch_decode(g.sequences[:, n_in:].cpu(), skip_special_tokens=True)[0]
            parsed, _ = T.parse(raw)
            a = row["argmax_type"]
            want = pre + cand[a]
            row.update(greedy_raw=raw, greedy_parsed=parsed, greedy_ids=gids, greedy_logprobs=glp, gen_s=gen_s,
                       stage2_final_type=s2.get(p, {}).get("final_type"),
                       greedy_tokens_equal_argmax_candidate=gids[:len(want)] == want,
                       max_abs_logprob_diff=(float(max(abs(u - v) for u, v in zip(glp, row["prefix_token_logprobs"]
                                                                               + row["token_logprobs"][a])))
                                             if gids[:len(want)] == want else None))
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"{now()} {row['clip']}: argmax {a}; p {[round(v, 4) for v in row['p']]}; mass {row['mass']:.4f}; "
                  f"greedy {raw!r}; stage2 {row['stage2_final_type']}; tokens equal {row['greedy_tokens_equal_argmax_candidate']}; "
                  f"max |dlogp| {row['max_abs_logprob_diff']}; score {sc_s:.2f} s, generate {gen_s:.2f} s, "
                  f"peak {row['peak_alloc_gb']:.2f} GB", flush=True)
            del g, x
    print(f"{now()} smoke done; power {vz.power()[1]}", flush=True)


def full():
    import torch
    vz, proc, pre, cand = setup()
    clips = T.load_clips()
    paths = [c[0] for c in clips]
    done = read_done(SCORES)
    if not set(done) <= set(paths):
        T.fail("scores file has clips outside the 755")
    todo = [c for c in clips if c[0] not in done]
    sess = {"start": now(), "mode": "full", "done_before": len(done), "todo": len(todo),
            "amendment_1_sha256": B.sha(C.AMEND1), "amendment_2_sha256": B.sha(C.AMEND2),
            "stage3_plan_sha256": B.sha(PLAN3), "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"), "step": STEP2,
            "prefix_ids": pre, "candidate_ids": cand}
    print(f"{now()} {len(done)} clips already done, {len(todo)} to do", flush=True)
    if not todo:
        print("nothing to do")
        return
    sess["power_start"] = wait_for_mains(vz, "start")
    model = load_model(sess)
    print(f"{now()} loaded in {sess['load_s']:.1f} s; GPU {sess['mem_after_load_alloc_gb']:.2f} GB; "
          f"4-bit {sess['linear4bit_modules']}", flush=True)
    text_in = T.prompt_text(SCENE)
    n_sess, t_sess = 0, time.time()
    try:
        with open(SCORES, "a", encoding="utf-8") as fa:
            for k, (p, man, meta, e1) in enumerate(todo):
                if k > 0 and k % POWER_EVERY == 0:
                    wait_for_mains(vz, f"after {k} clips this session")
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                x, prep, ci = build(proc, p, man, meta, e1, text_in)
                (scores, tok_lp, prefix_lp), sc_s = timed_score(model, x, pre, cand)
                row = row_for(p, x, scores, tok_lp, prefix_lp, prep, sc_s, ci)
                fa.write(json.dumps(row) + "\n")
                fa.flush()
                os.fsync(fa.fileno())
                n_sess += 1
                del x
                if n_sess % 25 == 0:
                    el = time.time() - t_sess
                    print(f"{now()} {len(done) + n_sess}/755 done; this session {n_sess} in {el / 60:.1f} min "
                          f"({el / n_sess:.2f} s/clip); last peak {row['peak_alloc_gb']:.2f} GB", flush=True)
    finally:
        sess.update(end=now(), done_this_session=n_sess, seconds_this_session=time.time() - t_sess,
                    done_total=len(read_done(SCORES)), power_end=vz.power()[1])
        with open(SESSIONS, "a", encoding="utf-8") as fs:
            fs.write(json.dumps(sess, default=str) + "\n")
        print(f"{now()} session end: {n_sess} clips this session; {sess['done_total']}/755 in the scores file", flush=True)


if __name__ == "__main__":
    smoke() if "--smoke" in sys.argv[1:] else full()

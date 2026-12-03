"""Type model, option 1, STAGE 4b RUN (prompt only): the crop exactly as stage 2 (448 x 448), PROMPT_COT.txt (scene
"not given"), greedy generate with max_new_tokens 384; the full text answer is saved per clip. As
results/type_vlm8b/STAGE4_PLAN.txt. Same model and loading as stage 3 (AMENDMENT_1; AMENDMENT_2 step 2).
SYNTHETIC ONLY. Writes NO true type (scoring: type_vlm8b_stage4_score.py --part b).

Parser (fixed in STAGE4_PLAN.txt): the LAST substring matching \\{[^{}]*\\}; json.loads; key "type"; value stripped and
lower-cased must be one of the 5 types; otherwise invalid. The PLAN.txt t-bone rule is applied after parsing (cannot
fire with scene "not given").

  --smoke  the 5 stage-1 clips (numpy default_rng(1)) -> stage4b_smoke.jsonl (refuses to overwrite); prints clip
           numbers and the full answers, not names.
  (none)   all 755 clips, resumable -> stage4b_answers.jsonl (+ stage4b_sessions.jsonl). Power checked every 50 clips.
Run with .venv-vlm, HF_HUB_OFFLINE=1.
"""
import json
import re
import sys
import time
from pathlib import Path

import type_vlm8b as T
import type_vlm8b_stage1b as B
import type_vlm8b_stage4a_run as A

OUT = T.OUT
MAX_NEW_COT = 384
CROP_SIZE = 448
FILES_B = {"out": OUT / "stage4b_answers.jsonl", "sessions": OUT / "stage4b_sessions.jsonl",
           "smoke": OUT / "stage4b_smoke.jsonl"}


def prompt_cot(scene_layout):
    return A.COT.read_text(encoding="utf-8").rstrip("\n").replace("{scene_layout}", scene_layout)


def parse_last(text):
    """(type or None, reason, the matched JSON text or None) from the LAST {...} block without nested braces."""
    blocks = re.findall(r"\{[^{}]*\}", text)
    if not blocks:
        return None, "no JSON object", None
    last = blocks[-1]
    try:
        obj = json.loads(last)
    except ValueError:
        return None, "last JSON object does not parse", last
    v = obj.get("type") if isinstance(obj, dict) else None
    if not isinstance(v, str) or v.strip().lower() not in T.TYPES:
        return None, f"type not allowed: {v!r}", last
    return v.strip().lower(), "", last


def setup_b(proc):
    return {"text": prompt_cot(A.SCENE), "eos": proc.tokenizer.convert_tokens_to_ids("<|im_end|>")}


def process_b(model, proc, ctx, p, man, meta, e1):
    import torch
    import vlm_smoke_test as smoke
    t1 = time.time()
    frames, idx, fps, clip, ci = B.prepare(p, man, meta, e1, CROP_SIZE)
    prep = time.time() - t1
    inputs, _, _ = smoke.build_inputs(proc, frames, idx, fps, clip, prompt_text_in=ctx["text"])
    x = A.to_cuda(inputs)
    n_in = int(x["input_ids"].shape[1])
    model.model.rope_deltas = None
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**x, max_new_tokens=MAX_NEW_COT, do_sample=False, use_cache=True,
                             temperature=None, top_p=None, top_k=None)
    torch.cuda.synchronize()
    gen = time.perf_counter() - t2
    ids = out[0, n_in:].tolist()
    raw = proc.batch_decode(out[:, n_in:].cpu(), skip_special_tokens=True)[0]
    parsed, why, js = parse_last(raw)
    final = T.apply_rule(parsed, A.SCENE) if parsed is not None else None
    row = {"clip": Path(p).stem, "answer": raw, "parsed_type": parsed, "final_type": final, "parse_ok": parsed is not None,
           "parse_reason": why, "last_json": js, "rule_applied": parsed is not None and final != parsed,
           "new_tokens": len(ids), "stopped_at_eos": ctx["eos"] in ids,
           "hit_token_limit": len(ids) >= MAX_NEW_COT and ctx["eos"] not in ids, "max_new_tokens": MAX_NEW_COT,
           "scene_layout": A.SCENE, "prompt_file": "PROMPT_COT.txt", "view": "crop", "size": CROP_SIZE,
           "video_grid_thw": x["video_grid_thw"].tolist()[0], "input_tokens": n_in, "prep_s": prep, "gen_s": gen,
           "s_per_new_token": gen / max(len(ids), 1), "crop_side": ci["side"], "crop_left": ci["left"],
           "crop_top": ci["top"]}
    del x, out
    return row


def describe_b(r):
    return (f"parse_ok {r['parse_ok']} ({r['parse_reason'] or 'ok'}); parsed {r['parsed_type']}; new tokens "
            f"{r['new_tokens']} (EOS {r['stopped_at_eos']}, hit limit {r['hit_token_limit']}); generate {r['gen_s']:.1f} s "
            f"({r['s_per_new_token']:.3f} s/token); input tokens {r['input_tokens']}\n----- full answer -----\n"
            f"{r['answer']}\n-----------------------")


if __name__ == "__main__":
    files, smoke = A.cli(FILES_B)
    A.drive("4b", files, setup_b, process_b, describe_b, smoke)

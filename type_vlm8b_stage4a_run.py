"""Type model, option 1, STAGE 4a RUN (view only): the 5 answer strings scored exactly as stage 3, but on the FULL frame
(1920 x 1080 resized to 512 x 288, aspect kept) instead of the crop; PROMPT.txt unchanged, scene "not given".
As results/type_vlm8b/STAGE4_PLAN.txt. Same model and loading as stage 3 (AMENDMENT_1; AMENDMENT_2 step 2).
SYNTHETIC ONLY. Writes NO true type (scoring: type_vlm8b_stage4_score.py --part a).

  --smoke  the 5 stage-1 clips (numpy default_rng(1)) -> stage4a_smoke.jsonl (refuses to overwrite); prints clip
           numbers, not names.
  (none)   all 755 clips, resumable: one JSON line per clip appended (flushed) to stage4a_scores.jsonl; clips already
           there are skipped; one line per session in stage4a_sessions.jsonl. Power checked at start and every 50
           clips (paused on battery). Any error stops the run.
This file also holds the stage-4 checks and the resumable driver used by type_vlm8b_stage4b_run.py.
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
import type_vlm8b_stage3_run as R3

OUT = T.OUT
PLAN4, COT, SHA4 = OUT / "STAGE4_PLAN.txt", OUT / "PROMPT_COT.txt", OUT / "STAGE4_SHA256.txt"
PLAN4_SHA = "d27e75056819bae4576b223d4c6cf6efeeecda539d18c964da5ee5fc0d3f3807"
COT_SHA = "85f87cfea6c1aee22b3eabf6373255ae114e8b27173eb7632e288de333b3af5d"
SCENE = "not given"
POWER_EVERY = 50
SRC_W, SRC_H, PIX_MAX = 1920, 1080, 448 * 448
FILES_A = {"out": OUT / "stage4a_scores.jsonl", "sessions": OUT / "stage4a_sessions.jsonl",
           "smoke": OUT / "stage4a_smoke.jsonl"}


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def check4():
    T.check_plan()
    for f, h in ((PLAN4, PLAN4_SHA), (COT, COT_SHA)):
        if not f.is_file() or B.sha(f) != h:
            T.fail(f"{f.name} missing or changed (sha256 differs from STAGE4_SHA256.txt)")
    for a in (C.AMEND1, C.AMEND2, SHA4):
        if not a.is_file():
            T.fail(f"{a.name} missing")


def full_size(W, H, pix_max=PIX_MAX):
    """Largest (w, h) with both sides multiples of 32, exactly the aspect ratio W:H, and w * h <= pix_max."""
    ok = [(w, w * H // W) for w in range(32, W + 1, 32)
          if (w * H) % W == 0 and (w * H // W) % 32 == 0 and w * (w * H // W) <= pix_max]
    if not ok:
        T.fail(f"no size with sides multiples of 32 keeps the aspect ratio {W}:{H}")
    return max(ok, key=lambda s: s[0] * s[1])


FULL_W, FULL_H = full_size(SRC_W, SRC_H)  # (512, 288), as STAGE4_PLAN.txt


def prepare_full(p, man, meta):
    """The 16 window-A frames, full frame, resized (BICUBIC) to FULL_W x FULL_H."""
    import vlm_zero_shot as vz
    from PIL import Image
    W, H = int(meta["width"]), int(meta["height"])
    if (W, H) != (SRC_W, SRC_H):
        T.fail(f"{p}: metadata size {W}x{H}, expected {SRC_W}x{SRC_H}")
    idx = json.loads(man["frame_indices"])
    if len(idx) != 16:
        T.fail(f"{p}: {len(idx)} window-A frames")
    clip = {"video": str(T.DATASET / p), "rgb_path": p, "no_frames": int(meta["no_frames"]),
            "duration": float(meta["duration"])}
    got = vz.decode(clip, idx, budget=10 ** 12)
    out = []
    for i in idx:
        img = got[i]
        if img.size != (W, H):
            T.fail(f"{p}: decoded {img.size}, metadata {W}x{H}")
        out.append(np.asarray(img.resize((FULL_W, FULL_H), Image.BICUBIC)))
    return np.stack(out), idx, clip["no_frames"] / clip["duration"], clip


def to_cuda(inputs):
    import torch
    x = {k: v.to("cuda") for k, v in inputs.items()}
    x["pixel_values_videos"] = x["pixel_values_videos"].to(torch.bfloat16)
    return x


def drive(tag, files, setup_ctx, process, describe, smoke):
    """Resumable loop shared by 4a and 4b: power checks, one flushed JSON line per clip, session line."""
    import torch
    import vlm_zero_shot as vz
    from transformers import AutoProcessor
    check4()
    proc = AutoProcessor.from_pretrained(T.REPO_ID, revision=T.REV)
    ctx = setup_ctx(proc)
    clips = T.load_clips()
    if smoke:
        T.refuse(files["smoke"])
        pick = sorted(np.random.default_rng(1).choice(len(clips), size=5, replace=False).tolist())
        todo, target, done = [(j, clips[j]) for j in pick], files["smoke"], {}
    else:
        done = R3.read_done(files["out"])
        if not set(done) <= {c[0] for c in clips}:
            T.fail(f"{files['out'].name} has clips outside the 755")
        todo, target = [(j, c) for j, c in enumerate(clips) if c[0] not in done], files["out"]
    sess = {"start": now(), "run": tag, "mode": "smoke" if smoke else "full", "done_before": len(done),
            "todo": len(todo), "stage4_plan_sha256": PLAN4_SHA, "prompt_cot_sha256": COT_SHA,
            "amendment_1_sha256": B.sha(C.AMEND1), "amendment_2_sha256": B.sha(C.AMEND2),
            "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"), "step": R3.STEP2}
    print(f"{now()} {tag}: {len(done)} clips already done, {len(todo)} to do", flush=True)
    if not todo:
        print("nothing to do", flush=True)
        return
    sess["power_start"] = R3.wait_for_mains(vz, "start")
    model = R3.load_model(sess)
    torch.cuda.empty_cache()  # STAGE4_NOTE_oom.txt: once after loading (and before each clip, below)
    sess["pytorch_alloc_conf"] = os.environ.get("PYTORCH_ALLOC_CONF")
    print(f"{now()} loaded in {sess['load_s']:.1f} s; GPU {sess['mem_after_load_alloc_gb']:.2f} GB; "
          f"4-bit {sess['linear4bit_modules']}; PYTORCH_ALLOC_CONF={sess['pytorch_alloc_conf']}", flush=True)
    n, t0 = 0, time.time()
    try:
        with open(target, "a", encoding="utf-8") as f:
            for k, (j, (p, man, meta, e1)) in enumerate(todo):
                if k > 0 and k % POWER_EVERY == 0:
                    R3.wait_for_mains(vz, f"after {k} clips this session")
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                t1 = time.time()
                row = process(model, proc, ctx, p, man, meta, e1)
                row.update(rgb_path=p, clip_index=j, clip_s=time.time() - t1,
                           peak_alloc_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                           peak_reserved_gb=torch.cuda.max_memory_reserved() / 2 ** 30, time=now())
                f.write(json.dumps(row) + "\n")
                f.flush()
                os.fsync(f.fileno())
                n += 1
                if smoke:
                    print(f"{now()} clip #{j} of 755: {describe(row)}; {row['clip_s']:.2f} s; peak allocated "
                          f"{row['peak_alloc_gb']:.2f} GB (reserved {row['peak_reserved_gb']:.2f} GB)", flush=True)
                elif n % 25 == 0:
                    el = time.time() - t0
                    print(f"{now()} {len(done) + n}/755 done; this session {n} in {el / 60:.1f} min "
                          f"({el / n:.2f} s/clip); last peak {row['peak_alloc_gb']:.2f} GB", flush=True)
    finally:
        sess.update(end=now(), done_this_session=n, seconds_this_session=time.time() - t0,
                    done_total=len(R3.read_done(target)), power_end=vz.power()[1])
        if not smoke:
            with open(files["sessions"], "a", encoding="utf-8") as fs:
                fs.write(json.dumps(sess, default=str) + "\n")
        print(f"{now()} session end: {n} clips this session; {sess['done_total']} in {target.name}; power "
              f"{sess['power_end']}", flush=True)


# ------------------------------------------------------------------ 4a

def setup_a(proc):
    pre, cand = R3.candidates(proc.tokenizer)
    return {"pre": pre, "cand": cand, "text": T.prompt_text(SCENE)}


def process_a(model, proc, ctx, p, man, meta, e1):
    import vlm_smoke_test as smoke
    t1 = time.time()
    frames, idx, fps, clip = prepare_full(p, man, meta)
    prep = time.time() - t1
    inputs, _, _ = smoke.build_inputs(proc, frames, idx, fps, clip, prompt_text_in=ctx["text"])
    x = to_cuda(inputs)
    grid = x["video_grid_thw"].tolist()[0]
    if grid != [8, FULL_H // 16, FULL_W // 16]:
        T.fail(f"{p}: video grid {grid}, expected [8, {FULL_H // 16}, {FULL_W // 16}]")
    (scores, tok_lp, prefix_lp), sc_s = R3.timed_score(model, x, ctx["pre"], ctx["cand"])
    row = R3.row_for(p, x, scores, tok_lp, prefix_lp, prep, sc_s, {"side": None, "left": None, "top": None})
    row.update(view="full frame", frame_w=FULL_W, frame_h=FULL_H, prompt_file="PROMPT.txt")
    del x
    return row


def describe_a(r):
    return (f"frame {r['frame_w']}x{r['frame_h']}, grid {r['video_grid_thw']}, input tokens {r['input_tokens']}; "
            f"argmax {r['argmax_type']}; p {[round(v, 4) for v in r['p']]}; mass {r['mass']:.4f}; "
            f"frames {r['prep_s']:.2f} s, scoring {r['score_s']:.2f} s")


def cli(files):
    """(files, smoke): --smoke runs the 5 stage-1 clips; --smoke-out NAME writes them to results/type_vlm8b/NAME."""
    a = sys.argv[1:]
    if "--smoke-out" in a:
        files = dict(files, smoke=OUT / a[a.index("--smoke-out") + 1])
    return files, "--smoke" in a


if __name__ == "__main__":
    files, smoke = cli(FILES_A)
    drive("4a", files, setup_a, process_a, describe_a, smoke)

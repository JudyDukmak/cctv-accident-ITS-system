"""AMENDMENT_4 debug (GPU, .venv-vlm): why did the 4b smoke test still try to allocate 1.16 GiB after AMENDMENT_3?
SYNTHETIC ONLY. Produces NO 4b answer: it uses the OLD PROMPT.txt on stage-1 clip #26 (the first of the 5 stage-1 clips,
whose stage-2 answer is known); the forced 384-token decode is only a memory test and its text is not saved or printed.
No true type is read or printed.

For each loading (A3 = AMENDMENT_2 step 2 + AMENDMENT_3, i.e. what the failed smoke test used; A4 = A3 + CPU embedding):
  - which modules still have an accelerate offload hook;
  - generate exactly as stage 2 (max_new_tokens 64): per call to lm_head the number of positions it receives (prefill and
    every decoding step), per call to the input embedding the GPU memory it allocates transiently, the largest free block
    inside PyTorch's reserved memory before the call, and the free memory on the card; answer vs stage 2;
  - the same with a forced 384-token decode (min_new_tokens = max_new_tokens = 384, the 4b token limit), where the
    smoke test failed; an out-of-memory error is caught and recorded with the decoding step.
And: the CPU embedding output equals the hooked (GPU-copy) embedding output on the clip's input ids (torch.equal).
Writes results/type_vlm8b/amend4_debug.json (refuses to overwrite).
"""
import json
import os
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"

import type_vlm8b as T
import type_vlm8b_stage3_run as R3
import type_vlm8b_stage4b_amend3 as M3
import type_vlm8b_stage4b_amend4 as M4

OUT_JSON = T.OUT / "amend4_debug.json"
GIB = 2 ** 30


def largest_free_reserved():
    import torch
    best = 0
    for seg in torch.cuda.memory_snapshot():
        for b in seg["blocks"]:
            if b["state"] == "inactive":
                best = max(best, b["size"])
    return best / GIB


class Probe:
    """Forward pre/post hooks on the current input embedding and lm_head modules."""

    def __init__(self, model):
        import torch
        self.torch = torch
        self.emb, self.head = model.get_input_embeddings(), model.lm_head
        self.rows, self.peak = [], 0
        self.h = [self.emb.register_forward_pre_hook(self.pre("embed")), self.emb.register_forward_hook(self.post),
                  self.head.register_forward_pre_hook(self.pre("lm_head")), self.head.register_forward_hook(self.post)]

    def pre(self, kind):
        def f(mod, args):
            t = self.torch
            t.cuda.synchronize()
            x = args[0]
            self.cur = {"kind": kind, "positions": int(x.shape[1]) if x.dim() >= 2 else int(x.numel()),
                        "alloc_before_gb": t.cuda.memory_allocated() / GIB,
                        "reserved_before_gb": t.cuda.memory_reserved() / GIB,
                        "largest_free_reserved_gb": largest_free_reserved(),
                        "free_on_card_gb": t.cuda.mem_get_info()[0] / GIB}
            self.peak = max(self.peak, t.cuda.max_memory_allocated())  # overall peak kept across the per-call resets
            t.cuda.reset_peak_memory_stats()
            self.rows.append(self.cur)
        return f

    def post(self, mod, args, out):
        t = self.torch
        t.cuda.synchronize()
        self.cur["transient_alloc_gb"] = (t.cuda.max_memory_allocated() - self.cur["alloc_before_gb"] * GIB) / GIB
        self.cur["done"] = True

    def remove(self):
        for h in self.h:
            h.remove()

    def summary(self):
        S = {}
        for kind in ("embed", "lm_head"):
            r = [x for x in self.rows if x["kind"] == kind]
            if not r:
                continue
            S[kind] = {"calls": len(r), "positions_per_call_first10": [x["positions"] for x in r[:10]],
                       "positions_per_call_set": sorted({x["positions"] for x in r}),
                       "max_transient_alloc_gb": max(x.get("transient_alloc_gb", float("nan")) for x in r),
                       "min_largest_free_reserved_gb": min(x["largest_free_reserved_gb"] for x in r),
                       "min_free_on_card_gb": min(x["free_on_card_gb"] for x in r),
                       "last_call": r[-1]}
        return S


def run_gen(model, proc, x, n_min, n_max, tag, s2_raw=None):
    import torch
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    pr = Probe(model)
    n_in = int(x["input_ids"].shape[1])
    model.model.rope_deltas = None
    res = {"test": tag, "input_tokens": n_in, "min_new_tokens": n_min, "max_new_tokens": n_max}
    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            out = model.generate(**x, max_new_tokens=n_max, min_new_tokens=n_min, do_sample=False, use_cache=True,
                                 temperature=None, top_p=None, top_k=None)
        res["oom"] = False
        res["new_tokens"] = int(out.shape[1] - n_in)
        if s2_raw is not None:
            raw = proc.batch_decode(out[:, n_in:].cpu(), skip_special_tokens=True)[0]
            res["answer"], res["answer_equal_stage2"] = raw, raw == s2_raw
        del out
    except torch.OutOfMemoryError as e:
        res["oom"] = True
        res["oom_message"] = str(e).split(" If reserved")[0]
        emb_calls = [r for r in pr.rows if r["kind"] == "embed"]
        res["oom_in"] = pr.rows[-1]["kind"] if not pr.rows[-1].get("done") else "elsewhere"
        res["oom_at_forward"] = len(emb_calls)  # 1 = prefill, k = decoding step k - 1
    res["gen_s"] = time.perf_counter() - t0
    res["peak_alloc_gb"] = max(pr.peak, torch.cuda.max_memory_allocated()) / GIB
    res["probe"] = pr.summary()
    pr.remove()
    torch.cuda.empty_cache()
    e, h = res["probe"].get("embed", {}), res["probe"].get("lm_head", {})
    print(f"{M3.now()} [{tag}] input tokens {n_in}; OOM {res['oom']}"
          + (f" at forward {res['oom_at_forward']} (1 = prefill) in {res['oom_in']}" if res["oom"] else
             f"; new tokens {res['new_tokens']}") + (f"; answer equal to stage 2 {res.get('answer_equal_stage2')}"
                                                     if s2_raw is not None and not res["oom"] else "")
          + f"; {res['gen_s']:.1f} s", flush=True)
    print(f"    embed: {e.get('calls')} calls, max transient GPU alloc {e.get('max_transient_alloc_gb', 0):.3f} GB, "
          f"min largest free reserved block {e.get('min_largest_free_reserved_gb', 0):.3f} GB, min free on card "
          f"{e.get('min_free_on_card_gb', 0):.3f} GB", flush=True)
    print(f"    lm_head: {h.get('calls')} calls, positions per call {h.get('positions_per_call_set')} (first 10 "
          f"{h.get('positions_per_call_first10')}), max transient GPU alloc {h.get('max_transient_alloc_gb', 0):.3f} GB",
          flush=True)
    print(f"    peak allocated {res['peak_alloc_gb']:.2f} GB", flush=True)
    return res


def main():
    import torch
    from transformers import AutoProcessor
    T.check_plan()
    T.refuse(OUT_JSON)
    out = {"start": M3.now(), "torch": torch.__version__, "device": torch.cuda.get_device_name(0)}
    proc = AutoProcessor.from_pretrained(T.REPO_ID, revision=T.REV)
    clips = T.load_clips()
    j = M3.pick5(clips)[0]
    p, man, meta, e1 = clips[j]
    out["clip_index"] = j
    s2_raw = R3.read_done(T.OUT / "stage2_answers.jsonl")[p]["raw_answer"]
    sess = {}
    model = R3.load_model(sess)  # AMENDMENT_2 step 2, unchanged
    out["offloaded_after_amendment_2"] = M4.offloaded(model)
    out["lm_head_amendment_3"] = M3.cpu_head(model)
    out["offloaded_after_amendment_3"] = M4.offloaded(model)
    torch.cuda.empty_cache()
    out["alloc_after_load_gb"] = torch.cuda.memory_allocated() / GIB
    print(f"{M3.now()} clip #{j}; offloaded modules after AMENDMENT_2 step 2: {out['offloaded_after_amendment_2']}; "
          f"after AMENDMENT_3: {out['offloaded_after_amendment_3']}; GPU allocated {out['alloc_after_load_gb']:.2f} GB",
          flush=True)
    x, _, _ = R3.build(proc, p, man, meta, e1, T.prompt_text("not given"))
    with torch.no_grad():
        e_hook = model.get_input_embeddings()(x["input_ids"]).cpu()
    out["tests"] = [run_gen(model, proc, x, 0, T.MAX_NEW, "A3 generate as stage 2", s2_raw),
                    run_gen(model, proc, x, 384, 384, "A3 forced 384-token decode")]
    out["embed_amendment_4"] = M4.cpu_embed(model)
    out["offloaded_after_amendment_4"] = M4.offloaded(model)
    torch.cuda.empty_cache()
    with torch.no_grad():
        e_cpu = model.get_input_embeddings()(x["input_ids"]).cpu()
    out["embedding_equal_hook_vs_cpu"] = bool(torch.equal(e_hook, e_cpu))
    out["embedding_dtype"] = [str(e_hook.dtype), str(e_cpu.dtype)]
    print(f"{M3.now()} AMENDMENT_4 CPU embedding: offloaded modules left {out['offloaded_after_amendment_4']}; output "
          f"equal to the hooked embedding {out['embedding_equal_hook_vs_cpu']} ({out['embedding_dtype']})", flush=True)
    out["tests"] += [run_gen(model, proc, x, 0, T.MAX_NEW, "A4 generate as stage 2", s2_raw),
                     run_gen(model, proc, x, 384, 384, "A4 forced 384-token decode")]
    out["end"] = M3.now()
    OUT_JSON.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(f"{M3.now()} wrote {OUT_JSON.name}", flush=True)


if __name__ == "__main__":
    main()

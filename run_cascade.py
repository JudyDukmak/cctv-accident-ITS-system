"""Cascade runner for the single real run: Classifier t_hat -> window A -> QLoRA epoch-1 answer (type, box).

For each clip and each Classifier seed it
  a. takes t_hat from that seed's Classifier prediction CSV;
  b. builds window A exactly as the QLoRA frame cache was built: vz.window_times(t_hat, bq.HALF_S, bq.N_FRAMES) +
     vz.to_indices (the manifest rule), then build_qlora_data.cache_clip (vz.decode, model_frames 452x254 -> 448x256
     PIL bicubic, JPEG quality 95, the cache's .npz format) into this run's own frame folder, read back with
     build_qlora_data.read_npz (all imported; bq.CACHE / bq.CLIP_INFO are pointed at this run in memory only);
  c. runs the checkpoint named in results/qlora_train/checkpoint_choice.txt (epoch 1) on the base model of
     train_qlora.load (NF4), with train_qlora.example (same prompt, processor settings, frame indices and fps) and the
     epoch-1 validation's generate call (greedy, max_new_tokens 64, use_cache) and decoding;
  d. parses the answer with narrow_prompt_v2.parse_v2 and writes one row per clip and seed.
The type source is a setting (--type-source): x, y always come from the QLoRA answer. "qlora" = the QLoRA answer's own
type (written by --run). The real-run type rows of results/real_cascade/PLAN.txt run as separate steps (--type) on
the --run output, one model per step and venv:
  motion_v1         (.venv-ml)  YOLO11x + ByteTrack on window A, v1 rules (results/type_motion/PLAN.txt), involved
                                tracks nearest the QLoRA box centre at t_hat -> type_motion_v1.csv, tracks_motion_v1.jsonl
  vlm8b_calibrated  (.venv-vlm) Qwen3-VL-8B stage 3 answer-string scores on the stage-2 crop around the QLoRA box,
                                calibrated with q from the synthetic stage3_q.json -> type_vlm8b_calibrated.csv/.jsonl
  vlm8b_cot         (.venv-vlm) Qwen3-VL-8B stage 4b chain of thought (PROMPT_COT.txt, AMENDMENT_4 loading)
                                -> type_vlm8b_cot.csv/.jsonl
Real-data adaptations (PLAN.txt section 3; identical results on synthetic): frames the training path refuses
(decoded size not 452 x 254) are decoded at native size and resized to 448 x 256 (aspect not kept); frame indices
past the last decodable frame repeat that frame; the minimum frames in the motion heading span is
min(5, max(3, floor(0.5 x fps))) (5 at 20 fps); the decoded frame size is used where it differs from the metadata.

Data modes:
  --data synthetic  every path must be a synthetic clip; clip info from vz.load_clips (metadata-synthetic.csv).
  --data real       refuses to start unless results/real_cascade/APPROVED.txt exists (this script never creates it).
                    Clip info from metadata-real.csv, keeping ONLY path, no_frames, duration, height, width (the
                    columns build_frame_cache.py --real reads; fps = no_frames / duration, the Classifier's rule).
Nothing real is read before the APPROVED.txt check.

Modes (from cctv-accident-ITS-system/):
  .venv-vlm\\Scripts\\python.exe run_cascade.py --make-dry-list
  .venv-vlm\\Scripts\\python.exe -u run_cascade.py --run --data synthetic --clips results\\cascade_dry_run\\dry_list.csv
        --pred 0=results\\diagnostics\\C_cctv_seeds012\\seed0_frozen\\tta_clip_predictions_flip.csv
        --out results\\cascade_dry_run --frames-dir cache\\cascade_dry_run_v1
  .venv-vlm\\Scripts\\python.exe run_cascade.py --compare          (dry run vs results/qlora_train val_epoch1 + cache)
  .venv-ml\\Scripts\\python.exe run_cascade.py --score --data synthetic --out results\\cascade_dry_run
  .venv-ml\\Scripts\\python.exe run_cascade.py --report
  run_cascade.py --make-synthetic-place --out DIR [--subset stage1]   (checks: place file from the saved epoch-1 answers)
  run_cascade.py --type --type-source motion_v1|vlm8b_calibrated|vlm8b_cot --data synthetic|real --out DIR
  .venv-ml\\Scripts\\python.exe run_cascade.py --score-rows --data synthetic|real --out DIR
Mains power is checked at the start, every POWER_CHECK_EVERY windows and at the end (on battery: stop, exit 4; the
run resumes from predictions.csv).
"""
import argparse
import collections
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
DATASET = REPO_ROOT / "ACCIDENT" / "dataset"
META_SYN = DATASET / "metadata-synthetic.csv"
META_REAL = DATASET / "metadata-real.csv"
REAL_META_KEEP = ("path", "no_frames", "duration", "height", "width")  # no label column is kept
APPROVED = REPO_ROOT / "results" / "real_cascade" / "APPROVED.txt"
DRY = REPO_ROOT / "results" / "cascade_dry_run"
DRY_LIST_CSV, DRY_LIST_TXT = DRY / "dry_list.csv", DRY / "LIST.txt"
MANIFEST = REPO_ROOT / "results" / "qlora_data" / "manifest.csv"
QT = REPO_ROOT / "results" / "qlora_train"
CHOICE = QT / "checkpoint_choice.txt"
SCORER_CONFIG = REPO_ROOT / "scorer_config.json"
SEED0_PRED = REPO_ROOT / "results" / "diagnostics" / "C_cctv_seeds012" / "seed0_frozen" / "tta_clip_predictions_flip.csv"
DRY_SEED, DRY_N = 0, 100
TYPE_SOURCES = ("qlora", "motion_v1", "vlm8b_calibrated", "vlm8b_cot")
TYPE_FILES = {"motion_v1": "type_motion_v1.csv", "vlm8b_calibrated": "type_vlm8b_calibrated.csv",
              "vlm8b_cot": "type_vlm8b_cot.csv"}
POWER_CHECK_EVERY = 25
COLUMNS = ["clip", "seed", "t_hat", "x", "y", "type", "type_source", "raw_answer", "valid", "reason", "bbox",
           "qlora_type", "status", "frame_first", "frame_last", "win_start_s", "win_end_s", "frames_file",
           "prep_s", "gpu_s", "new_tokens", "finished_utc", "t_source", "frame_indices", "frames_rule",
           "frames_repeated", "decoded_size"]
# real run (results/real_cascade/PLAN.txt)
REAL_DIR = REPO_ROOT / "results" / "real_cascade"
REAL_PLAN, REAL_PLAN_SHA = REAL_DIR / "PLAN.txt", "2278530f2a2eb3066d37b7c043701048b6ca895179432f52fbc28e867300b76d"
TEST_SET, TEST_MANIFEST = REPO_ROOT / "real_test_set.csv", REPO_ROOT / "real_test_set_manifest.json"
FALLBACK_TYPE, FALLBACK_POINT = "rear-end", (0.5, 0.5)
TRAIN_DECODED = (452, 254)  # vz.decode size of a 16:9 frame at the 448 x 256 pixel budget (training path)
STAGE3_Q = REPO_ROOT / "results" / "type_vlm8b" / "stage3_q.json"
STAGE3_Q_SHA = "5fe3a2889da869b03431ef28d807c69d713180d5e74bc7dc8b8cf053f5f62b6e"
REAL_SEED_PRED = {s: REPO_ROOT / "results" / "real_test" / "predictions" / f"C_cctv_seed{s}" / "clip_predictions.csv"
                  for s in (0, 1, 2)}
STAGE_C2_REPORT = REPO_ROOT / "results" / "real_test" / "stage_C2" / "report.txt"
BOOT_N, BOOT_SEED = 2000, 0
TYPES5 = ["head-on", "rear-end", "t-bone", "sideswipe", "single"]


def fail(msg):
    sys.exit(f"ERROR: {msg}")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rcsv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def norm(p):
    return p.replace("\\", "/")


def stem(p):
    return Path(norm(p)).stem


def name_key(p):
    """Clips are matched by file name only (CLAUDE.md)."""
    return Path(norm(p)).name


def check_real_plan():
    """PLAN.txt unchanged, and the frozen test set equal to its manifest (sha256 only; no row is read here)."""
    if not REAL_PLAN.is_file() or sha256(REAL_PLAN) != REAL_PLAN_SHA:
        fail(f"{REAL_PLAN} missing or changed since it was written (sha256 differs from PLAN_SHA256.txt)")
    want = json.loads(TEST_MANIFEST.read_text(encoding="utf-8"))["output_sha256"]
    if sha256(TEST_SET) != want:
        fail(f"{TEST_SET.name} sha256 differs from {TEST_MANIFEST.name}")


def read_paths(p):
    """The clip column only (rgb_path, else path) of a clip list; no other column is kept."""
    with open(p, newline="", encoding="utf-8") as f:
        rd = csv.reader(f)
        head = next(rd)
        col = "rgb_path" if "rgb_path" in head else "path" if "path" in head else None
        if col is None:
            fail(f"{p}: no rgb_path or path column")
        k = head.index(col)
        paths = [norm(r[k]) for r in rd if r]
    if len({name_key(x) for x in paths}) != len(paths):
        fail(f"{p}: duplicated file names")
    return paths


def decode_tail(vz, ci, idx, budget):
    """vz.decode; if frames past the end of the file are missing (a file that ends before metadata no_frames,
    decision 2026-11-15), they are replaced by the last decodable frame. Returns (frames by index, n repeated)."""
    try:
        return vz.decode(ci, idx, budget), 0
    except SystemExit:
        pass
    import av
    from PIL import Image
    wanted, got, last_i, last = set(idx), {}, -1, None

    def conv(frame):  # exactly as vz.decode
        img = frame.to_image().convert("RGB")
        s = min(1.0, math.sqrt(budget / (img.width * img.height)))
        return img.resize((round(img.width * s), round(img.height * s)), Image.BICUBIC) if s < 1.0 else img

    with av.open(ci["video"]) as container:
        for i, frame in enumerate(container.decode(video=0)):
            last_i, last = i, frame
            if i in wanted:
                got[i] = conv(frame)
            if i >= max(wanted):
                break
    if last is None:
        raise RuntimeError("no decodable frame")
    missing = sorted(wanted - set(got))
    if any(m <= last_i for m in missing):
        raise RuntimeError(f"frames {missing[:5]} missing inside the file (last decodable frame {last_i})")
    tail = got[last_i] if last_i in got else conv(last)
    for m in missing:
        got[m] = tail.copy()
    return got, len(missing)


def write_npz(bq, out, idx, frames):
    """One window in the QLoRA cache format (as build_qlora_data.cache_clip)."""
    jp = [bq.jpeg_bytes(f) for f in frames]
    off = np.zeros(len(jp) + 1, dtype=np.int64)
    off[1:] = np.cumsum([len(b) for b in jp])
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, frame_idx=np.array(idx, dtype=np.int32), offsets=off, data=np.concatenate(jp),
                 size=np.array([bq.MODEL_W, bq.MODEL_H], dtype=np.int32))
    os.replace(tmp, out)


def adapted_frames(vz, bq, c, ci, wins, frames_dir):
    """PLAN.txt section 3, used only when build_qlora_data.cache_clip refuses a clip: frames past the end repeat the
    last decodable frame; a decoded size other than 452 x 254 is decoded at native size and resized to 448 x 256
    (PIL bicubic, aspect not kept). Same .npz format. Returns (rule, n repeated, decoded size)."""
    from PIL import Image
    allidx = sorted({i for idx in wins.values() for i in idx})
    got, nrep = decode_tail(vz, ci, allidx, vz.PIXEL_BUDGET)
    if all(got[i].size == TRAIN_DECODED for i in allidx):
        rule, frames_for, size = "training path", (lambda idx: bq.model_frames(got, idx)), TRAIN_DECODED
    else:
        got, nrep = decode_tail(vz, ci, allidx, 10 ** 12)
        size = got[allidx[0]].size
        rule = "stretched to 448x256"
        frames_for = lambda idx: np.stack([np.asarray(got[i].resize((bq.MODEL_W, bq.MODEL_H), Image.BICUBIC))
                                           for i in idx])
    for s, idx in wins.items():
        write_npz(bq, frames_dir / f"{stem(c)}_s{s}.npz", idx, frames_for(idx))
    return rule + (f", {nrep} frames past the end repeated" if nrep else ""), nrep, size


def chosen_checkpoint():
    m = re.search(r"CHOSEN: epoch (\d+) -> (.+?) \(", CHOICE.read_text(encoding="utf-8"))
    if not m:
        fail(f"no CHOSEN line in {CHOICE}")
    p = Path(m.group(2).strip())
    if not (p / "adapter_model.safetensors").is_file():
        fail(f"{p}: adapter_model.safetensors not found")
    return int(m.group(1)), p


# ------------------------------------------------------------------ dry-run list

def make_dry_list():
    if DRY_LIST_CSV.exists() or DRY_LIST_TXT.exists():
        fail(f"{DRY_LIST_TXT} exists; the dry-run list is drawn once")
    pool = sorted((r for r in rcsv(MANIFEST) if r["fold"] == "1" and r["window"] == "A"), key=lambda r: r["rgb_path"])
    if len(pool) != 755:
        fail(f"expected 755 fold-1 window-A rows, found {len(pool)}")
    rng = np.random.default_rng(0)
    pick = sorted(rng.choice(len(pool), size=DRY_N, replace=False).tolist())
    rows = [pool[i] for i in pick]
    DRY.mkdir(parents=True, exist_ok=True)
    with open(DRY_LIST_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rgb_path", "manifest_centre_s", "manifest_frame_indices", "frames_path"])
        w.writerows([(r["rgb_path"], r["centre_s"], r["frame_indices"], r["frames_path"]) for r in rows])
    txt = "\n".join([
        f"Cascade dry-run list, written {now()} before any run",
        f"{DRY_N} of the 755 fold-1 window-A rows of {MANIFEST.relative_to(REPO_ROOT)} (sha256 {sha256(MANIFEST)}): "
        "rows sorted by rgb_path, positions drawn with numpy default_rng(0).choice(755, 100, replace=False), kept in "
        "rgb_path order. t_hat: Classifier seed 0 (the source of window A), "
        f"{SEED0_PRED.relative_to(REPO_ROOT)} (sha256 {sha256(SEED0_PRED)}).",
        f"types: {dict(sorted(collections.Counter(r['type'] for r in rows).items()))}",
        f"{DRY_LIST_CSV.name} sha256 {sha256(DRY_LIST_CSV)}"]) + "\n"
    DRY_LIST_TXT.write_text(txt, encoding="utf-8")
    print(txt)


# ------------------------------------------------------------------ clip info

def clip_info_synthetic(vz, paths):
    clips = {c["rgb_path"]: c for c in vz.load_clips()}  # all 2211 synthetic clips (fps = no_frames / duration)
    out = {}
    for p in paths:
        if not norm(p).startswith("synthetic_videos/") or norm(p) not in clips:
            fail(f"{p}: not a synthetic clip (--data synthetic)")
        c = dict(clips[norm(p)])
        c.pop("t_hat", None)  # t_hat comes from the --pred CSVs only
        out[norm(p)] = c
    return out


def clip_info_real(paths):
    """Only after APPROVED.txt. Keeps path, no_frames, duration, height, width of metadata-real.csv; drops the rest.
    Matched by file name; the video path is metadata-real.csv's own path."""
    if not APPROVED.is_file():
        fail(f"real metadata needs {APPROVED}; not found, nothing was read")
    keep = {}
    with open(META_REAL, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            k = name_key(r["path"])
            if k in keep:
                fail(f"{k}: twice in {META_REAL.name}")
            keep[k] = {c: r[c] for c in REAL_META_KEEP}  # label columns are not kept
    out = {}
    for p in paths:
        m = keep.get(name_key(p))
        if m is None:
            fail(f"{p}: not in {META_REAL.name}")
        nf, dur = int(m["no_frames"]), float(m["duration"])
        out[norm(p)] = {"rgb_path": norm(p), "video": str(DATASET / norm(m["path"])), "no_frames": nf, "duration": dur,
                        "fps": nf / dur, "width": int(m["width"]), "height": int(m["height"])}
    return out


# ------------------------------------------------------------------ type source

def type_from_source(source, qlora_answer, clip, seed):
    """The collision type of one window. Only "qlora" exists now: the QLoRA answer's (parsed) type."""
    if source == "qlora":
        return qlora_answer["collision_type"]
    fail(f"unknown type source {source!r}")


# ------------------------------------------------------------------ run

def run(args):
    if args.data == "real" and not APPROVED.is_file():  # first statement: nothing real is read before this
        fail(f"real mode needs {APPROVED} (created by the user, never by this script); not found, nothing was read")
    if args.type_source != "qlora":
        fail("--run writes the QLoRA answer (--type-source qlora); the other type sources run with --type")
    if args.data == "real":
        check_real_plan()
    sys.path.insert(0, str(REPO_ROOT))
    import vlm_zero_shot as vz  # frozen; imported only
    import narrow_prompt_v2 as n2
    import build_qlora_data as bq
    import train_qlora as tq

    out, frames_dir = Path(args.out).resolve(), Path(args.frames_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    pred_csv, raw_jsonl, info_txt = out / "predictions.csv", out / "raw_answers.jsonl", out / "RUN_INFO.txt"
    clips_list = read_paths(args.clips)  # the clip column only
    if args.limit:
        clips_list = clips_list[:args.limit]
    seeds = {}
    for spec in args.pred:
        s, p = spec.split("=", 1)
        rows = {}
        for r in rcsv(p):
            k = name_key(r[args.path_col])
            if k in rows:
                fail(f"{k}: twice in {p}")
            rows[k] = r
        seeds[int(s)] = (Path(p), rows)
    info = clip_info_synthetic(vz, clips_list) if args.data == "synthetic" else clip_info_real(clips_list)
    t_hat, t_src = {}, {}
    for s, (p, rows) in seeds.items():
        for c in clips_list:
            r = rows.get(name_key(c))
            if r is None:
                fail(f"{c}: no row in {p}")
            v = float(r[args.t_col])
            if not np.isfinite(v):
                fail(f"{c}: t_hat not finite in {p}")
            t_hat[(c, s)] = v
            fb = str(r.get("fallback", "")).strip().lower() in ("true", "1")
            t_src[(c, s)] = "fallback midpoint (no window)" if fb else "classifier"
    tq.check_config()  # the frozen QLoRA decisions (prompt etc.) still match CONFIG.txt
    epoch, ckpt = chosen_checkpoint()
    done = {(r["clip"], int(r["seed"])) for r in rcsv(pred_csv)} if pred_csv.exists() else set()
    todo = [(c, s) for c in clips_list for s in sorted(seeds) if (c, s) not in done]

    def event(msg):
        line = f"{now()} {msg}"
        print(line, flush=True)
        with open(out / "run_events.txt", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    on, ptxt = vz.power()
    event(f"START/RESUME: {len(done)} windows done, {len(todo)} to do; power {ptxt}")
    if not on:
        event("STOPPED: on battery at start")
        sys.exit(4)
    if not info_txt.exists():
        info_txt.write_text("\n".join([
            f"Cascade run started {now()}; data {args.data}; type source {args.type_source}",
            f"command: {' '.join(sys.argv)}",
            f"clips: {args.clips} ({len(clips_list)} clips, sha256 {sha256(args.clips)})",
            *[f"seed {s}: {p} (sha256 {sha256(p)}), path column {args.path_col}, t_hat column {args.t_col}"
              for s, (p, _) in sorted(seeds.items())],
            f"checkpoint: epoch {epoch} {ckpt} (adapter sha256 {sha256(ckpt / 'adapter_model.safetensors')}), from "
            f"{CHOICE.relative_to(REPO_ROOT)}",
            f"prompt sha256 {vz.text_sha(tq.PROMPT)} (train_qlora.PROMPT; CONFIG.txt checked); greedy, max_new_tokens "
            f"{tq.MAX_NEW_TOKENS}; parser narrow_prompt_v2.parse_v2",
            f"window: vz.window_times(t_hat, {bq.HALF_S} s, {bq.N_FRAMES}) + vz.to_indices; frames: "
            f"build_qlora_data.cache_clip into {frames_dir} (JPEG quality {bq.JPEG_Q}, {bq.MODEL_W}x{bq.MODEL_H})",
            f"sha256 run_cascade.py {sha256(Path(__file__))}"]) + "\n", encoding="utf-8")
    if not todo:
        event("nothing to do")
        return

    import torch
    from peft import PeftModel

    proc, base = tq.load(lora=False)  # processor + NF4 base model, exactly as the training script loads it
    model = PeftModel.from_pretrained(base, str(ckpt), is_trainable=False)
    model.eval()
    device = next(model.parameters()).device
    event(f"model loaded: base {vz.smoke.MODELS[vz.MODEL_KEY]} ({vz.PRECISION}) + adapter {ckpt.name}")
    bq.CACHE = frames_dir  # in memory only: cache_clip writes this run's windows here, never into the QLoRA cache
    new = not pred_csv.exists()
    by_clip = {}
    for c, s in todo:
        by_clip.setdefault(c, []).append(s)
    n_done = 0
    with open(pred_csv, "a", newline="", encoding="utf-8") as fp, open(raw_jsonl, "a", encoding="utf-8") as fj:
        w = csv.DictWriter(fp, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        for c, ss in by_clip.items():
            ci = info[c]
            bq.CLIP_INFO[c] = ci
            wins = {s: vz.to_indices(ci, vz.window_times(ci, t_hat[(c, s)], bq.HALF_S, bq.N_FRAMES)) for s in ss}
            t0 = time.perf_counter()
            err, rule, nrep, dsize = None, "training path", 0, TRAIN_DECODED
            try:
                bq.cache_clip(c, [(f"s{s}", wins[s]) for s in ss])
            except (SystemExit, RuntimeError) as e:  # vz.decode / model_frames refuse: PLAN.txt section 3 rules
                try:
                    rule, nrep, dsize = adapted_frames(vz, bq, c, ci, {s: wins[s] for s in ss}, frames_dir)
                except (SystemExit, RuntimeError) as e2:
                    err = f"{e} | adapted frames: {e2}"
            prep = (time.perf_counter() - t0) / len(ss)
            for s in ss:
                idx = wins[s]
                ff = frames_dir / f"{stem(c)}_s{s}.npz"
                row = {"clip": c, "seed": s, "t_hat": t_hat[(c, s)], "type_source": args.type_source,
                       "frame_first": idx[0], "frame_last": idx[-1], "win_start_s": idx[0] / ci["fps"],
                       "win_end_s": idx[-1] / ci["fps"], "frames_file": str(ff), "prep_s": prep, "finished_utc": now(),
                       "t_source": t_src[(c, s)], "frame_indices": json.dumps([int(i) for i in idx]),
                       "frames_rule": rule if err is None else "frames error", "frames_repeated": nrep,
                       "decoded_size": f"{dsize[0]}x{dsize[1]}" if err is None else ""}
                if err is not None:  # PLAN.txt: frame centre and the fallback type, counted
                    row.update(status=f"fallback: frames error: {err}", valid=False, raw_answer="",
                               x=FALLBACK_POINT[0], y=FALLBACK_POINT[1], type=FALLBACK_TYPE, qlora_type="", bbox="null")
                else:
                    r = {"frames_path": str(ff), "idx": idx, "fps": ci["fps"], "no_frames": ci["no_frames"],
                         "duration": ci["duration"],
                         "box": [0, 0, 1000, 1000], "type": "rear-end", "visible": False}  # target placeholders: unused
                    inputs, _, _ = tq.example(proc, r, flip=False, with_target=False)
                    n_in = inputs["input_ids"].shape[1]
                    x = tq.to_device(inputs, device)
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    with torch.inference_mode():
                        o = model.generate(**x, max_new_tokens=tq.MAX_NEW_TOKENS, do_sample=False, use_cache=True,
                                           temperature=None, top_p=None, top_k=None)
                    torch.cuda.synchronize()
                    gpu_s = time.perf_counter() - t1
                    text = proc.batch_decode(o[0, n_in:][None], skip_special_tokens=True)[0]
                    p = n2.parse_v2(text)
                    row.update(status="ok", raw_answer=text, valid=p["valid"], reason=p["reason"],
                               bbox=json.dumps(p["bbox_2d"]), qlora_type=p["collision_type"], x=p["x"], y=p["y"],
                               type=type_from_source(args.type_source, p, c, s), gpu_s=gpu_s,
                               new_tokens=int(o.shape[1] - n_in))
                    fj.write(json.dumps({"clip": c, "seed": s, "output": text}) + "\n")
                w.writerow(row)
                fp.flush()
                fj.flush()
                n_done += 1
                if n_done % POWER_CHECK_EVERY == 0 and n_done < len(todo):
                    on, ptxt = vz.power()
                    event(f"{len(done) + n_done}/{len(done) + len(todo)} windows; power {ptxt}")
                    if not on:
                        event(f"STOPPED (resumable): on battery after {len(done) + n_done} windows")
                        sys.exit(4)
    on, ptxt = vz.power()
    event(f"FINISHED: {len(done) + n_done} windows; power at end {ptxt}")


# ------------------------------------------------------------------ synthetic place file (checks only)

def make_synthetic_place(args):
    """Check input only (results/real_cascade/PLAN.txt section 6): a --run-format predictions.csv for the 755 fold-1
    window-A clips (or the 5 stage-1 clips, --subset stage1) from the SAVED epoch-1 validation answers and the manifest
    window A (t_hat = centre_s = Classifier seed 0), i.e. the inputs motion v1 Part B and stages 2-4 used."""
    out = Path(args.out).resolve()
    pred_csv = out / "predictions.csv"
    if pred_csv.exists():
        fail(f"{pred_csv} exists; refusing to overwrite")
    man = sorted((r for r in rcsv(MANIFEST) if r["fold"] == "1" and r["window"] == "A"), key=lambda r: norm(r["rgb_path"]))
    if len(man) != 755:
        fail(f"expected 755 fold-1 window-A rows, found {len(man)}")
    if args.subset == "stage1":
        man = [man[j] for j in sorted(np.random.default_rng(1).choice(len(man), size=5, replace=False).tolist())]
    val = {norm(r["rgb_path"]): r for r in rcsv(QT / "val_epoch1.csv")}
    raw = {}
    for line in (QT / "val_epoch1_raw.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            o = json.loads(line)
            raw[norm(o["clip"])] = o["output"]
    out.mkdir(parents=True, exist_ok=True)
    with open(pred_csv, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for m in man:
            c = norm(m["rgb_path"])
            v = val[c]
            idx = json.loads(m["frame_indices"])
            w.writerow({"clip": c, "seed": 0, "t_hat": m["centre_s"], "x": v["x"], "y": v["y"], "type": v["pred_type"],
                        "type_source": "qlora (saved epoch-1 validation answer)", "raw_answer": raw.get(c, ""),
                        "valid": v["valid"], "reason": v["reason"], "bbox": v["bbox"], "qlora_type": v["pred_type"],
                        "status": "ok", "frame_first": idx[0], "frame_last": idx[-1], "win_start_s": m["win_start_s"],
                        "win_end_s": m["win_end_s"], "frames_file": m["frames_path"], "finished_utc": now(),
                        "t_source": "classifier", "frame_indices": m["frame_indices"],
                        "frames_rule": "saved epoch-1 answer (no frames built)", "frames_repeated": 0})
    print(f"{now()} wrote {pred_csv}: {len(man)} clips (saved epoch-1 answers; manifest window A); sha256 {sha256(pred_csv)}")


# ------------------------------------------------------------------ type steps (--type)

TYPE_COLUMNS = ["clip", "seed", "type", "type_source", "fallback", "fallback_reason", "frames_rule", "frames_repeated",
                "decoded_size", "prep_s", "model_s", "finished_utc", "detail"]


def min_frames_for(fps):
    """PLAN.txt section 3: minimum frames in the 1.0 s heading span; 5 at 20 fps (= v1)."""
    return min(5, max(3, int(math.floor(0.5 * fps))))


def classify_fps(O, tracks, f_star, fps):
    """type_motion_oracle.classify with the fps-adapted minimum-frame rule (the only change)."""
    old = O.MIN_FRAMES
    O.MIN_FRAMES = min_frames_for(fps)
    try:
        return O.classify(tracks, f_star, fps)
    finally:
        O.MIN_FRAMES = old


def motion_decode(MT, video, f0, f1, W, H):
    """type_motion_track.decode; if it refuses (file ends early, frame size differs from the metadata), frames f0 ..
    min(f1, last readable) at their decoded size (PLAN.txt section 3). Returns (frames, (W, H), rule)."""
    try:
        return MT.decode(video, f0, f1, W, H), (W, H), "as v1"
    except SystemExit as e:
        first = str(e)
    import cv2
    cap = cv2.VideoCapture(str(video))
    frames, f = [], 0
    try:
        while cap.isOpened() and f <= f1:
            ok, img = cap.read()
            if not ok:
                break
            if f >= f0:
                frames.append(img)
            f += 1
    finally:
        cap.release()
    sizes = {im.shape[:2] for im in frames}
    if len(sizes) > 1:
        raise RuntimeError(f"frame sizes differ within the window: {sizes}")
    size = (frames[0].shape[1], frames[0].shape[0]) if frames else (W, H)
    return frames, size, f"adapted ({first.replace('ERROR: ', '')}): {len(frames)} frames decoded, size {size[0]}x{size[1]}"


def vlm_prepare(vz, T, B, c, ci, man, meta, e1, size):
    """type_vlm8b_stage1b.prepare (the stage-2 crop); if it refuses, PLAN.txt section 3: frames past the end repeat
    the last decodable frame, and the decoded size is used for the crop."""
    try:
        fr, idx, fps, clip, info = B.prepare(c, man, meta, e1, size)
        return fr, idx, fps, clip, info, "as stage 2", 0, (int(meta["width"]), int(meta["height"]))
    except SystemExit:
        pass
    from PIL import Image
    idx = json.loads(man["frame_indices"])
    clip = {"video": ci["video"], "rgb_path": c, "no_frames": ci["no_frames"], "duration": ci["duration"]}
    got, nrep = decode_tail(vz, clip, idx, 10 ** 12)
    sizes = {got[i].size for i in idx}
    if len(sizes) != 1:
        raise RuntimeError(f"decoded frame sizes differ: {sizes}")
    W, H = sizes.pop()
    left, top, side, info = T.crop_square(e1, W, H)
    out = [np.asarray(got[i].crop((left, top, left + side, top + side)).resize((size, size), Image.BICUBIC)) for i in idx]
    info.update(left=left, top=top)
    rule = "decoded size used" + (f", {nrep} frames past the end repeated" if nrep else "")
    return np.stack(out), idx, clip["no_frames"] / clip["duration"], clip, info, rule, nrep, (W, H)


def type_step(args):
    if args.data == "real" and not APPROVED.is_file():  # first statement: nothing real is read before this
        fail(f"real mode needs {APPROVED} (created by the user, never by this script); not found, nothing was read")
    if args.type_source not in TYPE_FILES:
        fail(f"--type needs --type-source one of {sorted(TYPE_FILES)}")
    check_real_plan()
    sys.path.insert(0, str(REPO_ROOT))
    import vlm_zero_shot as vz
    out = Path(args.out).resolve()
    place = [r for r in rcsv(out / "predictions.csv") if int(r["seed"]) == args.seed]
    if not place:
        fail(f"{out / 'predictions.csv'}: no seed-{args.seed} rows (run --run first)")
    if len({r["clip"] for r in place}) != len(place):
        fail("a clip appears twice in the place predictions")
    paths = [r["clip"] for r in place]
    info = clip_info_synthetic(vz, paths) if args.data == "synthetic" else clip_info_real(paths)
    target = out / TYPE_FILES[args.type_source]
    done = {r["clip"] for r in rcsv(target) if int(r["seed"]) == args.seed} if target.exists() else set()
    if not done <= set(paths):
        fail(f"{target.name} has clips outside the place predictions")
    todo = [r for r in place if r["clip"] not in done]
    log = out / f"run_events_{args.type_source}.txt"

    def event(msg):
        line = f"{now()} {msg}"
        print(line, flush=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    event(f"START/RESUME {args.type_source} ({args.data}): {len(done)} clips done, {len(todo)} to do; "
          f"run_cascade.py sha256 {sha256(Path(__file__))}; PLAN.txt sha256 {REAL_PLAN_SHA}")
    if not todo:
        event("nothing to do")
        return
    new = not target.exists()
    with open(target, "a", newline="", encoding="utf-8") as fcsv:
        w = csv.DictWriter(fcsv, fieldnames=TYPE_COLUMNS)
        if new:
            w.writeheader()
        step = type_motion if args.type_source == "motion_v1" else type_vlm
        step(args, out, todo, info, vz, w, fcsv, event)


def put(w, fcsv, row):
    w.writerow(row)
    fcsv.flush()
    os.fsync(fcsv.fileno())


def type_motion(args, out, todo, info, vz, w, fcsv, event):
    os.environ["YOLO_OFFLINE"] = "1"
    os.environ["YOLO_AUTOINSTALL"] = "False"
    import type_motion_oracle as O
    import type_motion_track as MT
    import type_motion_score as MS
    import torch
    import ultralytics
    from ultralytics import YOLO
    O.check_plan()  # results/type_motion/PLAN.txt and bytetrack_paper.yaml unchanged
    if O.sha(MT.WEIGHTS) != MT.WEIGHTS_SHA:
        fail(f"{MT.WEIGHTS} missing or sha256 differs from results/type_motion/PLAN.txt")
    if not torch.cuda.is_available():
        fail("CUDA is not available")
    device = "cuda:0"
    event(f"motion v1: torch {torch.__version__}, ultralytics {ultralytics.__version__}, GPU "
          f"{torch.cuda.get_device_name(0)}; power {MT.wait_for_mains('start')}")
    model = YOLO(str(MT.WEIGHTS))
    t0 = time.time()
    with open(out / "tracks_motion_v1.jsonl", "a", encoding="utf-8") as ft:
        for k, r in enumerate(todo):
            if k > 0 and k % MT.POWER_EVERY == 0:
                MT.wait_for_mains(f"after {k} clips this session")
            c, ci = r["clip"], info[r["clip"]]
            fps, W, H, nf = ci["fps"], int(ci["width"]), int(ci["height"]), int(ci["no_frames"])
            f0, f1 = int(r["frame_first"]), int(r["frame_last"])
            # the window as type_motion_track.window(): frames ceil(win_start_s x fps) .. floor(win_end_s x fps)
            g0 = max(0, math.ceil(float(r["win_start_s"]) * fps - 1e-9))
            g1 = min(nf - 1, math.floor(float(r["win_end_s"]) * fps + 1e-9))
            if (g0, g1) != (f0, f1):
                fail(f"{c}: window frames {g0}..{g1} differ from the place step's {f0}..{f1}")
            fh = int(round(float(r["t_hat"]) * fps))
            t1 = time.time()
            try:
                frames, (Wd, Hd), drule = motion_decode(MT, ci["video"], f0, f1, W, H)
            except (SystemExit, RuntimeError) as e:
                frames, (Wd, Hd), drule = [], (W, H), f"frames error: {e}"
            t2 = time.time()
            last = f0 + len(frames) - 1
            fhc = min(max(fh, f0), last) if frames else fh
            imgsz = MT.imgsz_for(Wd, Hd)
            tracks, ndf = MT.track_clip(model, frames, f0, imgsz, device) if frames else ({}, 0)
            t3 = time.time()
            tr, sel = MS.select({"f_hat": fhc, "tracks": tracks}, {"bbox": r["bbox"], "valid": r["valid"]}, Wd, Hd)
            cl = classify_fps(O, tr, fhc, fps)
            if not tr:
                cl["failure"] = "no track at contact"  # results/type_motion/PLAN.txt name for Part B
            typ = cl.pop("type")
            ft.write(json.dumps({"clip": c, "seed": args.seed, "f_start": f0, "f_end": last, "f_hat": fhc,
                                 "f_hat_unclipped": fh, "width": Wd, "height": Hd, "imgsz": imgsz,
                                 "n_frames": len(frames), "tracks": tracks}) + "\n")
            ft.flush()
            os.fsync(ft.fileno())
            detail = {"case": cl["case"], "failure": cl["failure"], "n_vehicles": cl["n_vehicles"], "theta": cl["theta"],
                      "phi": cl["phi"], "abs_cos": cl["abs_cos"], "motions": cl["motions"], **sel, "f_hat": fhc,
                      "f_hat_clipped": fhc != fh, "min_frames": min_frames_for(fps), "imgsz": imgsz,
                      "n_frames": len(frames), "n_tracks": len(tracks), "n_frames_with_tracks": ndf,
                      "decode_s": round(t2 - t1, 3), "track_s": round(t3 - t2, 3)}
            put(w, fcsv, {"clip": c, "seed": args.seed, "type": typ, "type_source": "motion_v1",
                          "fallback": cl["case"] == "failure", "fallback_reason": cl["failure"], "frames_rule": drule,
                          "frames_repeated": 0, "decoded_size": f"{Wd}x{Hd}", "prep_s": round(t2 - t1, 3),
                          "model_s": round(t3 - t2, 3), "finished_utc": now(), "detail": json.dumps(detail)})
            n = k + 1
            if n == 20 or n % 25 == 0 or n == len(todo):
                el = time.time() - t0
                event(f"motion_v1 {n}/{len(todo)} this session in {el / 60:.1f} min ({el / n:.2f} s/clip)")
    event(f"FINISHED motion_v1: {len(todo)} clips this session; power {MT.power()[1]}")


def type_vlm(args, out, todo, info, vz, w, fcsv, event):
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import AutoProcessor
    import type_vlm8b as T
    import type_vlm8b_stage1b as B
    import type_vlm8b_stage4a_run as A
    import type_vlm8b_stage4b_run as K4
    import type_vlm8b_stage4b_amend4 as M4
    import vlm_smoke_test as smoke
    M4.check()  # PLAN.txt, PROMPT.txt, amendments 1-4, STAGE4_PLAN.txt, PROMPT_COT.txt unchanged
    A.check4()
    cal = args.type_source == "vlm8b_calibrated"
    R3 = M4.patch_loader()  # AMENDMENT_1 + AMENDMENT_2 step 2 + AMENDMENT_3 + AMENDMENT_4 loading
    proc = AutoProcessor.from_pretrained(T.REPO_ID, revision=T.REV)
    if cal:
        if sha256(STAGE3_Q) != STAGE3_Q_SHA:
            fail(f"{STAGE3_Q} changed")
        Q = json.loads(STAGE3_Q.read_text(encoding="utf-8"))
        if Q["types"] != T.TYPES:
            fail("stage3_q.json type order differs from TYPES")
        log_q = np.log(np.asarray(Q["q"], float))  # fixed from the synthetic stage 3 (no real information)
        pre, cand = R3.candidates(proc.tokenizer)
        text = T.prompt_text(A.SCENE)
    else:
        ctx = K4.setup_b(proc)
    sess = {"power_start": R3.wait_for_mains(vz, "start")}
    model = R3.load_model(sess)
    event(f"{args.type_source}: model loaded ({sess.get('load_s', 0):.1f} s; GPU after the CPU modules "
          f"{sess.get('mem_after_cpu_modules_alloc_gb', 0):.2f} GB); power {sess['power_start']}")
    jl = out / f"{TYPE_FILES[args.type_source][:-4]}.jsonl"
    t0 = time.time()
    with open(jl, "a", encoding="utf-8") as fj:
        for k, r in enumerate(todo):
            if k > 0 and k % 50 == 0:
                R3.wait_for_mains(vz, f"after {k} clips this session")
            c, ci = r["clip"], info[r["clip"]]
            man = {"frame_indices": r["frame_indices"]}
            meta = {"width": ci["width"], "height": ci["height"], "no_frames": ci["no_frames"], "duration": ci["duration"]}
            e1 = {"bbox": r["bbox"], "valid": r["valid"]}
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t1 = time.time()
            try:
                frames, idx, fps, clip, cinfo, rule, nrep, dsize = vlm_prepare(vz, T, B, c, ci, man, meta, e1, 448)
            except (SystemExit, RuntimeError) as e:
                put(w, fcsv, {"clip": c, "seed": args.seed, "type": FALLBACK_TYPE, "type_source": args.type_source,
                              "fallback": True, "fallback_reason": "frames error", "frames_rule": f"frames error: {e}",
                              "frames_repeated": 0, "decoded_size": "", "finished_utc": now(), "detail": "{}"})
                fj.write(json.dumps({"clip": c, "seed": args.seed, "frames_error": str(e)}) + "\n")
                continue
            prep = time.time() - t1
            text_in = text if cal else ctx["text"]
            inputs, _, _ = smoke.build_inputs(proc, frames, idx, fps, clip, prompt_text_in=text_in)
            x = A.to_cuda(inputs)
            n_in = int(x["input_ids"].shape[1])
            if cal:  # stage 3: one prefill + the 5 answer strings (type_vlm8b_stage3_run.score_clip), then q
                (scores, tok_lp, prefix_lp), ms = R3.timed_score(model, x, pre, cand)
                sv = np.array([scores[t] for t in T.TYPES], float)
                m = sv.max()
                logp = sv - (m + np.log(np.exp(sv - m).sum()))  # as type_vlm8b_stage4_score.calib
                typ = T.TYPES[int(np.argmax(logp - log_q))]
                rec = {"scores": sv.tolist(), "p": np.exp(logp).tolist(), "argmax_type": T.TYPES[int(np.argmax(logp))],
                       "calibrated_type": typ, "token_logprobs": tok_lp, "prefix_token_logprobs": prefix_lp}
                fb, why = False, ""
            else:  # stage 4b: greedy generate, max_new_tokens 384 (type_vlm8b_stage4b_run.process_b)
                model.model.rope_deltas = None
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                with torch.no_grad():
                    o = model.generate(**x, max_new_tokens=K4.MAX_NEW_COT, do_sample=False, use_cache=True,
                                       temperature=None, top_p=None, top_k=None)
                torch.cuda.synchronize()
                ms = time.perf_counter() - t2
                ids = o[0, n_in:].tolist()
                raw = proc.batch_decode(o[:, n_in:].cpu(), skip_special_tokens=True)[0]
                parsed, why, js = K4.parse_last(raw)
                final = T.apply_rule(parsed, A.SCENE) if parsed is not None else None
                typ, fb = (final, False) if final is not None else (FALLBACK_TYPE, True)
                rec = {"answer": raw, "parsed_type": parsed, "final_type": final, "parse_reason": why, "last_json": js,
                       "new_tokens": len(ids), "stopped_at_eos": ctx["eos"] in ids,
                       "hit_token_limit": len(ids) >= K4.MAX_NEW_COT and ctx["eos"] not in ids}
                del o
            del x
            rec.update(clip=c, seed=args.seed, input_tokens=n_in, crop_side=cinfo["side"], crop_left=cinfo["left"],
                       crop_top=cinfo["top"], crop_centre_source=cinfo["centre_source"],
                       peak_alloc_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
            fj.write(json.dumps(rec) + "\n")
            fj.flush()
            put(w, fcsv, {"clip": c, "seed": args.seed, "type": typ, "type_source": args.type_source, "fallback": fb,
                          "fallback_reason": "CoT answer invalid: " + why if fb else "", "frames_rule": rule,
                          "frames_repeated": nrep, "decoded_size": f"{dsize[0]}x{dsize[1]}", "prep_s": round(prep, 3),
                          "model_s": round(ms, 3), "finished_utc": now(),
                          "detail": json.dumps({"input_tokens": n_in, "peak_alloc_gb": rec["peak_alloc_gb"],
                                                "crop_side": cinfo["side"]})})
            n = k + 1
            if n == 20 or n % 25 == 0 or n == len(todo):
                el = time.time() - t0
                event(f"{args.type_source} {n}/{len(todo)} this session in {el / 60:.1f} min ({el / n:.2f} s/clip); "
                      f"last peak {rec['peak_alloc_gb']:.2f} GB")
    event(f"FINISHED {args.type_source}: {len(todo)} clips this session; power {vz.power()[1]}")


# ------------------------------------------------------------------ dry-run comparison

def compare():
    sys.path.insert(0, str(REPO_ROOT))
    import build_qlora_data as bq

    out_json = DRY / "compare.json"
    if out_json.exists():
        fail(f"{out_json} exists; refusing to overwrite")
    lst = rcsv(DRY_LIST_CSV)
    pred = {r["clip"]: r for r in rcsv(DRY / "predictions.csv") if int(r["seed"]) == DRY_SEED}
    val = {r["rgb_path"]: r for r in rcsv(QT / "val_epoch1.csv")}
    raw_saved = {json.loads(x)["clip"]: json.loads(x)["output"]
                 for x in (QT / "val_epoch1_raw.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()}
    cfg = json.loads(SCORER_CONFIG.read_text(encoding="utf-8"))
    sx, sy = cfg["sigma_x"] * cfg["spatial_k"], cfg["sigma_y"] * cfg["spatial_k"]
    if len(pred) != len(lst):
        fail(f"predictions has {len(pred)} seed-{DRY_SEED} rows, list has {len(lst)}")
    F, A = [], []
    for L in lst:
        c = L["rgb_path"]
        p, v = pred[c], val[c]
        fi_r, fr_r = bq.read_npz(Path(p["frames_file"]))
        fi_c, fr_c = bq.read_npz(REPO_ROOT / L["frames_path"])
        with np.load(p["frames_file"]) as zr, np.load(REPO_ROOT / L["frames_path"]) as zc:
            bytes_equal = bool(np.array_equal(zr["data"], zc["data"]) and np.array_equal(zr["offsets"], zc["offsets"]))
        d = np.abs(fr_r.astype(np.int16) - fr_c.astype(np.int16))
        F.append({"clip": c, "t_hat_equal_manifest_centre": abs(float(p["t_hat"]) - float(L["manifest_centre_s"])) < 1e-9,
                  "indices_equal": fi_r == fi_c == json.loads(L["manifest_frame_indices"]),
                  "jpeg_bytes_equal": bytes_equal, "max_abs": int(d.max()), "mean_abs": float(d.mean())})
        A.append({"clip": c, "type_true": v["type"], "cx": float(v["center_x"]), "cy": float(v["center_y"]),
                  "raw_equal": p["raw_answer"] == raw_saved[c], "runner_type": p["type"], "saved_type": v["pred_type"],
                  "runner_xy": (float(p["x"]), float(p["y"])), "saved_xy": (float(v["x"]), float(v["y"])),
                  "runner_bbox": p["bbox"], "saved_bbox": v["bbox"], "runner_raw": p["raw_answer"], "saved_raw": raw_saved[c],
                  "runner_valid": p["valid"], "saved_valid": v["valid"]})

    def acc_s(key_type, key_xy):
        acc = float(np.mean([a[key_type] == a["type_true"] for a in A]))
        s = float(np.mean([np.exp(-((a[key_xy][0] - a["cx"]) ** 2 / (2 * sx ** 2) + (a[key_xy][1] - a["cy"]) ** 2 / (2 * sy ** 2)))
                           for a in A]))
        return acc, s

    ar, sr = acc_s("runner_type", "runner_xy")
    asv, ssv = acc_s("saved_type", "saved_xy")
    diffs = [a for a in A if a["runner_type"] != a["saved_type"] or a["runner_bbox"] != a["saved_bbox"]]
    res = {"n": len(A),
           "frames": {"all_indices_equal": all(f["indices_equal"] for f in F),
                      "all_t_hat_equal_manifest_centre": all(f["t_hat_equal_manifest_centre"] for f in F),
                      "all_jpeg_bytes_equal": all(f["jpeg_bytes_equal"] for f in F),
                      "max_abs_over_all": max(f["max_abs"] for f in F), "mean_abs_over_all": float(np.mean([f["mean_abs"] for f in F]))},
           "answers": {"raw_identical": sum(a["raw_equal"] for a in A),
                       "type_or_box_differs": [{k: a[k] for k in ("clip", "type_true", "runner_type", "saved_type",
                                                                  "runner_bbox", "saved_bbox", "runner_raw", "saved_raw")}
                                               for a in diffs]},
           "metrics": {"runner": {"type_accuracy": ar, "S": sr}, "saved_epoch1": {"type_accuracy": asv, "S": ssv},
                       "abs_diff": {"type_accuracy": abs(ar - asv), "S": abs(sr - ssv)}}}
    res["PASS"] = bool(res["frames"]["all_indices_equal"] and res["frames"]["max_abs_over_all"] == 0
                       and res["metrics"]["abs_diff"]["type_accuracy"] <= 0.005 and res["metrics"]["abs_diff"]["S"] <= 0.005)
    out_json.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "answers"}, indent=1))
    print("raw identical", res["answers"]["raw_identical"], "/", res["n"], "; type or box differs:",
          len(res["answers"]["type_or_box_differs"]))


# ------------------------------------------------------------------ scoring (official scorer)

def score(args):
    """accs_scorer.score_all per seed: T from the Classifier t_hat, S and C from the runner; then mean over seeds."""
    if args.data == "real" and not APPROVED.is_file():
        fail(f"real scoring needs {APPROVED}; not found, nothing was read")
    import pandas as pd
    sys.path.insert(0, str(REPO_ROOT))
    import accs_scorer as acs

    out = Path(args.out).resolve()
    out_json = out / "score.json"
    if out_json.exists():
        fail(f"{out_json} exists; refusing to overwrite")
    pred = pd.read_csv(out / "predictions.csv")
    if (pred["status"] != "ok").any():
        fail(f"{int((pred['status'] != 'ok').sum())} windows have no answer (status not ok); the scorer needs one per clip")
    if args.data == "synthetic":
        gt = pd.read_csv(META_SYN, usecols=["rgb_path", "accident_time", "center_x", "center_y", "type"]).rename(
            columns={"rgb_path": "path"})
        gt = gt[gt["path"].map(norm).isin(set(pred["clip"]))].reset_index(drop=True)
    else:  # real: the frozen test set's labels, read only here and only with APPROVED.txt
        gt = pd.read_csv(REPO_ROOT / "real_test_set.csv")
        missing = [c for c in acs.GT_COLUMNS if c not in gt.columns]
        if missing:
            fail(f"real_test_set.csv lacks {missing}; the real scoring path must be decided")
        gt = gt[acs.GT_COLUMNS]
    cfg = json.loads(SCORER_CONFIG.read_text(encoding="utf-8"))
    res = {"sigma_x": cfg["sigma_x"], "sigma_y": cfg["sigma_y"], "per_seed": {}}
    for s, d in pred.groupby("seed"):
        pdf = pd.DataFrame({"path": d["clip"], "t_hat": d["t_hat"], "x_hat": d["x"], "y_hat": d["y"], "type_hat": d["type"]})
        r = acs.score_all(gt, pdf, cfg["sigma_x"], cfg["sigma_y"])
        res["per_seed"][str(int(s))] = r
    keys = ["T_sigma_0.5", "T_sigma_1", "T_sigma_2", "S", "C", "C_macro", "ACCS"]
    res["mean_over_seeds"] = {k: float(np.mean([r[k] for r in res["per_seed"].values()])) for k in keys}
    res["std_over_seeds"] = {k: float(np.std([r[k] for r in res["per_seed"].values()], ddof=1))
                             if len(res["per_seed"]) > 1 else None for k in keys}
    if args.data == "synthetic":  # the same 100 clips scored with the saved epoch-1 answers (reference)
        val = pd.read_csv(QT / "val_epoch1.csv")
        d0 = pred[pred["seed"] == sorted(pred["seed"].unique())[0]]
        v = val.set_index("rgb_path").loc[d0["clip"]]
        pdf = pd.DataFrame({"path": d0["clip"].values, "t_hat": d0["t_hat"].values, "x_hat": v["x"].values,
                            "y_hat": v["y"].values, "type_hat": v["pred_type"].values})
        res["saved_epoch1_same_clips_same_T"] = acs.score_all(gt, pdf, cfg["sigma_x"], cfg["sigma_y"])
    out_json.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, indent=1, default=str))


# ------------------------------------------------------------------ scoring of the type rows (PLAN.txt sections 4-5)

def row_metrics(acs, Ti, Si, yh, ys, ix):
    """T@0.5/1/2, S, C, ACCS (T@1), macro over the true types present, on the clips ix (with repeats)."""
    T = {s: float(Ti[s][ix].mean()) for s in acs.SIGMAS_T}
    S = float(Si[ix].mean())
    ok = yh[ix] == ys[ix]
    C = float(ok.mean())
    rec = [float(ok[ys[ix] == t].mean()) for t in TYPES5 if (ys[ix] == t).any()]
    return {**{f"T_sigma_{s:g}": T[s] for s in acs.SIGMAS_T}, "S": S, "C": C,
            "ACCS": acs.accs(T[acs.ACCS_SIGMA_T], S, C), "C_macro": float(np.mean(rec))}


def score_rows(args):
    if args.data == "real" and not APPROVED.is_file():  # first statement: no label is read before this
        fail(f"real scoring needs {APPROVED}; not found, nothing was read")
    check_real_plan()
    import pandas as pd
    sys.path.insert(0, str(REPO_ROOT))
    import accs_scorer as acs
    out = Path(args.out).resolve()
    sj, rep = out / "score.json", out / "report.txt"
    for p in (sj, rep):
        if p.exists():
            fail(f"{p} exists; refusing to overwrite")
    place = pd.read_csv(out / "predictions.csv")
    place = place[place["seed"] == args.seed].reset_index(drop=True)
    place["key"] = place["clip"].map(name_key)
    if place["key"].duplicated().any():
        fail("duplicated clips in the place predictions")
    srcs = [s for s in TYPE_FILES if (out / TYPE_FILES[s]).exists()]
    if args.data == "real" and srcs != list(TYPE_FILES):
        fail(f"the real report needs all three type rows; found {srcs}")
    if not srcs:
        fail("no type file found")
    rows = {}
    for s in srcs:
        d = pd.read_csv(out / TYPE_FILES[s])
        d = d[d["seed"] == args.seed]
        if d["clip"].duplicated().any() or set(d["clip"]) != set(place["clip"]):
            fail(f"{TYPE_FILES[s]} must hold each of the {len(place)} place clips once")
        rows[s] = d.set_index("clip").loc[place["clip"]].reset_index()
    # ground truth: labels are read only here
    if args.data == "synthetic":
        g = pd.read_csv(META_SYN, usecols=["rgb_path", "accident_time", "center_x", "center_y", "type", "weather"])
        g["path"] = g["rgb_path"]
        g["day_night"] = np.where(g["weather"] == "night", "night", "day")
    else:
        head = list(pd.read_csv(TEST_SET, nrows=0).columns)
        g = pd.read_csv(TEST_SET, usecols=acs.GT_COLUMNS + (["day_time"] if "day_time" in head else []))
        g["day_night"] = g["day_time"].astype(str) if "day_time" in g.columns else "not available"
    g["key"] = g["path"].map(lambda p: name_key(str(p)))
    g = g[g["key"].isin(set(place["key"]))] if args.data == "synthetic" else g
    if g["key"].duplicated().any() or set(g["key"]) != set(place["key"]):
        fail("the ground-truth clips and the place predictions differ")
    G = g.set_index("key").loc[place["key"]].reset_index()
    gt = pd.DataFrame({"path": place["key"], "accident_time": G["accident_time"], "center_x": G["center_x"],
                       "center_y": G["center_y"], "type": G["type"]})
    cfg = json.loads(SCORER_CONFIG.read_text(encoding="utf-8"))
    sx, sy = cfg["sigma_x"], cfg["sigma_y"]
    t_hat, xy = place["t_hat"].to_numpy(float), place[["x", "y"]].to_numpy(float)
    Ti = {s: acs.temporal_per_clip(t_hat, gt["accident_time"], s) for s in acs.SIGMAS_T}
    Si = acs.spatial_per_clip(xy, gt[["center_x", "center_y"]].to_numpy(float), sx * acs.SPATIAL_K, sy * acs.SPATIAL_K)
    ys = gt["type"].to_numpy(object)
    n = len(gt)
    draws = np.random.default_rng(BOOT_SEED).integers(0, n, size=(BOOT_N, n))  # the same draws for every row
    groups = {"by_true_type": G["type"].to_numpy(object), "by_day_night": G["day_night"].to_numpy(object),
              "by_frames_rule": np.where(place["frames_rule"].astype(str).str.startswith("stretched"), "stretched",
                                         np.where(place["frames_rule"].astype(str) == "frames error", "frames error",
                                                  "training path (16:9)"))}
    res = {"data": args.data, "n": n, "seed": args.seed, "plan_sha256": REAL_PLAN_SHA, "sigma_x": sx, "sigma_y": sy,
           "bootstrap": f"{BOOT_N} clip resamples, numpy default_rng({BOOT_SEED}), the same draws for every row",
           "rows": {}, "fallbacks": {}}
    for s in srcs:
        yh = rows[s]["type"].to_numpy(object)
        pdf = pd.DataFrame({"path": place["key"], "t_hat": t_hat, "x_hat": xy[:, 0], "y_hat": xy[:, 1], "type_hat": yh})
        off = acs.score_all(gt, pdf, sx, sy)  # the official scorer
        allix = np.arange(n)
        mine = row_metrics(acs, Ti, Si, yh, ys, allix)
        for k in ("T_sigma_0.5", "T_sigma_1", "T_sigma_2", "S", "C", "ACCS", "C_macro"):
            if abs(off[k] - mine[k]) > 1e-12:
                fail(f"{s}: {k} differs between accs_scorer.score_all and the per-clip arrays")
        B = [row_metrics(acs, Ti, Si, yh, ys, ix) for ix in draws]
        ci = {k: [float(np.percentile([b[k] for b in B], 2.5)), float(np.percentile([b[k] for b in B], 97.5))]
              for k in mine}
        cm = [[int(((ys == t) & (yh == p)).sum()) for p in TYPES5] for t in TYPES5]
        sub = {}
        for gname, gv in groups.items():
            sub[gname] = {}
            for val in sorted(set(gv)):
                ix = np.flatnonzero(gv == val)
                sub[gname][str(val)] = {"n": int(len(ix)), **row_metrics(acs, Ti, Si, yh, ys, ix)}
        fb = rows[s][rows[s]["fallback"].astype(str).str.lower() == "true"]
        res["rows"][s] = {**{k: off[k] for k in ("N", "T_sigma_0.5", "T_sigma_1", "T_sigma_2", "S", "C", "C_macro", "ACCS")},
                          "ci95": ci, "recall": off["C_per_class"], "confusion_rows_true_cols_pred": cm,
                          "answer_distribution": {t: int((yh == t).sum()) for t in TYPES5}, "groups": sub,
                          "type_fallbacks": int(len(fb)),
                          "type_fallbacks_by_reason": fb["fallback_reason"].astype(str).value_counts().to_dict()}
    res["fallbacks"] = {"time_midpoint": int((place["t_source"].astype(str) != "classifier").sum()),
                        "place_invalid_answer_frame_centre": int((place["valid"].astype(str) != "True").sum()),
                        "place_frames_error": int((place["frames_rule"].astype(str) == "frames error").sum()),
                        "frames_rule": place["frames_rule"].astype(str).value_counts().to_dict(),
                        "frames_repeated_clips": int((place["frames_repeated"].fillna(0).astype(int) > 0).sum())}
    if args.data == "real":  # Classifier seeds 1 and 2 on the same clips (information; no new model run)
        res["classifier_other_seeds_T"] = {}
        for sd in (1, 2):
            pr = pd.read_csv(REAL_SEED_PRED[sd], usecols=["rgb_path", "t_hat"])
            pr["key"] = pr["rgb_path"].map(lambda p: name_key(str(p)))
            th = pr.set_index("key").loc[place["key"], "t_hat"].to_numpy(float)
            res["classifier_other_seeds_T"][f"seed{sd}"] = {f"T_sigma_{s:g}": acs.temporal(th, gt["accident_time"], s)
                                                            for s in acs.SIGMAS_T}
        res["classifier_all_2027_quoted_from"] = str(STAGE_C2_REPORT.relative_to(REPO_ROOT))
    sj.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    rep.write_text(rows_report(res, srcs), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(rep.read_text(encoding="utf-8"))


def rows_report(res, srcs):
    f = lambda v: f"{v:.4f}"
    ci = lambda r, k: f"[{r['ci95'][k][0]:.4f}, {r['ci95'][k][1]:.4f}]"
    L = [f"REAL CASCADE REPORT ({res['data']}; {res['n']} clips; Classifier seed {res['seed']}) - {now()}",
         f"Plan results/real_cascade/PLAN.txt sha256 {res['plan_sha256']}. One run; no re-run or tuning after the "
         "results. PRIMARY type row: motion_v1; vlm8b_calibrated and vlm8b_cot are secondary rows (never used to choose).",
         f"Metrics: accs_scorer.score_all (T at sigma 0.5 / 1 / 2 s; S with sigma_x {res['sigma_x']:.6f}, sigma_y "
         f"{res['sigma_y']:.6f}; C = top-1 accuracy; ACCS = 3 / (1/T@1 + 1/S + 1/C)); 95% intervals: {res['bootstrap']}.",
         "", "1. ROWS (value [95% interval])"]
    for s in srcs:
        r = res["rows"][s]
        L += [f"  {s}{' (PRIMARY)' if s == 'motion_v1' else ''}: n {r['N']}",
              f"    T@0.5 {f(r['T_sigma_0.5'])} {ci(r, 'T_sigma_0.5')}; T@1 {f(r['T_sigma_1'])} {ci(r, 'T_sigma_1')}; "
              f"T@2 {f(r['T_sigma_2'])} {ci(r, 'T_sigma_2')}",
              f"    S {f(r['S'])} {ci(r, 'S')}; C {f(r['C'])} {ci(r, 'C')}; ACCS {f(r['ACCS'])} {ci(r, 'ACCS')}",
              f"    secondary: macro {f(r['C_macro'])} {ci(r, 'C_macro')}; recall " + "; ".join(
                  f"{t} {'n/a' if v is None else f(v)}" for t, v in r["recall"].items()),
              "    answer distribution: " + ", ".join(f"{t} {v}" for t, v in r["answer_distribution"].items()),
              f"    type fallbacks (rear-end): {r['type_fallbacks']} {r['type_fallbacks_by_reason']}",
              "    confusion (rows true, columns predicted; " + " / ".join(TYPES5) + "):"]
        for t, row in zip(TYPES5, r["confusion_rows_true_cols_pred"]):
            if sum(row):
                L.append(f"      {t:<10}" + "".join(f"{v:>8}" for v in row) + f"   n {sum(row)}")
    for gname in ("by_true_type", "by_day_night", "by_frames_rule"):
        L += ["", f"2. {gname.upper().replace('_', ' ')} (n; T@1, S, C, ACCS)" + (
            " - DESCRIPTIVE split (PLAN.txt section 3)" if gname == "by_frames_rule" else "")]
        for s in srcs:
            for val, m in res["rows"][s]["groups"][gname].items():
                L.append(f"  {s:<17} {val:<22} n {m['n']:>4}; T@1 {f(m['T_sigma_1'])}, S {f(m['S'])}, C {f(m['C'])}, "
                         f"ACCS {f(m['ACCS'])}")
    fb = res["fallbacks"]
    L += ["", "3. FALLBACKS AND FRAME RULES",
          f"  time: midpoint (no Classifier window) {fb['time_midpoint']}",
          f"  place: invalid QLoRA answer -> frame centre {fb['place_invalid_answer_frame_centre']}; frames error "
          f"{fb['place_frames_error']}; frame rules {fb['frames_rule']}; clips with frames past the end repeated "
          f"{fb['frames_repeated_clips']}"]
    if "classifier_other_seeds_T" in res:
        L += ["", "4. CLASSIFIER (time) FOR INFORMATION",
              "  seeds 1 and 2 on the same clips: " + "; ".join(
                  f"{k}: T@0.5 {f(v['T_sigma_0.5'])}, T@1 {f(v['T_sigma_1'])}, T@2 {f(v['T_sigma_2'])}"
                  for k, v in res["classifier_other_seeds_T"].items()),
              f"  all 2,027 clips (scored 2026-11-15, unchanged): {res['classifier_all_2027_quoted_from']}"]
        if STAGE_C2_REPORT.is_file():
            txt = STAGE_C2_REPORT.read_text(encoding="utf-8").splitlines()
            for head in ("[all 2027]", "[frozen 400]"):
                i = next((j for j, x in enumerate(txt) if x.startswith(head)), None)
                if i is not None:
                    L += ["    " + x for x in txt[i:i + 7]]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ report

def report():
    out = DRY / "report.txt"
    if out.exists():
        fail(f"{out} exists; refusing to overwrite")
    C = json.loads((DRY / "compare.json").read_text(encoding="utf-8"))
    S = json.loads((DRY / "score.json").read_text(encoding="utf-8"))
    P = rcsv(DRY / "predictions.csv")
    ev = (DRY / "run_events.txt").read_text(encoding="utf-8").strip().splitlines()
    gpu = np.array([float(r["gpu_s"]) for r in P])
    prep = np.array([float(r["prep_s"]) for r in P])
    load_line = next((x for x in ev if "model loaded" in x), "")
    start = datetime.fromisoformat(ev[0].split(" ")[0]) if ev else None
    loaded = datetime.fromisoformat(load_line.split(" ")[0]) if load_line else None
    load_s = (loaded - start).total_seconds() if start and loaded else float("nan")
    n_real = 400 * 3
    vm = json.loads((QT / "val_epoch1_metrics.json").read_text(encoding="utf-8"))
    fold_share = {r["fold"]: float(r["share_inside"]) for r in rcsv(QT / "inside_outside" / "5_share_inside_by_fold.csv")}
    est = n_real * (gpu.mean() + prep.mean())
    L = [f"CASCADE DRY RUN (synthetic only; no real clip, real label or real metadata file opened) - report {now()}",
         "", "1. RUNNER", "  run_cascade.py; RUN_INFO.txt:"]
    L += ["    " + x for x in (DRY / "RUN_INFO.txt").read_text(encoding="utf-8").strip().splitlines()]
    L += [f"  power: {ev[0]}", f"         {ev[-1]}",
          f"  real mode refusal test: see run_log_real_refusal.txt",
          "", "2. DRY RUN vs THE SAVED EPOCH-1 VALIDATION (same 100 fold-1 window-A windows; LIST.txt)",
          f"  frames: frame indices equal to the manifest for all windows {C['frames']['all_indices_equal']}; t_hat equal "
          f"to the manifest window-A centre {C['frames']['all_t_hat_equal_manifest_centre']}; JPEG bytes identical to the "
          f"cache {C['frames']['all_jpeg_bytes_equal']}; decoded pixel difference vs the cache: max "
          f"{C['frames']['max_abs_over_all']}, mean {C['frames']['mean_abs_over_all']:.4f}",
          f"  answers: raw answer identical {C['answers']['raw_identical']}/{C['n']}; windows whose type or box differs: "
          f"{len(C['answers']['type_or_box_differs'])}"]
    for d in C["answers"]["type_or_box_differs"]:
        L.append(f"    {stem(d['clip'])} (true {d['type_true']}): runner {d['runner_type']} {d['runner_bbox']} | saved "
                 f"{d['saved_type']} {d['saved_bbox']}")
    m = C["metrics"]
    L += [f"  metrics on these {C['n']}: runner type accuracy {m['runner']['type_accuracy']:.4f}, S {m['runner']['S']:.4f}; "
          f"saved epoch-1 type accuracy {m['saved_epoch1']['type_accuracy']:.4f}, S {m['saved_epoch1']['S']:.4f}; "
          f"|difference| {m['abs_diff']['type_accuracy']:.4f} and {m['abs_diff']['S']:.4f} (tolerance 0.005)",
          f"  VERDICT: {'PASS' if C['PASS'] else 'FAIL'} (frames identical and both metrics within 0.005)",
          "", "3. OFFICIAL SCORER (accs_scorer.score_all; T from the Classifier t_hat, S and C from the runner; sigma_x "
          f"{S['sigma_x']:.6f}, sigma_y {S['sigma_y']:.6f} from scorer_config.json; ACCS at sigma_t 1 s)"]
    for s, r in S["per_seed"].items():
        L.append(f"  seed {s}: N {r['N']}; T@0.5 {r['T_sigma_0.5']:.4f}, T@1 {r['T_sigma_1']:.4f}, T@2 "
                 f"{r['T_sigma_2']:.4f}; S {r['S']:.4f}; C {r['C']:.4f} (macro {r['C_macro']:.4f}); ACCS {r['ACCS']:.4f}")
    mo = S["mean_over_seeds"]
    L.append(f"  mean over seeds ({len(S['per_seed'])} seed(s)): T@1 {mo['T_sigma_1']:.4f}, S {mo['S']:.4f}, C {mo['C']:.4f}, "
             f"ACCS {mo['ACCS']:.4f}")
    if "saved_epoch1_same_clips_same_T" in S:
        r = S["saved_epoch1_same_clips_same_T"]
        L.append(f"  reference, saved epoch-1 answers on the same clips with the same T: S {r['S']:.4f}, C {r['C']:.4f}, "
                 f"ACCS {r['ACCS']:.4f}")
    L += ["", "4. TIME",
          f"  generate (GPU) per window: mean {gpu.mean():.2f} s, median {np.median(gpu):.2f} s, max {gpu.max():.2f} s "
          f"(n {len(gpu)}); frame building (decode + resize + JPEG, CPU) per window: mean {prep.mean():.2f} s, max "
          f"{prep.max():.2f} s; model load {load_s:.0f} s",
          f"  estimate for 400 clips x 3 seeds = {n_real} windows: {n_real} x ({gpu.mean():.2f} + {prep.mean():.2f}) s = "
          f"{est / 3600:.2f} h, plus the model load. In the real run each clip is decoded once for its 3 windows, so "
          "the frame-building share can be smaller; but vz.decode reads from the start of the clip to the last frame "
          "needed, so its cost grows with t_hat and with the real clips' length and resolution, which this synthetic "
          "dry run does not measure.",
          "", "5. STILL UNDECIDED",
          f"  - type source: only 'qlora' exists (epoch-1 type accuracy {vm['type_accuracy']:.4f} on fold 1 window A, "
          f"below the majority-type baseline {vm['majority_accuracy']:.4f}); a separate type model would be added in "
          "type_from_source() (--type-source).",
          f"  - window: window A = t_hat +- 2 s, 16 frames; t* lies outside it for {1 - fold_share['all']:.4f} of all "
          f"synthetic window-A windows (fold 1: {1 - fold_share['1']:.4f}), where S drops (results/qlora_train/"
          "inside_outside/report.txt). Whether to keep, widen or move it is open.",
          "  - real clips whose decoded size is not 452 x 254 (aspect other than 16:9): build_qlora_data.model_frames "
          "refuses them; the runner records 'ERROR frames' and no answer, and the scorer refuses to score. A rule is "
          "needed before the real run (the QLoRA model saw only 448 x 256 frames).",
          "  - real files that end before metadata no_frames (decision 2026-11-15): a window reaching past the last "
          "decodable frame makes vz.decode refuse; same handling as above, rule needed.",
          "  - the real Classifier prediction files (columns, fallback rows, non-finite t_hat) were not opened here; the "
          "runner checks the given path and t_hat columns at start and refuses a missing clip or a non-finite t_hat.",
          "  - real scoring reads real_test_set.csv (only with APPROVED.txt) and needs the columns path, accident_time, "
          "center_x, center_y, type; not checked here (no real file opened).",
          "  - how the 3 seeds are reported (mean and SD over seeds, as for the Classifier) is implemented; confirm."]
    text = "\n".join(L) + "\n"
    out.write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for m in ("--make-dry-list", "--run", "--compare", "--score", "--report", "--make-synthetic-place", "--type",
              "--score-rows"):
        g.add_argument(m, action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="Classifier seed of the place rows used by --type/--score-rows")
    ap.add_argument("--subset", choices=("all", "stage1"), default="all")
    ap.add_argument("--data", choices=("synthetic", "real"))
    ap.add_argument("--clips")
    ap.add_argument("--pred", action="append", default=[], help="SEED=CSV (repeat per seed)")
    ap.add_argument("--path-col", default="rgb_path")
    ap.add_argument("--t-col", default="t_hat")
    ap.add_argument("--out")
    ap.add_argument("--frames-dir")
    ap.add_argument("--type-source", default="qlora")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.make_dry_list:
        make_dry_list()
    elif a.run:
        if a.data == "real" and not APPROVED.is_file():
            fail(f"real mode needs {APPROVED} (created by the user, never by this script); not found, nothing was read")
        if not (a.data and a.clips and a.pred and a.out and a.frames_dir):
            fail("--run needs --data, --clips, --pred, --out and --frames-dir")
        run(a)
    elif a.type or a.score_rows:
        if a.data == "real" and not APPROVED.is_file():
            fail(f"real mode needs {APPROVED} (created by the user, never by this script); not found, nothing was read")
        if not (a.data and a.out):
            fail("--type and --score-rows need --data and --out")
        type_step(a) if a.type else score_rows(a)
    elif a.make_synthetic_place:
        if not a.out:
            fail("--make-synthetic-place needs --out")
        make_synthetic_place(a)
    elif a.compare:
        compare()
    elif a.score:
        if a.data == "real" and not APPROVED.is_file():
            fail(f"real scoring needs {APPROVED}; not found, nothing was read")
        if not (a.data and a.out):
            fail("--score needs --data and --out")
        score(a)
    else:
        report()


if __name__ == "__main__":
    main()

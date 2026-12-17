"""Type model, option 4, VERSION 2, tracking: YOLO11x + ByteTrack on the 1,456 fold-0 and fold-2 window-A clips
(t-hat +/- 2 s, full resolution), exactly the v1 detector, tracker and code (type_motion_track.py functions, imported
unchanged), as results/type_motion_v2/PLAN.txt. SYNTHETIC ONLY. Saves all tracks (no type, no true type). Run with
.venv-ml.

  (none)      all 1,456 clips on the GPU, resumable: one JSON line per clip appended (flushed, fsynced) to
              results/type_motion_v2/tracks_f02.jsonl; clips already there are skipped; one line per session in
              track_sessions_f02.jsonl. After 20 clips (and every 100) the log gives seconds per clip and the expected
              end. Power checked at the start and every 50 clips (paused while on battery).
  --cputest   code test on the CPU: 3 fold-0 clips (numpy default_rng(0), rng.choice(770, 3, replace=False) over the
              fold-0 window-A clips sorted by rgb_path) -> track_cputest_f0.jsonl (refuses to overwrite).
"""
import argparse
import json
import os
import time
from datetime import datetime, timedelta, timezone

os.environ["YOLO_OFFLINE"] = "1"
os.environ["YOLO_AUTOINSTALL"] = "False"

import numpy as np

import type_motion_oracle as O
import type_motion_track as K
import type_motion_v2 as V

TRACKS = V.OUT / "tracks_f02.jsonl"
SESSIONS = V.OUT / "track_sessions_f02.jsonl"
CPUTEST = V.OUT / "track_cputest_f0.jsonl"


def clips():
    man = V.f02_clips()
    meta = {O.norm(r["rgb_path"]): r for r in O.rcsv(O.META_SYN)}
    return [(r["rgb_path"], r.to_dict(), meta[r["rgb_path"]]) for _, r in man.iterrows()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cputest", action="store_true")
    a = ap.parse_args()
    V.check_plan()
    if O.sha(K.WEIGHTS) != K.WEIGHTS_SHA:
        O.fail(f"{K.WEIGHTS} missing or sha256 differs")
    import torch
    import ultralytics
    from ultralytics import YOLO
    device = "cpu" if a.cputest else "cuda:0"
    if device.startswith("cuda") and not torch.cuda.is_available():
        O.fail("CUDA is not available")
    C = clips()
    if a.cputest:
        O.refuse(CPUTEST)
        f0 = [c for c in C if int(c[1]["fold"]) == 0]
        if len(f0) != 770:
            O.fail(f"expected 770 fold-0 clips, found {len(f0)}")
        pick = sorted(np.random.default_rng(0).choice(len(f0), size=3, replace=False).tolist())
        todo, target, done = [(j, f0[j]) for j in pick], CPUTEST, set()
    else:
        done = set()
        if TRACKS.is_file():
            for n, line in enumerate(TRACKS.read_text(encoding="utf-8").splitlines(), 1):
                if line.strip():
                    try:
                        p = json.loads(line)["rgb_path"]
                    except (ValueError, KeyError):
                        O.fail(f"{TRACKS.name} line {n} is not a valid record; fix by hand before resuming")
                    if p in done:
                        O.fail(f"{TRACKS.name}: {p} appears twice")
                    done.add(p)
        if not done <= {c[0] for c in C}:
            O.fail(f"{TRACKS.name} has clips outside the 1,456")
        todo, target = [(j, c) for j, c in enumerate(C) if c[0] not in done], TRACKS
    sess = {"start": O.now(), "mode": "cputest" if a.cputest else "full", "device": device, "done_before": len(done),
            "todo": len(todo), "v2_plan_sha256": V.PLAN_SHA, "v1_plan_sha256": O.PLAN_SHA,
            "tracker_yaml_sha256": O.TRACKER_SHA, "weights_sha256": K.WEIGHTS_SHA, "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
            "ultralytics": ultralytics.__version__, "conf": K.CONF, "nms_iou": K.NMS_IOU, "classes": K.CLASSES,
            "batch": K.BATCH}
    print(f"{O.now()} v2 tracks folds 0+2 ({sess['mode']}, {device}): {len(done)} clips already done, {len(todo)} to "
          f"do; torch {torch.__version__}, GPU {sess['gpu']}; ultralytics {ultralytics.__version__}", flush=True)
    if not todo:
        print("nothing to do", flush=True)
        return
    sess["power_start"] = K.wait_for_mains("start")
    model = YOLO(str(K.WEIGHTS))
    n, t0, paused = 0, time.time(), 0.0
    try:
        with open(target, "a", encoding="utf-8") as f:
            for k, (j, (p, man, meta)) in enumerate(todo):
                if k > 0 and k % K.POWER_EVERY == 0:
                    tp = time.time()
                    K.wait_for_mains(f"after {k} clips this session")
                    paused += time.time() - tp
                W, H = int(meta["width"]), int(meta["height"])
                fps, f0, f1, fh = K.window(man, meta)
                t1 = time.time()
                frames = K.decode(O.DATASET / p, f0, f1, W, H)
                t2 = time.time()
                imgsz = K.imgsz_for(W, H)
                tracks, ndf = K.track_clip(model, frames, f0, imgsz, device)
                t3 = time.time()
                row = {"rgb_path": p, "clip_index": j, "fold": int(man["fold"]), "fps": fps, "f_start": f0, "f_end": f1,
                       "f_hat": fh, "n_frames": len(frames), "width": W, "height": H, "imgsz": imgsz,
                       "n_tracks": len(tracks), "n_frames_with_tracks": ndf, "tracks": tracks,
                       "decode_s": round(t2 - t1, 3), "track_s": round(t3 - t2, 3), "device": device, "time": O.now()}
                f.write(json.dumps(row) + "\n")
                f.flush()
                os.fsync(f.fileno())
                n += 1
                if a.cputest:
                    print(f"{O.now()} fold-0 clip #{j} of 770: frames {f0}..{f1} ({len(frames)}), f-hat {fh}; "
                          f"{len(tracks)} tracks, {ndf} frames with tracks; decode {row['decode_s']:.1f} s, track "
                          f"{row['track_s']:.1f} s", flush=True)
                elif n == 20 or n % 100 == 0:
                    el = time.time() - t0 - paused
                    spc = el / n
                    end = datetime.now(timezone.utc) + timedelta(seconds=spc * (len(todo) - n))
                    print(f"{O.now()} {len(done) + n}/1456 done; this session {n} in {el / 60:.1f} min ({spc:.2f} s/clip); "
                          f"expected end of tracking {end.strftime('%Y-%m-%dT%H:%M:%SZ')}", flush=True)
    finally:
        sess.update(end=O.now(), done_this_session=n, seconds_this_session=round(time.time() - t0, 1),
                    power_end=K.power()[1])
        if not a.cputest:
            with open(SESSIONS, "a", encoding="utf-8") as fs:
                fs.write(json.dumps(sess, default=str) + "\n")
        print(f"{O.now()} session end: {n} clips this session into {target.name}; power {sess['power_end']}", flush=True)


if __name__ == "__main__":
    main()

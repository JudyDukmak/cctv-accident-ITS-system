"""Type model, option 4, PART B (detector): YOLO11x + ByteTrack on the 755 fold-1 window-A clips (t-hat +/- 2 s, full
resolution), settings copied from arXiv 2604.09819 Section 6, as results/type_motion/PLAN.txt (refuses to run if its
sha256 changed). SYNTHETIC ONLY. Saves the tracks only (no type, no true type); the rules and scoring are in
type_motion_score.py --part b. Run with .venv-ml.

  (none)       all 755 clips on the GPU, resumable: one JSON line per clip appended (flushed, fsynced) to
               results/type_motion/tracks.jsonl; clips already there are skipped; one line per session in
               track_sessions.jsonl. Power checked at the start and every 50 clips (paused while on battery).
  --cputest    code test on the CPU: 3 clips (numpy default_rng(0), rng.choice(755, 3, replace=False) over the clips
               sorted by rgb_path) -> results/type_motion/track_cputest.jsonl (refuses to overwrite); prints clip
               numbers, not names or types.
  --device D   override the device (default cuda:0; --cputest forces cpu).
Any error stops the run.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["YOLO_OFFLINE"] = "1"
os.environ["YOLO_AUTOINSTALL"] = "False"
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

import type_motion_oracle as O
import type_vlm8b as T

WEIGHTS = O.REPO / "models" / "yolo11x.pt"
WEIGHTS_SHA = "7bc158aa95c0ebfdd87f70f01653c1131b93e92522dbe15c228bcd742e773a24"
CONF, NMS_IOU = 0.15, 0.7
CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}  # COCO ids of yolo11x
BATCH = 8
POWER_EVERY, PAUSE_S = 50, 60
TRACKS = O.OUT / "tracks.jsonl"
SESSIONS = O.OUT / "track_sessions.jsonl"
CPUTEST = O.OUT / "track_cputest.jsonl"


def imgsz_for(W, H):
    """Paper: detector input 640 px if the longer side is <= 750 px, else 1280 px."""
    return 640 if max(W, H) <= 750 else 1280


def power():
    """(on mains, text) from Win32_Battery (BatteryStatus 2 = on AC mains); same query as vlm_zero_shot.power()."""
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "$b = Get-CimInstance Win32_Battery | Select-Object -First 1; "
                          "\"$($b.BatteryStatus) $($b.EstimatedChargeRemaining)\""],
                         capture_output=True, text=True).stdout.split()
    status, charge = (out + ["?", "?"])[:2]
    return status == "2", f"BatteryStatus {status} (2 = on AC mains), charge {charge}%"


def wait_for_mains(where):
    on, txt = power()
    while not on:
        print(f"{O.now()} {where}: ON BATTERY ({txt}); pausing, next check in {PAUSE_S} s", flush=True)
        time.sleep(PAUSE_S)
        on, txt = power()
    return txt


def window(man, meta):
    fps = int(meta["no_frames"]) / float(meta["duration"])
    f0 = max(0, math.ceil(float(man["win_start_s"]) * fps - 1e-9))
    f1 = min(int(meta["no_frames"]) - 1, math.floor(float(man["win_end_s"]) * fps + 1e-9))
    fh = int(round(float(man["centre_s"]) * fps))
    if not f0 <= fh <= f1:
        O.fail(f"{man['rgb_path']}: f-hat {fh} outside window frames {f0}..{f1}")
    return fps, f0, f1, fh


def decode(path, f0, f1, W, H):
    """Frames f0..f1 (BGR, native size), read sequentially from frame 0 (no seeking)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        O.fail(f"cannot open {path}")
    frames, f = [], 0
    try:
        while f <= f1:
            ok, img = cap.read()
            if not ok:
                O.fail(f"{path}: frame {f} unreadable (window {f0}..{f1})")
            if f >= f0:
                if img.shape[:2] != (H, W):
                    O.fail(f"{path}: frame {f} is {img.shape[1]}x{img.shape[0]}, metadata {W}x{H}")
                frames.append(img)
            f += 1
    finally:
        cap.release()
    return frames


def track_clip(model, frames, f0, imgsz, device):
    """All tracks of the 4 classes over the frames: {track id: [[frame, x1, y1, x2, y2, conf, cls], ...]}."""
    if getattr(model, "predictor", None) is not None and getattr(model.predictor, "trackers", None):
        for t in model.predictor.trackers:
            t.reset()  # a fresh tracker for every clip
    tracks, n_det_frames = {}, 0
    for s in range(0, len(frames), BATCH):
        res = model.track(frames[s:s + BATCH], persist=True, tracker=str(O.TRACKER_YAML), conf=CONF, iou=NMS_IOU,
                          imgsz=imgsz, classes=sorted(CLASSES), device=device, verbose=False)
        for k, r in enumerate(res):
            b = r.boxes
            if b is None or not b.is_track or len(b) == 0:
                continue
            n_det_frames += 1
            xyxy, ids = b.xyxy.cpu().numpy(), b.id.cpu().numpy().astype(int)
            conf, cls = b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)
            for j in range(len(ids)):
                tracks.setdefault(str(ids[j]), []).append(
                    [f0 + s + k, *[round(float(v), 1) for v in xyxy[j]], round(float(conf[j]), 4), int(cls[j])])
    return tracks, n_det_frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cputest", action="store_true")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    O.check_plan()
    if O.sha(WEIGHTS) != WEIGHTS_SHA:
        O.fail(f"{WEIGHTS} missing or sha256 differs from PLAN.txt")
    import torch
    import ultralytics
    from ultralytics import YOLO
    device = "cpu" if a.cputest else (a.device or "cuda:0")
    if device.startswith("cuda") and not torch.cuda.is_available():
        O.fail("CUDA is not available")
    clips = T.load_clips()
    if a.cputest:
        O.refuse(CPUTEST)
        pick = sorted(np.random.default_rng(0).choice(len(clips), size=3, replace=False).tolist())
        todo, target, done = [(j, clips[j]) for j in pick], CPUTEST, set()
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
        if not done <= {c[0] for c in clips}:
            O.fail(f"{TRACKS.name} has clips outside the 755")
        todo, target = [(j, c) for j, c in enumerate(clips) if c[0] not in done], TRACKS
    sess = {"start": O.now(), "mode": "cputest" if a.cputest else "full", "device": device, "done_before": len(done),
            "todo": len(todo), "plan_sha256": O.PLAN_SHA, "tracker_yaml_sha256": O.TRACKER_SHA,
            "weights_sha256": WEIGHTS_SHA, "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
            "ultralytics": ultralytics.__version__, "conf": CONF, "nms_iou": NMS_IOU, "classes": CLASSES,
            "batch": BATCH}
    print(f"{O.now()} Part B tracks ({sess['mode']}, {device}): {len(done)} clips already done, {len(todo)} to do; "
          f"torch {torch.__version__}, CUDA available {sess['cuda_available']}, GPU {sess['gpu']}; ultralytics "
          f"{ultralytics.__version__}", flush=True)
    if not todo:
        print("nothing to do", flush=True)
        return
    sess["power_start"] = wait_for_mains("start")
    model = YOLO(str(WEIGHTS))
    n, t0 = 0, time.time()
    try:
        with open(target, "a", encoding="utf-8") as f:
            for k, (j, (p, man, meta, e1)) in enumerate(todo):
                if k > 0 and k % POWER_EVERY == 0:
                    wait_for_mains(f"after {k} clips this session")
                W, H = int(meta["width"]), int(meta["height"])
                fps, f0, f1, fh = window(man, meta)
                t1 = time.time()
                frames = decode(T.DATASET / p, f0, f1, W, H)
                t2 = time.time()
                imgsz = imgsz_for(W, H)
                tracks, ndf = track_clip(model, frames, f0, imgsz, device)
                t3 = time.time()
                row = {"rgb_path": p, "clip_index": j, "fps": fps, "f_start": f0, "f_end": f1, "f_hat": fh,
                       "n_frames": len(frames), "width": W, "height": H, "imgsz": imgsz, "n_tracks": len(tracks),
                       "n_frames_with_tracks": ndf, "n_tracks_at_f_hat": sum(any(r[0] == fh for r in v)
                                                                            for v in tracks.values()),
                       "tracks": tracks, "decode_s": round(t2 - t1, 3), "track_s": round(t3 - t2, 3),
                       "device": device, "time": O.now()}
                f.write(json.dumps(row) + "\n")
                f.flush()
                os.fsync(f.fileno())
                n += 1
                if a.cputest:
                    print(f"{O.now()} clip #{j} of 755: frames {f0}..{f1} ({len(frames)}), f-hat {fh}, imgsz {imgsz}; "
                          f"{len(tracks)} tracks, {row['n_tracks_at_f_hat']} at f-hat, {ndf} frames with tracks; "
                          f"decode {row['decode_s']:.1f} s, track {row['track_s']:.1f} s", flush=True)
                elif n % 25 == 0:
                    el = time.time() - t0
                    print(f"{O.now()} {len(done) + n}/755 done; this session {n} in {el / 60:.1f} min "
                          f"({el / n:.2f} s/clip; last decode {row['decode_s']:.1f} s, track {row['track_s']:.1f} s)",
                          flush=True)
    finally:
        sess.update(end=O.now(), done_this_session=n, seconds_this_session=round(time.time() - t0, 1),
                    power_end=power()[1])
        if not a.cputest:
            with open(SESSIONS, "a", encoding="utf-8") as fs:
                fs.write(json.dumps(sess, default=str) + "\n")
        print(f"{O.now()} session end: {n} clips this session into {target.name}; power {sess['power_end']}", flush=True)


if __name__ == "__main__":
    main()

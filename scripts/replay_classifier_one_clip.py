"""Replay stage 1 (Classifier, time): the frozen real-run Classifier on ONE real clip (.venv-ml, GPU).

Same settings as the real run (results/real_test/RUN_ONCE.txt): run C_cctv_seed0, fold models 0, 1, 2 (each its
checkpoints/best.pt), flip TTA (mean of original and horizontally flipped sigmoid scores per fold model), mean over the
fold models, smoothing 3, parabola peak; confidence = peak margin (aggregate_runs.peak_t_hat); a clip without a
window gets t_hat = duration / 2, confidence 0. No new code for any of these steps; the existing functions are
called in the order of the real run:
  frame cache   build_frame_cache.windows_table, build_grid(grid_frame_indices_window_rule), process_clip
                (metadata-real.csv columns path, no_frames, duration, height, width only; no label)
  scoring       analyse_predictions.load_best, CacheDirWindowDataset, train_classifier.make_loader / build_model /
                val_logits: the loop of analyse_predictions.score_windows, which itself only scores the whole real
                window table behind the RUN_ONCE lock, so its body is followed here for one clip
  ensemble      aggregate_runs.ensemble_predictions(run, scores_dir, [0, 1, 2], FROZEN smooth, FROZEN interp)
Writes only under --out (refuses a non-empty folder). Read-only checks against the real run: the clip's windows vs
cache/frames224_real_v1/real_windows.csv, the cached frames vs the real cache file, the window scores vs
results/real_test/scores/C_cctv_seed0.

  .venv-ml\\Scripts\\python.exe scripts\\replay_classifier_one_clip.py --clip real_videos/-i9bRJWMtTo_00.mp4 --out DIR
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
DATASET = REPO / "ACCIDENT" / "dataset"
RUN = "C_cctv_seed0"
FOLDS = [0, 1, 2]
REAL_SCORES = REPO / "results" / "real_test" / "scores" / RUN


def fail(msg):
    sys.exit(f"ERROR: {msg}")


def norm(p):
    return str(p).replace("\\", "/")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--clip", required=True)
    a.add_argument("--out", required=True, type=Path)
    args = a.parse_args()
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        fail(f"{out} is not empty; refusing to overwrite")
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    import torch
    from transformers import VideoMAEImageProcessor
    import build_frame_cache as bfc
    import analyse_predictions as ap
    import aggregate_runs as ar
    import train_classifier as tc

    clip = norm(args.clip)
    meta = pd.read_csv(DATASET / "metadata-real.csv", usecols=bfc.REAL_META_COLUMNS).rename(columns={"path": "rgb_path"})
    row = meta[meta["rgb_path"].map(norm) == clip]
    if len(row) != 1:
        fail(f"{clip}: {len(row)} rows in metadata-real.csv")
    r = row.iloc[0]
    nf, dur = int(r["no_frames"]), float(r["duration"])
    fps = nf / dur
    stem = Path(clip).stem
    info = {"clip": clip, "run": RUN, "folds": FOLDS, "no_frames": nf, "duration": dur, "fps": fps,
            "frozen": ar.FROZEN, "checks_vs_real_run": {}}

    # ---- frame cache (CPU)
    t0 = time.perf_counter()
    win = bfc.windows_table(row).sort_values(["rgb_path", "window_idx"]).reset_index(drop=True)
    info["n_windows"] = len(win)
    cache_dir = out / "frames224"
    cache_dir.mkdir(exist_ok=True)
    if len(win):
        K, grid = bfc.build_grid(win, fps, nf, stem, bfc.grid_frame_indices_window_rule)
        res = bfc.process_clip(DATASET / clip, stem, grid, cache_dir)
        if res[1] != "written":
            fail(f"frame cache: {res}")
        info["cache"] = {"grid_frames": int(K), "status": res[1], "bytes": int(res[3])}
        # read-only checks against the real run's cache
        rw = pd.read_csv(bfc.REAL_WINDOWS_CSV)
        rw = rw[rw["rgb_path"].map(norm) == clip].sort_values("window_idx").reset_index(drop=True)
        cols = ["window_idx", "t_start", "t_centre", "k0", "frame_first", "frame_last"]
        info["checks_vs_real_run"]["windows_equal_real_windows_csv"] = bool(
            len(rw) == len(win) and np.array_equal(rw[cols].to_numpy(float), win[cols].to_numpy(float)))
        with np.load(cache_dir / f"{stem}.npz") as z1, np.load(bfc.REAL_CACHE_DIR / f"{stem}.npz") as z2:
            info["checks_vs_real_run"]["cache_frames_identical"] = bool(
                np.array_equal(z1["frame_idx"], z2["frame_idx"]) and np.array_equal(z1["offsets"], z2["offsets"])
                and np.array_equal(z1["data"], z2["data"]))
    info["frame_cache_s"] = time.perf_counter() - t0

    # ---- window scoring (GPU), fold models 0-2, original + flipped
    if len(win):
        if not torch.cuda.is_available():
            fail("CUDA is not available")
        device = torch.device("cuda")
        torch.cuda.reset_peak_memory_stats()
        keys = win[ap.SCORE_COLS]
        diffs = {}
        t0 = time.perf_counter()
        for k in FOLDS:
            fd = out / "scores" / f"fold_{k}"
            fd.mkdir(parents=True, exist_ok=True)
            binfo, ck, best_row = ap.load_best(RUN, k)
            cfg = binfo["config"]
            proc = VideoMAEImageProcessor.from_pretrained(cfg["model_id"])
            ds = ap.CacheDirWindowDataset(cache_dir, win["stem"], win["k0"], np.zeros(len(win), np.float32), None,
                                          list(proc.image_mean), list(proc.image_std), cfg["frames"],
                                          cfg["model_fps"], cfg["lru_size"])
            sampler = tc.ListSampler()
            loader = tc.make_loader(ds, cfg["val_batch"], cfg["num_workers"], sampler)
            model = tc.build_model(cfg, device, None if not binfo["drop_path_applied"] else tc.drop_path_field())
            model.load_state_dict(ck["model"])
            model.eval()
            info.setdefault("checkpoints", {})[f"fold_{k}"] = {"check": int(ck["check_idx"]),
                                                               "update": int(ck["global_step"])}
            del ck
            for name, flip in (("orig", False), ("hflip", True)):
                sampler.set(range(int(flip), 2 * len(win), 2))
                logits = np.empty(len(win), dtype=np.float32)
                with torch.no_grad():
                    for x, _, _, rows, _ in loader:
                        logits[rows.numpy()] = tc.val_logits(model, x, device, len(x))
                scores = 1.0 / (1.0 + np.exp(-logits))
                keys.assign(score=scores).to_csv(fd / f"window_scores_{name}.csv", index=False)
                ref = pd.read_csv(REAL_SCORES / f"fold_{k}" / f"window_scores_{name}.csv")
                ref = ref[ref["rgb_path"].map(norm) == clip].sort_values("window_idx")
                diffs[f"fold_{k}_{name}"] = (float(np.abs(ref["score"].to_numpy(float) - scores.astype(float)).max())
                                             if len(ref) == len(scores) else None)
            del model, loader
            torch.cuda.empty_cache()
        info["scoring_s"] = time.perf_counter() - t0
        info["checks_vs_real_run"]["window_scores_max_abs_diff"] = diffs
        info["torch_peak_allocated_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
        info["torch_peak_reserved_gb"] = torch.cuda.max_memory_reserved() / 2 ** 30

        # ---- ensemble + peak (aggregate_runs, the frozen post-processing)
        pred, ens, exclude, _ = ar.ensemble_predictions(RUN, out / "scores", FOLDS, ar.FROZEN["smooth"],
                                                        ar.FROZEN["interp"])
        p = pred.iloc[0]
        rowp = {"rgb_path": clip, "t_hat": float(p["t_hat"]), "confidence": float(p["confidence"]),
                "delta": float(p["delta"]), "n_windows": float(p["n_windows"]), "fallback": False}
        ens.to_csv(out / "ensemble_window_scores.csv", index=False)
        info["confidence_exclude"] = int(exclude)
    else:  # aggregate_runs.with_fallback rule
        rowp = {"rgb_path": clip, "t_hat": dur / 2, "confidence": 0.0, "delta": 0.0, "n_windows": 0.0, "fallback": True}
    pd.DataFrame([rowp], columns=["rgb_path", "t_hat", "confidence", "delta", "n_windows", "fallback"]).to_csv(
        out / "clip_predictions.csv", index=False)
    info["prediction"] = rowp
    info["wall_s"] = time.perf_counter() - t_start
    (out / "stage_info.json").write_text(json.dumps(info, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: info[k] for k in ("prediction", "n_windows", "checks_vs_real_run", "wall_s")}, indent=1,
                     default=str))


if __name__ == "__main__":  # the DataLoader workers re-import this module on Windows
    main()

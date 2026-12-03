"""Learning curves from EXISTING training logs only (SYNTHETIC training runs; no model, no GPU, no real data).

Reads (all read-only):
  Classifier (window classifier, VideoMAE), runs/<run>/fold_{0,1,2}/ for C_cctv_seed0..2 and C_v2_seed0:
    train_log.txt  "step N  epoch E ... loss L (mean of last 50 steps)" lines = training loss every 50 updates
    metrics.csv    one row per validation check: global_step, val_T_1, best (selected = last best=True row,
                   the rule of aggregate_runs.py)
  QLoRA (Qwen3-VL-4B, train_qlora.py), results/qlora_train/:
    steps.csv                         training loss of every step (step, epoch, loss, ...)
    run.log                           "step N/6308 ... loss mean L" every 25 steps (cross-check of steps.csv only)
    baseline/val_baseline_metrics.json  epoch 0 validation (untrained model, same prompt, fold 1 window A)
    val_epoch1_metrics.json, val_epoch2_metrics.json   epoch 1 and 2 validation (type_accuracy, S)
    checkpoint_choice.txt             the selected epoch (1)
Writes results/figures/classifier_learning_curves.png and results/figures/qlora_learning_curve.png (dpi 200);
refuses to overwrite either. Prints the number of points read from each file.

Run from the repo root:  .venv-ml\\Scripts\\python.exe scripts\\plot_learning_curves.py
"""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
QL = REPO / "results" / "qlora_train"
OUT = REPO / "results" / "figures"
FIG_CLS = OUT / "classifier_learning_curves.png"
FIG_QL = OUT / "qlora_learning_curve.png"

# categorical slots 1-4 of the dataviz reference palette, in fixed order (one colour per seed / run)
RUN_STYLE = [("C_cctv_seed0", "C_cctv seed 0", "#257de0"), ("C_cctv_seed1", "C_cctv seed 1", "#f47230"),
             ("C_cctv_seed2", "C_cctv seed 2", "#00b894"), ("C_v2_seed0", "C_v2 seed 0 (comparison)", "#f2a600")]
FOLDS = (0, 1, 2)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SMOOTH_CLS = 5      # rolling mean over 5 logged points = 250 updates (each point is already a 50-update mean)
SMOOTH_QL = 100     # moving average over 100 steps
STEP_RE = re.compile(r"^\s+step\s+(\d+)\s+epoch\s+(\d+)\s+.*?\bloss\s+([0-9.]+)\s+\(mean of last (\d+) steps\)")
QLOG_RE = re.compile(r"step (\d+)/(\d+) \(epoch (\d+)\) loss mean ([0-9.]+)")


def fail(msg):
    print(f"ERROR: {msg}")
    sys.exit(1)


def style(ax):
    for s in ("top",):
        ax.spines[s].set_visible(False)
    for s in ("left", "right", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def read_classifier(run, fold, counts):
    d = RUNS / run / f"fold_{fold}"
    log, met = d / "train_log.txt", d / "metrics.csv"
    for p in (log, met):
        if not p.is_file():
            fail(f"{p} not found (no saved history; nothing is reconstructed)")
    rows, windows = [], set()
    for line in log.read_text(encoding="utf-8").splitlines():
        m = STEP_RE.match(line)
        if m:
            rows.append((int(m.group(1)), int(m.group(2)), float(m.group(3))))
            windows.add(int(m.group(4)))
    if not rows:
        fail(f"{log}: no step lines")
    tl = pd.DataFrame(rows, columns=["step", "epoch", "loss"])
    n_raw = len(tl)
    tl = tl.drop_duplicates("step", keep="last").sort_values("step").reset_index(drop=True)  # resumed sessions
    m = pd.read_csv(met)
    for c in ("global_step", "val_T_1", "best"):
        if c not in m.columns:
            fail(f"{met}: column {c} missing")
    best = m[m["best"].astype(str) == "True"]
    if best.empty:
        fail(f"{met}: no best=True row")
    sel = best.iloc[-1]
    counts.append((str(log.relative_to(REPO)), f"{n_raw} training-loss points ({n_raw - len(tl)} duplicate steps "
                   f"dropped; each the mean of the last {sorted(windows)} updates)"))
    counts.append((str(met.relative_to(REPO)), f"{len(m)} validation checks; selected check {int(sel['check_idx'])} "
                   f"at update {int(sel['global_step'])}, val T@1 {float(sel['val_T_1']):.4f}"))
    return tl, m, int(sel["global_step"]), float(sel["val_T_1"])


def plot_classifier(counts):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    twins = []
    for ax, fold in zip(axes, FOLDS):
        tw = ax.twinx()
        twins.append(tw)
        for run, label, col in RUN_STYLE:
            tl, m, sel_step, sel_t1 = read_classifier(run, fold, counts)
            ax.plot(tl["step"], tl["loss"], color=col, alpha=0.18, linewidth=0.8)
            ax.plot(tl["step"], tl["loss"].rolling(SMOOTH_CLS, min_periods=1).mean(), color=col, linewidth=1.6)
            tw.plot(m["global_step"], m["val_T_1"], color=col, linestyle="--", linewidth=1.3, marker="o",
                    markersize=4.5, markeredgecolor="white", markeredgewidth=0.8)
            ax.axvline(sel_step, color=col, linestyle=":", linewidth=1.4)
            # ring on the selected check: stays visible when several seeds select the same update
            tw.plot([sel_step], [sel_t1], linestyle="none", marker="o", markersize=11, markerfacecolor="none",
                    markeredgecolor=col, markeredgewidth=1.8)
        style(ax)
        tw.set_ylim(0, 1)
        tw.tick_params(colors=INK2, labelsize=8)
        for s in ("top", "left", "bottom"):
            tw.spines[s].set_visible(False)
        tw.spines["right"].set_color(INK2)
        ax.set_title(f"Fold {fold} (validation = fold {fold})", color=INK, fontsize=10, loc="left")
        ax.set_xlabel("update step (optimizer updates, effective batch 16)", color=INK2, fontsize=9)
        ax.set_xlim(left=0)
    axes[0].set_ylabel("training loss\n(window-weighted BCE; 50-update means)", color=INK2, fontsize=9)
    axes[0].set_ylim(bottom=0)
    for tw in twins[:2]:  # one shared right axis, labelled on the last panel only
        tw.tick_params(right=False, labelright=False)
        tw.spines["right"].set_visible(False)
    twins[2].set_ylabel("validation T@1\n(sigma = 1 s; 0-1, higher is better)", color=INK2, fontsize=9)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, linewidth=2.5, label=l) for _, l, c in RUN_STYLE]
    handles += [Line2D([], [], color=INK2, linewidth=1.6, label=f"training loss, rolling mean of {SMOOTH_CLS} points "
                       "(raw faint)"),
                Line2D([], [], color=INK2, linestyle="--", marker="o", markersize=4, label="validation T@1 at each check"),
                Line2D([], [], color=INK2, linestyle=":", marker="o", markersize=9, markerfacecolor="none",
                       linewidth=1.4, label="selected checkpoint (last best check): line + ring")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle("Window Classifier learning curves (synthetic 3-fold cross-validation)", color=INK, fontsize=12,
                 x=0.01, y=0.99, ha="left", va="top")
    fig.tight_layout(rect=(0, 0.11, 1, 0.93))
    fig.savefig(FIG_CLS, dpi=200, facecolor="white")
    plt.close(fig)


def plot_qlora(counts):
    sp, lp = QL / "steps.csv", QL / "run.log"
    vfiles = {0: QL / "baseline" / "val_baseline_metrics.json", 1: QL / "val_epoch1_metrics.json",
              2: QL / "val_epoch2_metrics.json"}
    for p in (sp, lp, *vfiles.values(), QL / "checkpoint_choice.txt"):
        if not p.is_file():
            fail(f"{p} not found (no saved history; nothing is reconstructed)")
    st = pd.read_csv(sp, usecols=["step", "epoch", "loss"])
    n_raw = len(st)
    st = st.drop_duplicates("step", keep="last").sort_values("step").reset_index(drop=True)
    counts.append((str(sp.relative_to(REPO)), f"{n_raw} per-step losses ({n_raw - len(st)} duplicate steps dropped); "
                   f"steps {int(st['step'].min())}-{int(st['step'].max())}"))
    lg = [(int(a), int(b), int(c), float(d)) for a, b, c, d in QLOG_RE.findall(lp.read_text(encoding="utf-8"))]
    lg = pd.DataFrame(lg, columns=["step", "total", "epoch", "loss_mean"]).drop_duplicates("step", keep="last")
    # cross-check: each run.log mean = mean of steps.csv losses since the previous logged step
    s = st.set_index("step")["loss"]
    prev, diffs = 0, []
    for _, r in lg.sort_values("step").iterrows():
        blk = s.loc[prev + 1:r["step"]]
        diffs.append(abs(round(blk.mean(), 4) - r["loss_mean"]))
        prev = int(r["step"])
    counts.append((str(lp.relative_to(REPO)), f"{len(lg)} 25-step loss means (cross-check vs steps.csv: max |diff| "
                   f"{max(diffs):.4f}; only used as a check, not plotted)"))
    total = int(lg["total"].iloc[0])
    spe = total // 2
    val = {}
    for e, p in vfiles.items():
        j = json.loads(p.read_text(encoding="utf-8"))
        val[e] = (e * spe, j["S"], j["type_accuracy"], j["n"])
        counts.append((str(p.relative_to(REPO)), f"1 validation point: epoch {e}, n {j['n']}, S {j['S']:.4f}, "
                       f"type accuracy {j['type_accuracy']:.4f}"))
    choice = (QL / "checkpoint_choice.txt").read_text(encoding="utf-8")
    if "CHOSEN: epoch 1" not in choice:
        fail("checkpoint_choice.txt does not say epoch 1")
    fig, ax = plt.subplots(figsize=(10, 4.8))
    blue, orange, aqua = "#257de0", "#f47230", "#00b894"
    ax.plot(st["step"], st["loss"], color=blue, alpha=0.15, linewidth=0.5)
    ax.plot(st["step"], st["loss"].rolling(SMOOTH_QL, min_periods=1).mean(), color=blue, linewidth=1.8)
    style(ax)
    ax.set_xlim(0, total)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(f"training step (1 example per step; {spe} steps per epoch)", color=INK2, fontsize=9)
    ax.set_ylabel("training loss (token cross-entropy on the answer)", color=INK2, fontsize=9)
    tw = ax.twinx()
    xs = [v[0] for v in val.values()]
    tw.plot(xs, [v[1] for v in val.values()], color=orange, linestyle="--", marker="o", markersize=6,
            markeredgecolor="white", linewidth=1.4)
    tw.plot(xs, [v[2] for v in val.values()], color=aqua, linestyle="--", marker="s", markersize=6,
            markeredgecolor="white", linewidth=1.4)
    for e, (x, S, A, _) in val.items():
        dx, ha = (-8, "right") if e == 2 else (8, "left")  # keep the last labels clear of the right axis
        hi, lo = (S, A) if S >= A else (A, S)
        for name, v in (("S", S), ("acc", A)):
            dy = 7 if v == hi else -13
            tw.annotate(f"{name} {v:.3f}", (x, v), textcoords="offset points", xytext=(dx, dy), fontsize=8,
                        color=INK, ha=ha)
    tw.set_ylim(0, 1)
    tw.set_ylabel("validation S and type accuracy (0-1)", color=INK2, fontsize=9, labelpad=8)
    tw.tick_params(colors=INK2, labelsize=8)
    for sname in ("top", "left", "bottom"):
        tw.spines[sname].set_visible(False)
    tw.spines["right"].set_color(INK2)
    ax.axvline(spe, color=INK, linestyle=":", linewidth=1.4)
    ax.text(spe, ax.get_ylim()[1], " selected: epoch 1", color=INK, fontsize=8, va="top")
    ax.set_xticks([0, spe // 2, spe, spe + spe // 2, total])
    ax.set_xticklabels([f"0\n(epoch 0)", str(spe // 2), f"{spe}\n(epoch 1)", str(spe + spe // 2), f"{total}\n(epoch 2)"])
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=blue, alpha=0.4, linewidth=1, label="training loss per step"),
               Line2D([], [], color=blue, linewidth=1.8, label=f"moving average ({SMOOTH_QL} steps)"),
               Line2D([], [], color=orange, linestyle="--", marker="o", label="validation S (location)"),
               Line2D([], [], color=aqua, linestyle="--", marker="s", label="validation type accuracy"),
               Line2D([], [], color=INK, linestyle=":", label="selected checkpoint (epoch 1)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=5, frameon=False, fontsize=8)
    ax.set_title("QLoRA on Qwen3-VL-4B: training loss and validation (fold 1 window A, n 755; epoch 0 = untrained "
                 "model)", color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(FIG_QL, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    for p in (FIG_CLS, FIG_QL):
        if p.exists():
            fail(f"{p} exists; refusing to overwrite")
    OUT.mkdir(parents=True, exist_ok=True)
    counts = []
    plot_classifier(counts)
    plot_qlora(counts)
    print("points read:")
    for f, c in counts:
        print(f"  {f}: {c}")
    print("PNGs written:")
    for p in (FIG_CLS, FIG_QL):
        print(f"  {p.relative_to(REPO)} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

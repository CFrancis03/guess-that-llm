"""Figures for the report, drawn from results/ only.

  report/fig_confusion_qwen.pdf   Level 2 Qwen confusion matrix, validation, 3 seeds summed,
                                  rows normalized, lab blocks outlined
  report/fig_curves_mlp.pdf       Level 1 MLP training curves, seed 0
  report/fig_level3.pdf           Level 3 balanced accuracy by input variant (validation and test)

Run from the repository root:  python report/make_figures.py
"""
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import os, sys
sys.path.insert(0, os.getcwd())
from nll_data import lab_of  # noqa: E402

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False})
VAL, TEST = "#9A5B00", "#5B3CC4"


def confusion():
    ms = [json.load(open(f)) for f in sorted(glob.glob("results/level2_Qwen3-0.6B-Base_final_seed[0-9]_val.json"))]
    labels = ms[0]["labels"]
    C = np.sum([np.array(m["confusion_matrix"]) for m in ms], axis=0).astype(float)
    R = C / C.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    im = ax.imshow(R, cmap="Purples", vmin=0, vmax=0.6)
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=5.5)
    ax.set_yticks(range(len(labels)), labels, fontsize=5.5)
    ax.set_xlabel("predicted model"); ax.set_ylabel("true model")
    labs = [lab_of(l) for l in labels]
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labs[i] != labs[start]:
            ax.add_patch(plt.Rectangle((start - .5, start - .5), i - start, i - start, fill=False, lw=1, ec="black"))
            start = i
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label("share of the true model's passages", fontsize=6); cb.ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig("report/fig_confusion_qwen.pdf")


def curves():
    m = json.load(open("results/level1_mlp_seed0_val.json"))
    h = m["history"]
    ep = [r["epoch"] for r in h]
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.4, 1.6))
    a.plot(ep, [r["train_loss"] for r in h], color="0.4", ls="--", label="train")
    a.plot(ep, [r["val_loss"] for r in h], color=VAL, label="validation")
    a.set_xlabel("epoch"); a.set_ylabel("cross-entropy"); a.legend(frameon=False, fontsize=6)
    b.plot(ep, [r["val_balanced_accuracy"] for r in h], color=VAL)
    l0 = json.load(open("results/level0_name_that_llm_val.json"))["balanced_accuracy"]
    b.axhline(l0, color=TEST, ls="--", lw=0.8)
    b.text(ep[-1], l0 + 0.004, "Level 0", color=TEST, ha="right", fontsize=6)
    b.axvline(m["best_epoch"], color="0.5", ls=":", lw=0.8)
    b.set_xlabel("epoch"); b.set_ylabel("val. balanced acc.")
    fig.tight_layout()
    fig.savefig("report/fig_curves_mlp.pdf")


def level3():
    rows = [("full", "retrained", "full text"), ("no_punct", "retrained", "no punct.\n(retrained)"),
            ("no_punct", "test_time", "no punct.\n(test time)"), ("punct_only", "retrained", "punct. only\n(retrained)"),
            ("punct_only", "test_time", "punct. only\n(test time)")]
    fig, ax = plt.subplots(figsize=(3.4, 1.7))
    x = np.arange(len(rows))
    for k, (split, color, off) in enumerate([("val", VAL, -0.19), ("test", TEST, 0.19)]):
        ms = [json.load(open(f"results/level3_{v}_{mo}_{split}.json")) for v, mo, _ in rows]
        y = [m["balanced_accuracy"] for m in ms]
        lo = [m["balanced_accuracy"] - m["balanced_accuracy_ci95"]["ci_low"] for m in ms]
        hi = [m["balanced_accuracy_ci95"]["ci_high"] - m["balanced_accuracy"] for m in ms]
        ax.bar(x + off, y, 0.36, color=color, label="validation" if split == "val" else "test")
        ax.errorbar(x + off, y, yerr=[lo, hi], fmt="none", ecolor="0.2", lw=0.7, capsize=1.5)
    ax.axhline(1 / 18, color="0.5", ls=":", lw=0.8)
    ax.text(len(rows) - 0.5, 1 / 18 + 0.005, "chance", color="0.4", ha="right", fontsize=6)
    ax.set_xticks(x, [r[2] for r in rows], fontsize=6)
    ax.set_ylabel("balanced accuracy"); ax.legend(frameon=False, fontsize=6, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig("report/fig_level3.pdf")


if __name__ == "__main__":
    confusion(); curves(); level3()
    print("wrote report/fig_confusion_qwen.pdf, report/fig_curves_mlp.pdf, report/fig_level3.pdf")

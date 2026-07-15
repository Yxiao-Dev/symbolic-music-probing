"""Transposition invariance by layer, pretrained vs random-init -> results/fig_invariance.png

The pretrained curve falling with depth only means something if the random-init curve doesn't.
A transformer stack could plausibly decorrelate any two different inputs simply by mixing them
through twelve layers of random projections — in which case the fall would be an artifact of
depth, not a thing pretraining learned. Plotting both settles it.

Bands are +/-1 sd across the 884,367 (note, transposition) pairs, not a confidence interval on
the mean: with that many pairs the standard error is negligible, and the spread is what's
interesting.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8984"
GRID = "#e4e3df"
PRE = "#2a78d6"
RND = "#1baf7a"

pre = pd.read_csv("results/exp6_invariance.csv")
rnd = pd.read_csv("results/exp6_invariance_randinit.csv")
ref = json.load(open("results/exp1_best_layer.json"))["best_layer"]
pre_ref = float(pre.loc[pre["layer"] == ref, "mean_cosine"].iloc[0])
rnd_ref = float(rnd.loc[rnd["layer"] == ref, "mean_cosine"].iloc[0])

fig, ax = plt.subplots(figsize=(9, 5.4))
fig.patch.set_facecolor(SURFACE)
ax.set_facecolor(SURFACE)
ax.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(GRID)
ax.tick_params(colors=INK_2, length=0)

ax.axhline(1.0, color=INK_MUTED, linewidth=1.5, linestyle=(0, (5, 4)), zorder=1)
ax.text(12.35, 0.988, "1.0 = representation unchanged\nby transposition",
        color=INK_MUTED, fontsize=9, va="top", ha="right")

for df, col, lab in [(pre, PRE, "pretrained M2BERT"),
                     (rnd, RND, "random-initialized control")]:
    ax.fill_between(df["layer"], df["mean_cosine"] - df["sd_cosine"],
                    df["mean_cosine"] + df["sd_cosine"], color=col, alpha=0.13, zorder=2, lw=0)
    ax.plot(df["layer"], df["mean_cosine"], color=col, linewidth=2, marker="o", markersize=6,
            markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3, label=lab)

for val, col in [(pre_ref, PRE), (rnd_ref, RND)]:
    ax.plot([ref], [val], marker="o", markersize=11, color=col,
            markeredgecolor=SURFACE, markeredgewidth=2, zorder=4)
ax.annotate(f"layer {ref}: {pre_ref:.3f}", (ref, pre_ref), textcoords="offset points",
            xytext=(0, -30), ha="center", color=PRE, fontsize=10, fontweight="bold")
ax.annotate(f"{rnd_ref:.3f}", (ref, rnd_ref), textcoords="offset points",
            xytext=(0, 14), ha="center", color=RND, fontsize=10, fontweight="bold")

ax.set_xticks(range(13))
ax.set_xlim(-0.4, 12.4)
ax.set_ylim(0, 1.08)
ax.set_xlabel("layer  (0 = input embedding, 1–12 = transformer blocks)", color=INK_2, fontsize=10)
ax.set_ylabel("mean cosine(note, same note transposed)", color=INK_2, fontsize=10)
# The title states what was measured, not what it is taken to mean. The interpretation ("the
# decline is attributable to pretraining rather than depth") is argued in the text, where it can
# be qualified; a figure title cannot carry its own caveats.
ax.set_title("Transposition similarity declines with depth in the pretrained model\n"
             "and is flat in the random-initialized control",
             color=INK, fontsize=12.5, fontweight="bold", loc="left", pad=14)
leg = ax.legend(frameon=False, loc="lower left", fontsize=10)
for t in leg.get_texts():
    t.set_color(INK_2)

fig.savefig("results/fig_invariance.png", dpi=200, facecolor=SURFACE, bbox_inches="tight")
print("wrote results/fig_invariance.png\n")
cmp = pre[["layer", "mean_cosine"]].merge(rnd[["layer", "mean_cosine"]], on="layer",
                                          suffixes=("_pretrained", "_random"))
cmp["gap"] = cmp["mean_cosine_pretrained"] - cmp["mean_cosine_random"]
print(cmp.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
cmp.to_csv("results/exp6_invariance_compare.csv", index=False)

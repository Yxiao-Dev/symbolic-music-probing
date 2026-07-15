"""Layer-wise probing curve (exp1) -> results/fig_layer_sweep.png

Two panels sharing the layer axis: overall cross-movement accuracy on top, per-class recall
below. Series are direct-labelled rather than left to a legend, because two of the four hues
fall under 3:1 contrast on this surface and identity must not rest on colour alone.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8984"
GRID = "#e4e3df"
ACC = "#2a78d6"
CLASS_COLOR = {"T": "#2a78d6", "S": "#1baf7a", "D": "#eda100"}

df = pd.read_csv("results/exp1_layer_sweep.csv")
base = df["majority_baseline"].iloc[0]
best = int(df.loc[df["acc"].idxmax(), "layer"])
best_acc = df["acc"].max()

fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(8, 7), sharex=True, gridspec_kw={"height_ratios": [1, 1], "hspace": 0.18}
)
fig.patch.set_facecolor(SURFACE)

for ax in (ax1, ax2):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_2, length=0)

# ---- panel 1: overall accuracy ----------------------------------------------------------
ax1.axhline(base, color=INK_MUTED, linewidth=1.5, linestyle=(0, (5, 4)), zorder=1)
ax1.text(-0.25, base + 0.006, f"majority baseline {base:.3f}", color=INK_MUTED,
         fontsize=9, va="bottom", ha="left")
ax1.plot(df["layer"], df["acc"], color=ACC, linewidth=2, marker="o", markersize=6,
         markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
ax1.plot([best], [best_acc], marker="o", markersize=11, color=ACC,
         markeredgecolor=SURFACE, markeredgewidth=2, zorder=4)
ax1.annotate(f"layer {best}\n{best_acc:.3f}", (best, best_acc), textcoords="offset points",
             xytext=(0, 14), ha="center", color=INK, fontsize=10, fontweight="bold")
ax1.set_ylim(0.42, 0.68)
ax1.set_ylabel("accuracy", color=INK_2, fontsize=10)
ax1.set_title("Harmonic function (T/S/D) probed from M2BERT, by layer\n"
              "global linear probe; movement-level held-out test set (11 movements)",
              color=INK, fontsize=12, fontweight="bold", loc="left", pad=14)

# ---- panel 2: per-class recall ----------------------------------------------------------
for c, col in CLASS_COLOR.items():
    ax2.plot(df["layer"], df[f"recall_{c}"], color=col, linewidth=2, marker="o",
             markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=3)

# T/D and S/OTHER end within ~0.01 of each other, so the direct labels are nudged apart
# (and leadered back to their line) rather than left to overlap.
ends = sorted(((df[f"recall_{c}"].iloc[-1], c) for c in CLASS_COLOR), reverse=True)
placed, MIN_GAP = [], 0.055
for yv, c in ends:
    ty = yv
    for py in placed:
        if abs(ty - py) < MIN_GAP:
            ty = py - MIN_GAP
    placed.append(ty)
    ax2.plot([12, 12.55], [yv, ty], color=CLASS_COLOR[c], linewidth=1, alpha=0.55, zorder=2)
    ax2.text(12.7, ty, c, color=CLASS_COLOR[c], fontsize=10, fontweight="bold",
             va="center", ha="left")
ax2.set_ylim(-0.03, 0.80)
ax2.set_ylabel("recall", color=INK_2, fontsize=10)
ax2.set_xlabel("layer  (0 = input embedding, 1–12 = transformer blocks)",
               color=INK_2, fontsize=10)
ax2.set_title("per-class recall", color=INK_2, fontsize=10, loc="left", pad=8)
ax2.set_xticks(range(13))
ax2.set_xlim(-0.4, 13.6)
ax1.set_xlim(-0.4, 13.6)

fig.savefig("results/fig_layer_sweep.png", dpi=200, facecolor=SURFACE, bbox_inches="tight")
print("wrote results/fig_layer_sweep.png")
print(df[["layer", "acc", "gain", "recall_T", "recall_S", "recall_D"]]
      .to_string(index=False))

"""The headline figure: four readouts of harmonic function, each against its random-init control.

Every bar is labelled with its value — two of the palette's hues fall under 3:1 contrast on
this surface, so identity and magnitude must not rest on colour alone.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8984"
GRID = "#e4e3df"
PRE = "#2a78d6"
RND = "#1baf7a"

r4 = json.load(open("results/exp4_mlp.json"))
r5 = json.load(open("results/exp5_predkey.json"))
maj = r4["majority_baseline"]

# Wording tracks the manuscript exactly: no "oracle", no "free"-family word. The routed columns
# are named by which key indexes the decoder, which is the only thing that differs between them.
names = ["global linear\nprobe", "MLP\nprobe",
         "routed by\npredicted key", "routed by\nannotated key"]
pre = [r4["linear_pretrained"], r4["mlp_pretrained"],
       r5["pretrained"]["routed_predicted"], r5["pretrained"]["routed_true"]]
rnd = [r4["linear_random-init"], r4["mlp_random-init"],
       r5["random_init"]["routed_predicted"], r5["random_init"]["routed_true"]]

x = np.arange(len(names))
w = 0.36

fig, ax = plt.subplots(figsize=(9.6, 5.4))
fig.patch.set_facecolor(SURFACE)
ax.set_facecolor(SURFACE)
ax.grid(True, axis="y", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(GRID)
ax.tick_params(colors=INK_2, length=0)

b1 = ax.bar(x - w / 2 - 0.01, pre, w, color=PRE, zorder=3, label="pretrained M2BERT")
b2 = ax.bar(x + w / 2 + 0.01, rnd, w, color=RND, zorder=3, label="random-initialized control")

for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.3f}",
                ha="center", va="bottom", color=INK, fontsize=9.5, fontweight="bold")

for i, (p, q) in enumerate(zip(pre, rnd)):
    ax.annotate(f"gap {p - q:+.3f}", (i, max(p, q) + 0.072), ha="center",
                color=INK_2, fontsize=9)

ax.hlines(maj, -0.6, 3.52, color=INK_MUTED, linewidth=1.5, linestyle=(0, (5, 4)), zorder=2)
ax.text(3.60, maj, f"majority\nbaseline\n{maj:.3f}", color=INK_MUTED, fontsize=8.5,
        va="center", ha="left", linespacing=1.35)

ax.set_xticks(x)
ax.set_xticklabels(names, color=INK_2, fontsize=10)
ax.set_xlim(-0.6, 4.15)
ax.set_ylim(0, 0.98)
ax.set_ylabel("accuracy on 11 held-out movements", color=INK_2, fontsize=10)
ax.set_title("Harmonic function (T/S/D) from M2BERT layer 9\n"
             "chord encoded; key recoverable without pretraining; binding only partial",
             color=INK, fontsize=12, fontweight="bold", loc="left", pad=14)
leg = ax.legend(frameon=False, loc="upper left", fontsize=10, ncol=2, bbox_to_anchor=(0.0, 1.0))
for t in leg.get_texts():
    t.set_color(INK_2)

fig.savefig("results/fig_probes.png", dpi=200, facecolor=SURFACE, bbox_inches="tight")
print("wrote results/fig_probes.png")

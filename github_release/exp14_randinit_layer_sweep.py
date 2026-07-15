"""Experiment 14 (audit item R6) — give the random-initialized control its own layer sweep.

Every gap in the paper compares the pretrained model at layer 9 against the control **also at
layer 9**. But layer 9 was chosen because it is where the *pretrained* model probes best. The
control was never asked where *it* probes best. If the control peaks somewhere else, and higher,
then every reported gap is inflated by an amount nobody has measured.

The audit raised this and it is a fair objection: the comparison is not symmetric. This runs the
control's own 13-layer sweep and reports the gap against the control's *best* layer, not merely
its layer-9 value.

Direction of the risk, stated before running: a stronger control at some other layer would shrink
the function gaps (bad for the paper's positive claims) and would *strengthen* the local-key
finding (the control already beats the pretrained model there).
"""
import json
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "M2BERT")
from data_creation.prepare_data.model import CP

from extract_embed import DICT_PATH, build_model
from keys import note_harmony
from probe_data import CLASSES, DROPPED, baseline, best_layer

SEED = 2021
MAX_LEN = 1024
CACHE = "emb/_randinit_ALL_layers.npy"

movements = sorted(pd.read_csv("aligned_all.csv")["movement"].unique())
meta = pd.concat([note_harmony(mv) for mv in movements], ignore_index=True)
keep = (meta["func"] != DROPPED).to_numpy()

import os

if os.path.exists(CACHE):
    print(f"using cached {CACHE}")
    E = np.load(CACHE, mmap_mode="r")
else:
    print("extracting all 13 layers of the random-initialized control (54 movements) ...",
          flush=True)
    torch.manual_seed(SEED)
    cp = CP(DICT_PATH)
    model, _ = build_model(cp, random_init=True)
    out = []
    for i, mv in enumerate(movements, 1):
        events = cp.extract_events_stretch_to_4_4(f"midi/{mv}.mid")
        words = [[cp.event2word[e.name][f"{e.name} {e.value}"] for e in t] for t in events]
        chunks = []
        with torch.no_grad():
            for s in range(0, len(words), MAX_LEN):
                c = words[s:s + MAX_LEN]
                real = len(c)
                c = c + [cp.pad_word] * (MAX_LEN - real)
                ids = torch.tensor(np.array([c], dtype=np.int64))
                mask = torch.zeros((1, MAX_LEN), dtype=torch.long)
                mask[0, :real] = 1
                hs = model(ids, attn_mask=mask, output_hidden_states=True)["hidden_states"]
                chunks.append(torch.stack(hs, dim=1)[0, :, :real, :].permute(1, 0, 2).numpy())
        out.append(np.concatenate(chunks).astype(np.float32))
        if i % 18 == 0:
            print(f"  {i}/54", flush=True)
    E = np.concatenate(out)
    np.save(CACHE, E)
    print(f"saved {CACHE}  {E.shape}")

assert len(E) == len(keep)
meta = meta[keep].reset_index(drop=True)
y = meta["func"].to_numpy()
test_mv = set(movements[::5])
te = meta["movement"].isin(test_mv).to_numpy()
tr = ~te
maj = baseline(y[te])

PRE = pd.read_csv("results/exp1_layer_sweep.csv")          # pretrained sweep, already computed

print(f"\ntest {int(te.sum())} notes   majority baseline {maj:.3f}\n")
hdr = f"{'layer':>5} | {'pretrained':>10} | {'random-init':>11} | {'gap':>7}"
print(hdr); print("-" * len(hdr))
rows = []
for L in range(13):
    X = np.array(E[:, L, :], dtype=np.float32)[keep] if len(E) != len(meta) else \
        np.array(E[:, L, :], dtype=np.float32)
    sc = StandardScaler().fit(X[tr])
    clf = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(sc.transform(X[tr]), y[tr])
    r = float(clf.score(sc.transform(X[te]), y[te]))
    p = float(PRE.loc[PRE["layer"] == L, "acc"].iloc[0])
    print(f"{L:>5} | {p:>10.3f} | {r:>11.3f} | {p - r:>+7.3f}")
    rows.append(dict(layer=L, pretrained=p, random_init=r, gap=p - r))

df = pd.DataFrame(rows)
best_r = int(df.loc[df["random_init"].idxmax(), "layer"])
best_r_acc = float(df["random_init"].max())
best_p = int(df.loc[df["pretrained"].idxmax(), "layer"])
best_p_acc = float(df["pretrained"].max())

print()
print(f"pretrained  best layer {best_p}  ({best_p_acc:.3f})")
print(f"control     best layer {best_r}  ({best_r_acc:.3f})   [layer 9 value: "
      f"{float(df.loc[df['layer'] == 9, 'random_init'].iloc[0]):.3f}]")
print()
gap_paper = best_p_acc - float(df.loc[df["layer"] == 9, "random_init"].iloc[0])
gap_fair = best_p_acc - best_r_acc
print(f"gap as reported (both at layer 9)        : {gap_paper:+.3f}")
print(f"gap vs the control's OWN best layer      : {gap_fair:+.3f}")
print(f"inflation from the asymmetric comparison : {gap_paper - gap_fair:+.3f}")
print()
if gap_paper - gap_fair < 0.01:
    print("VERDICT: the control's best layer adds essentially nothing. The layer-9-vs-layer-9")
    print("  comparison was not flattering the pretrained model, and the reported gaps stand.")
else:
    print("*** VERDICT: the reported gap is inflated by the asymmetry. The paper must compare")
    print("    against the control's own best layer, and every function gap shrinks. ***")

df.to_csv("results/exp14_randinit_layer_sweep.csv", index=False)
json.dump({"pretrained_best": {"layer": best_p, "acc": best_p_acc},
           "control_best": {"layer": best_r, "acc": best_r_acc},
           "control_at_layer9": float(df.loc[df["layer"] == 9, "random_init"].iloc[0]),
           "gap_as_reported": gap_paper, "gap_vs_control_best": gap_fair,
           "inflation": gap_paper - gap_fair, "layerwise": rows},
          open("results/exp14_randinit_layer_sweep.json", "w"), indent=2)
print("\nsaved results/exp14_randinit_layer_sweep.csv + .json")

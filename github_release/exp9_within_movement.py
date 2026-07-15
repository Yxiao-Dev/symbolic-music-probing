"""The protocol note: what a within-movement split would have reported instead.

The paper contrasts its movement-held-out protocol against the tempting alternative — split one
movement in time and probe across the cut. That alternative inflates accuracy, because train and
test then share a key, a theme, and the same harmonic material; and it selects a different layer.
This script produces the number the paper quotes for that contrast (K.~279, movement 1: layer 3 at
0.821), so the claim has a script behind it rather than an inline computation.

Same labels and class set as everything else (v2, T/S/D, OTHER excluded); the only thing that
changes is the split.
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from keys import note_harmony
from probe_data import DROPPED, baseline

MOVEMENT = "K279-1"
TRAIN_FRACTION = 0.8

h = note_harmony(MOVEMENT)
keep = (h["func"] != DROPPED).to_numpy()
y = h["func"].to_numpy()[keep]
E = np.load(f"emb/{MOVEMENT}_all_layers.npy")[keep]
assert len(E) == len(y)

n = len(y)
cut = int(n * TRAIN_FRACTION)
tr, te = slice(0, cut), slice(cut, n)      # temporal split: the first 80% of the movement trains
maj = baseline(y[te])

print(f"{MOVEMENT}: {n} T/S/D notes   train {cut} / test {n - cut} (temporal split)")
print(f"majority baseline {maj:.3f}\n")
print(f"{'layer':>5} | {'acc':>6}")
print("-" * 15)

rows = []
for L in range(13):
    X = E[:, L, :]
    sc = StandardScaler().fit(X[tr])
    clf = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(sc.transform(X[tr]), y[tr])
    acc = float(clf.score(sc.transform(X[te]), y[te]))
    print(f"{L:>5} | {acc:>6.3f}")
    rows.append(dict(layer=L, acc=acc))

df = pd.DataFrame(rows)
best = int(df.loc[df["acc"].idxmax(), "layer"])
best_acc = float(df["acc"].max())
print(f"\nstrongest layer under a within-movement split: {best} ({best_acc:.3f})")
print("compare: under the movement-held-out protocol the strongest layer is 9, at 0.627.")
print("The within-movement figure is higher AND picks a different layer — which is why the")
print("paper reports and selects only under the held-out protocol.")

df.to_csv("results/exp9_within_movement.csv", index=False)
json.dump({"movement": MOVEMENT, "protocol": "within-movement temporal split (80/20)",
           "labels": "v2, T/S/D, OTHER excluded",
           "n_notes": n, "n_train": cut, "n_test": n - cut, "majority_baseline": maj,
           "best_layer": best, "best_acc": best_acc,
           "layerwise": rows},
          open("results/exp9_within_movement.json", "w"), indent=2)
print("\nsaved results/exp9_within_movement.csv + .json")

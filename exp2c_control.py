"""What is actually pretrained: the chord, or nothing?

An earlier version of this report claimed "the model knows the key (0.758 vs a 0.254 majority
baseline)". That baseline was the wrong floor. A randomly initialised transformer is still a
random feature map over pitch that mixes context through attention — plenty for a linear probe
to read pitch-derived quantities out of. Against the right floor (the same architecture with
random weights) the key claim collapses and the chord claim survives.

The pitch-class row is a sanity floor: pitch is literally an input token, so both columns must
sit at ~1.0. If they don't, the pipeline is broken and nothing else here means anything.
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from probe_data import baseline, best_layer, load

LAYER = best_layer()
meta, X_pre, X_rnd, tr, te = load(LAYER)

targets = {
    "absolute chord root (12-way)": meta["root_pc"].to_numpy(),
    "local key (24-way)": meta["key_id"].to_numpy(),
    "note pitch class (12-way)": (meta["midi"].to_numpy() % 12).astype(float),
}

print(f"layer {LAYER}   task notes = T/S/D only   train {tr.sum()}   test {te.sum()}\n")
print(f"{'target':<30} {'pretrained':>11} {'random-init':>12} {'gap':>8} {'majority':>9}")
print("-" * 76)

res = {}
for name, yt in targets.items():
    ok = ~pd.isna(yt)
    a, b = tr & ok, te & ok
    maj = baseline(yt[b])
    accs = []
    for X in (X_pre, X_rnd):
        sc = StandardScaler().fit(X[a])
        clf = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1)
        clf.fit(sc.transform(X[a]), yt[a])
        accs.append(float(clf.score(sc.transform(X[b]), yt[b])))
    print(f"{name:<30} {accs[0]:>11.3f} {accs[1]:>12.3f} {accs[0] - accs[1]:>+8.3f} {maj:>9.3f}")
    res[name] = {"pretrained": accs[0], "random_init": accs[1],
                 "gap": accs[0] - accs[1], "majority": maj}

print("\nA gap at or below zero means pretraining contributes nothing to that target —")
print("the quantity was already linearly available in a random projection of the notes.")
json.dump({"layer": LAYER, **res}, open("results/exp2c_control.json", "w"), indent=2)
print("\nsaved results/exp2c_control.json")

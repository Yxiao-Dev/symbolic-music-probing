"""Capacity control for 2b: is the per-key probe's number the KEY, or just 22x the parameters?

Fit the same block-diagonal model on a random partition with the same group-size distribution
as the real keys. Same capacity, same group sizes, key information destroyed. If shuffled
grouping also beats the global probe, 2b's gain was capacity and the key story is wrong.

(The other control — running 2b on a random-init *representation* — is in exp4/exp5.)
"""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from probe_data import CLASSES, baseline, best_layer, load, recalls

MIN_TRAIN_PER_KEY = 200
SEED = 2021
LAYER = best_layer()
rng = np.random.default_rng(SEED)

meta, X, _, tr, te = load(LAYER, with_random=False)
y = meta["func"].to_numpy()
maj = baseline(y[te])


def fit_predict(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1)
    clf.fit(sc.transform(Xtr), ytr)
    return clf.predict(sc.transform(Xte))


def block_probe(group):
    pred = np.empty(len(meta), dtype=object)
    fb = fit_predict(X[tr], y[tr], X)
    n_fb = 0
    for g in np.unique(group):
        tr_g, te_g = tr & (group == g), te & (group == g)
        if te_g.sum() == 0:
            continue
        if tr_g.sum() < MIN_TRAIN_PER_KEY or len(np.unique(y[tr_g])) < 2:
            pred[te_g] = fb[te_g]
            n_fb += int(te_g.sum())
            continue
        pred[te_g] = fit_predict(X[tr_g], y[tr_g], X[te_g])
    return pred[te].astype(str), n_fb


real = meta["key_id"].to_numpy().astype(int)
shuf = rng.permutation(real)          # same multiset of labels, no key meaning

print(f"layer {LAYER}   task = T/S/D   majority baseline {maj:.3f}\n")
out = {}
for name, g in [("real local key", real), ("SHUFFLED key (capacity control)", shuf)]:
    pred, n_fb = block_probe(g)
    acc = float((pred == y[te]).mean())
    print(f"--- per-group probe, grouping = {name} ---")
    print(f"  groups: {len(np.unique(g))}   test notes fallen back: {n_fb}")
    print(f"  accuracy {acc:.3f}   ({acc - maj:+.3f} vs majority)")
    r = recalls(y[te], pred)
    for c in CLASSES:
        print(f"    {c:<3} n={int((y[te] == c).sum()):>6}  recall={r[c]:.3f}")
    print()
    out[name] = acc

json.dump({"layer": LAYER, "majority_baseline": maj,
           "per_key_real": out["real local key"],
           "per_key_shuffled": out["SHUFFLED key (capacity control)"]},
          open("results/exp2b_control.json", "w"), indent=2)
print("saved results/exp2b_control.json")

"""Experiment 2 — is the harmony there, and is it just missing a key coordinate system?

  2a  emb + one-hot(local key)        the literal "feed the probe the key" experiment
  2b  one linear probe PER local key   the same information, but as an interaction

2a is expected to do almost nothing, and that is the point: a linear model can only add a
per-key constant, it cannot compute (pitch - tonic) mod 12, which is what a key coordinate
system actually is. 2b supplies exactly that interaction (block-diagonal weights, one block
per key), so it is the real test.

The two controls that make 2b's number mean anything live in exp2b_control.py (capacity:
shuffle the key labels) and exp4/exp5 (representation: run it on random-init vectors).
The auxiliary "does it know the chord / the key" probes live in exp2c_control.py, where they
are properly floored against a random-init model rather than a majority baseline.
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from probe_data import CLASSES, baseline, best_layer, load, recalls

MIN_TRAIN_PER_KEY = 200
LAYER = best_layer()

meta, X, _, tr, te = load(LAYER, with_random=False)
y = meta["func"].to_numpy()
kid = meta["key_id"].to_numpy().astype(int)
maj = baseline(y[te])

print(f"layer {LAYER}   task = T/S/D   train {tr.sum()}   test {te.sum()}")
print(f"majority baseline {maj:.3f}   distinct local keys {len(np.unique(kid))}\n", flush=True)


def fit_predict(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1)
    clf.fit(sc.transform(Xtr), ytr)
    return clf.predict(sc.transform(Xte))


def report(name, pred):
    acc = float((pred == y[te]).mean())
    print(f"--- {name} ---")
    print(f"accuracy {acc:.3f}   ({acc - maj:+.3f} vs majority {maj:.3f})")
    r = recalls(y[te], pred)
    for c in CLASSES:
        print(f"  {c:<3} n={int((y[te] == c).sum()):>6}  recall={r[c]:.3f}")
    print(flush=True)
    return acc, r


res = {}

pred = fit_predict(X[tr], y[tr], X[te])
res["emb_only"] = report("emb only (reference = exp1 at this layer)", pred)

K = np.zeros((len(meta), 24), dtype=np.float32)
K[np.arange(len(meta)), kid] = 1.0
Xk = np.hstack([X, K])
pred = fit_predict(Xk[tr], y[tr], Xk[te])
res["2a_emb_plus_onehot_key"] = report("2a  emb + one-hot(local key)", pred)

fallback = fit_predict(X[tr], y[tr], X)
pred_b = np.empty(len(meta), dtype=object)
n_fb = 0
for k in np.unique(kid):
    tr_k, te_k = tr & (kid == k), te & (kid == k)
    if te_k.sum() == 0:
        continue
    if tr_k.sum() < MIN_TRAIN_PER_KEY or len(np.unique(y[tr_k])) < 2:
        pred_b[te_k] = fallback[te_k]
        n_fb += int(te_k.sum())
        continue
    pred_b[te_k] = fit_predict(X[tr_k], y[tr_k], X[te_k])
res["2b_per_key_probe"] = report(
    f"2b  per-key linear probe (interaction; {n_fb} test notes fell back to the global probe)",
    pred_b[te].astype(str))

json.dump({"layer": LAYER, "majority_baseline": maj,
           **{k: v[0] for k, v in res.items()},
           "recalls": {k: v[1] for k, v in res.items()}},
          open("results/exp2_key.json", "w"), indent=2)
print("saved results/exp2_key.json")

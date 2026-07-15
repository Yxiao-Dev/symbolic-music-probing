"""Experiment 1 — layer-wise probing curve, cross-movement, T/S/D."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from probe_data import CLASSES, all_layers, baseline, recalls

meta, E, tr, te = all_layers()
y = meta["func"].to_numpy()
maj = baseline(y[te])

print(f"task = T/S/D (OTHER residue excluded)")
print(f"train {tr.sum()}   test {te.sum()}   majority baseline {maj:.3f}")
print(f"test distribution: {pd.Series(y[te]).value_counts().to_dict()}\n", flush=True)

hdr = f"{'layer':>5} | {'acc':>6} | {'vs base':>7} | " + " | ".join(f"{c + ' rec':>7}" for c in CLASSES)
print(hdr)
print("-" * len(hdr), flush=True)

rows = []
for L in range(13):
    X = E[:, L, :]
    sc = StandardScaler().fit(X[tr])
    clf = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1)
    clf.fit(sc.transform(X[tr]), y[tr])
    pred = clf.predict(sc.transform(X[te]))
    acc = float((pred == y[te]).mean())
    rec = recalls(y[te], pred)
    print(f"{L:>5} | {acc:>6.3f} | {acc - maj:>+7.3f} | "
          + " | ".join(f"{rec[c]:>7.3f}" for c in CLASSES), flush=True)
    rows.append(dict(layer=L, acc=acc, majority_baseline=maj, gain=acc - maj,
                     **{f"recall_{c}": rec[c] for c in CLASSES}))

df = pd.DataFrame(rows)
df.to_csv("results/exp1_layer_sweep.csv", index=False)
best = int(df.loc[df["acc"].idxmax(), "layer"])
print(f"\nbest layer: {best}  (acc {df['acc'].max():.3f})")
json.dump({"best_layer": best}, open("results/exp1_best_layer.json", "w"))
print("saved results/exp1_layer_sweep.csv")

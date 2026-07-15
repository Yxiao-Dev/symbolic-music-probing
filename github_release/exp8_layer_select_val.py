"""Layer selection on validation movements, not on the test set.

exp1 swept all 13 layers on the TEST movements and picked the best. That is selection on the
evaluation set — a leak, small but real, and a reviewer caught it. The layer must be chosen on
data the test set never sees.

Selection here uses the same 8 validation movements already carved out of the 43 training
movements for the MLP's width search, so no new partition is introduced. The probe is fit on
the remaining 35 inner-training movements and scored on those 8; the test movements are not
touched at any point.

If this picks layer 9 anyway, every number in the paper stands and the fix is a methodological
one. If it picks a different layer, the headline table has to be recomputed at that layer.
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from probe_data import all_layers, baseline

meta, E, tr, te = all_layers()
y = meta["func"].to_numpy()

movements = sorted(meta["movement"].unique())
test_mv = set(movements[::5])
train_mv = [m for m in movements if m not in test_mv]
val_mv = set(train_mv[::5][:8])                       # same 8 as exp4's width search
val = meta["movement"].isin(val_mv).to_numpy()
inner = tr & ~val

print(f"inner-train {inner.sum()} notes ({len(train_mv) - len(val_mv)} movements)")
print(f"validation  {val.sum()} notes ({len(val_mv)} movements): {sorted(val_mv)}")
print(f"test        {te.sum()} notes ({len(test_mv)} movements) — NOT TOUCHED\n", flush=True)

maj_val = baseline(y[val])
maj_te = baseline(y[te])
print(f"{'layer':>5} | {'val acc':>8} | {'test acc':>8}   (test shown for reference only —")
print(f"{'':>5} | {'(SELECTS)':>8} | {'(reports)':>8}    it plays no part in the choice)")
print("-" * 46)

rows = []
for L in range(13):
    X = E[:, L, :]
    sc = StandardScaler().fit(X[inner])
    clf = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(sc.transform(X[inner]), y[inner])
    v = float(clf.score(sc.transform(X[val]), y[val]))
    # refit on all 43 training movements to report what that layer would score on test
    sc2 = StandardScaler().fit(X[tr])
    clf2 = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(sc2.transform(X[tr]), y[tr])
    t = float(clf2.score(sc2.transform(X[te]), y[te]))
    print(f"{L:>5} | {v:>8.3f} | {t:>8.3f}")
    rows.append(dict(layer=L, val_acc=v, test_acc=t))

df = pd.DataFrame(rows)
best_val = int(df.loc[df["val_acc"].idxmax(), "layer"])
best_test = int(df.loc[df["test_acc"].idxmax(), "layer"])
print()
print(f"layer selected on VALIDATION : {best_val}  (val {df['val_acc'].max():.3f}, "
      f"test {float(df.loc[df['layer'] == best_val, 'test_acc'].iloc[0]):.3f})")
print(f"layer that maximizes TEST    : {best_test}  (the old, leaky choice)")
print()
if best_val == best_test:
    print("SAME LAYER — the leak had no effect on which layer was chosen; every reported")
    print("number stands, and the fix is purely methodological.")
else:
    print("*** DIFFERENT LAYER — the headline table must be recomputed at layer "
          f"{best_val}. ***")

df.to_csv("results/exp8_layer_select_val.csv", index=False)
json.dump({"best_layer_validation": best_val, "best_layer_test_leaky": best_test,
           "same": best_val == best_test,
           "val_movements": sorted(val_mv), "majority_val": maj_val, "majority_test": maj_te},
          open("results/exp8_layer_select_val.json", "w"), indent=2)
print("\nsaved results/exp8_layer_select_val.csv + .json")

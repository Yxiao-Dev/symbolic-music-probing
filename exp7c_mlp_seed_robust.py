"""Is "predicted-key routing beats the MLP" an artifact of which MLP seed we happened to report?

The paper quotes MLP = 0.703. Across five initialization seeds the MLP spans 0.703-0.717, and
0.703 is the *lowest* of them — the seed that was fixed for width selection. Quoting the gap to
routing (+0.032) from that seed alone flatters the claim.

So recompute the paired bootstrap of (predicted-key routing - MLP) once per MLP seed. If the
interval excludes zero for every seed, including the MLP's best, the ordering is a property of
the readouts and not of the draw. If it does not, the claim has to be weakened.
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from probe_data import CLASSES, best_layer, load

SEEDS = [2021, 2022, 2023, 2024, 2025]
B = 4000
MIN_TRAIN_PER_KEY = 200
LAYER = best_layer()
rng = np.random.default_rng(2021)

meta, X, _, tr, te = load(LAYER, with_random=False)
y = meta["func"].to_numpy()
kid = meta["key_id"].to_numpy().astype(int)
test_mv = meta.loc[te, "movement"].to_numpy()
movements = sorted(set(test_mv))
by_mv = {mv: np.where(test_mv == mv)[0] for mv in movements}

sc = StandardScaler().fit(X[tr])
Xs = sc.transform(X)

# predicted-key routed decoder (deterministic)
key_pred = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(Xs[tr], kid[tr]).predict(Xs)
fb = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(Xs[tr], y[tr]).predict(Xs)
probes = {}
for k in np.unique(kid[tr]):
    m = tr & (kid == k)
    if m.sum() >= MIN_TRAIN_PER_KEY and len(np.unique(y[m])) >= 2:
        probes[k] = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(Xs[m], y[m])
idx = np.where(te)[0]
routed = np.empty(len(idx), dtype=object)
for k in np.unique(key_pred[idx]):
    sel = key_pred[idx] == k
    routed[sel] = probes[k].predict(Xs[idx[sel]]) if k in probes else fb[idx[sel]]
c_routed = (routed.astype(str) == y[te]).astype(np.float64)
print(f"predicted-key routed decoder: {c_routed.mean():.3f}  (deterministic, no seed)\n")

CODE = {c: i for i, c in enumerate(CLASSES)}
DEC = np.array(CLASSES)
yi = np.array([CODE[c] for c in y])

picks = [rng.choice(movements, size=len(movements), replace=True) for _ in range(B)]
boot_idx = [np.concatenate([by_mv[mv] for mv in p]) for p in picks]

print(f"{'MLP seed':>9} | {'MLP acc':>8} | {'routing - MLP':>13} | {'95% CI of the difference':>26} | zero?")
print("-" * 82)
rows = []
for s in SEEDS:
    m = MLPClassifier(hidden_layer_sizes=(512,), alpha=1e-4, max_iter=200, random_state=s,
                      early_stopping=True, n_iter_no_change=8).fit(Xs[tr], yi[tr])
    c_mlp = (DEC[m.predict(Xs[te])] == y[te]).astype(np.float64)
    d = np.array([c_routed[i].mean() - c_mlp[i].mean() for i in boot_idx])
    lo, hi = np.percentile(d, [2.5, 97.5])
    excl = "excludes 0" if not (lo <= 0 <= hi) else "*** INCLUDES 0 ***"
    print(f"{s:>9} | {c_mlp.mean():>8.3f} | {c_routed.mean() - c_mlp.mean():>+13.3f} | "
          f"[{lo:>+7.3f}, {hi:>+7.3f}]{'':>7} | {excl}")
    rows.append(dict(mlp_seed=s, mlp_acc=float(c_mlp.mean()),
                     diff=float(c_routed.mean() - c_mlp.mean()),
                     ci_lo=float(lo), ci_hi=float(hi), excludes_zero=not (lo <= 0 <= hi)))

df = pd.DataFrame(rows)
print()
print(f"MLP across seeds: {df['mlp_acc'].mean():.3f} +/- {df['mlp_acc'].std(ddof=1):.3f} "
      f"(min {df['mlp_acc'].min():.3f}, max {df['mlp_acc'].max():.3f})")
print(f"routing - MLP   : {df['diff'].min():+.3f} (worst case, MLP's best seed) to "
      f"{df['diff'].max():+.3f} (best case)")
print(f"CI excludes zero for {int(df['excludes_zero'].sum())}/{len(df)} seeds")

df.to_csv("results/exp7c_mlp_seed_robust.csv", index=False)
json.dump({"layer": LAYER, "B": B, "routed_predicted_key": float(c_routed.mean()),
           "per_seed": rows,
           "mlp_mean": float(df["mlp_acc"].mean()), "mlp_sd": float(df["mlp_acc"].std(ddof=1)),
           "all_seeds_exclude_zero": bool(df["excludes_zero"].all())},
          open("results/exp7c_mlp_seed_robust.json", "w"), indent=2)
print("\nsaved results/exp7c_mlp_seed_robust.csv + .json")

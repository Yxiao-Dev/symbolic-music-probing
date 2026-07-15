"""Paired bootstrap for the composition baseline.

exp10 put the composition baseline at 0.721, against 0.735 for the predicted-key routed decoder
and 0.627 for the global linear probe. Two comparisons decide how the paper reads:

  composition vs routed-by-predicted-key (-0.014)
      If this interval contains zero, a lookup table over the model's own two predictions is
      statistically indistinguishable from a decoder that reads the whole representation with a
      key supplied — the strongest available statement that the components suffice.

  composition vs the global linear probe (+0.094)
      If this interval excludes zero, discarding all 768 dimensions and keeping only two probe
      outputs BEATS reading the representation linearly. That is the sharpest form of the claim
      that the failure is compositional rather than informational.

Same movement-level bootstrap as everything else.
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from probe_data import CLASSES, baseline, best_layer, load

B = 4000
MIN_TRAIN_PER_KEY = 200
LAYER = best_layer()
rng = np.random.default_rng(2021)

meta, X, _, tr, te = load(LAYER, with_random=False)
y = meta["func"].to_numpy()
kid = meta["key_id"].to_numpy().astype(int)
root = meta["root_pc"].to_numpy().astype(int)
maj = baseline(y[te])

sc = StandardScaler().fit(X[tr])
Xs = sc.transform(X)


def fitp(target):
    return LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(Xs[tr], target[tr]).predict(Xs)


root_hat = fitp(root).astype(int)
key_hat = fitp(kid).astype(int)
g_lin = fitp(y)

# composition rule, fit on train
deg = lambda r, k: ((r - k // 2) % 12, k % 2)
d_tr, m_tr = deg(root[tr], kid[tr])
tab = pd.DataFrame({"d": d_tr, "m": m_tr, "y": y[tr]})
G = {(int(d), int(m)): grp["y"].value_counts().idxmax() for (d, m), grp in tab.groupby(["d", "m"])}
fb = pd.Series(y[tr]).value_counts().idxmax()
d_all, m_all = deg(root_hat, key_hat)
comp = np.array([G.get((int(a), int(b)), fb) for a, b in zip(d_all, m_all)])

# predicted-key routed decoder
probes = {}
for k in np.unique(kid[tr]):
    msk = tr & (kid == k)
    if msk.sum() >= MIN_TRAIN_PER_KEY and len(np.unique(y[msk])) >= 2:
        probes[k] = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(Xs[msk], y[msk])
idx = np.where(te)[0]
routed = np.empty(len(idx), dtype=object)
for k in np.unique(key_hat[idx]):
    s = key_hat[idx] == k
    routed[s] = probes[k].predict(Xs[idx[s]]) if k in probes else g_lin[idx[s]]
routed = routed.astype(str)

correct = {
    "composition g(r-hat, k-hat)": (comp[te] == y[te]).astype(float),
    "routed by predicted key": (routed == y[te]).astype(float),
    "global linear probe": (g_lin[te] == y[te]).astype(float),
}
for n, c in correct.items():
    print(f"  {n:<32} {c.mean():.3f}")

test_mv = meta.loc[te, "movement"].to_numpy()
movements = sorted(set(test_mv))
by = {m: np.where(test_mv == m)[0] for m in movements}
names = list(correct)
C = np.vstack([correct[n] for n in names])
boot = np.empty((B, len(names)))
for b in range(B):
    pick = rng.choice(movements, len(movements), replace=True)
    i = np.concatenate([by[m] for m in pick])
    boot[b] = C[:, i].mean(1)

print("\n" + "=" * 88)
print(f"{'comparison':<52} {'diff':>7}  {'95% CI':>18}  zero?")
print("-" * 88)
rows = []
for a, b in [("composition g(r-hat, k-hat)", "routed by predicted key"),
             ("composition g(r-hat, k-hat)", "global linear probe")]:
    ia, ib = names.index(a), names.index(b)
    d = boot[:, ia] - boot[:, ib]
    lo, hi = np.percentile(d, [2.5, 97.5])
    inc = lo <= 0 <= hi
    print(f"{a + '  vs  ' + b:<52} {C[ia].mean() - C[ib].mean():>+7.3f}  "
          f"[{lo:>+6.3f}, {hi:>+6.3f}]  {'INCLUDES 0' if inc else 'excludes 0'}")
    rows.append(dict(A=a, B=b, diff=float(C[ia].mean() - C[ib].mean()),
                     lo=float(lo), hi=float(hi), includes_zero=bool(inc)))

print()
if rows[0]["includes_zero"]:
    print("READING: the composition baseline is statistically indistinguishable from the routed")
    print("  decoder. A lookup table over the model's own root and key predictions does as well")
    print("  as a decoder that reads all 768 dimensions with a key supplied.")
else:
    print("READING: the composition baseline is significantly below the routed decoder; the")
    print("  routed decoder extracts more than r-hat and k-hat jointly carry.")
if not rows[1]["includes_zero"] and rows[1]["diff"] > 0:
    print("  And it BEATS the global linear probe on the full representation: discarding all 768")
    print("  dimensions in favour of two probe outputs plus a hand-written rule is an improvement.")

json.dump({"layer": LAYER, "B": B,
           "acc": {n: float(c.mean()) for n, c in correct.items()},
           "paired": rows},
          open("results/exp10b_composition_ci.json", "w"), indent=2)
print("\nsaved results/exp10b_composition_ci.json")

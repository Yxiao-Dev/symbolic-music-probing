"""Experiment 7 — confidence intervals for every headline number, and for the comparisons.

Reviewer's point: several load-bearing gaps are small (local key 0.761 vs 0.812; predicted-key
routing 0.735 vs MLP 0.703) and are reported as bare point estimates.

Two things are computed, and the difference between them matters:

  * MARGINAL CIs — bootstrap each readout's accuracy separately. This is what "report a CI"
    usually means, and it is what the reviewer asked for.
  * PAIRED CIs on the DIFFERENCE — resample movements once per replicate and recompute BOTH
    readouts on the same resampled notes, then take the difference. This is the statistic that
    actually answers "is A better than B", and it is the one to quote.

They can disagree, and when they do the paired one is right. Two marginal CIs can overlap while
the paired difference excludes zero, because both readouts are evaluated on the *same* notes and
their errors are strongly correlated; judging significance by eyeballing marginal overlap is a
known way to under-report real effects. Both are reported so the paper can say so explicitly.

Resampling is over the 11 test MOVEMENTS, not over notes. Notes within a movement share a key,
a theme, and long runs of the same chord label; resampling them independently would treat ~21k
correlated notes as ~21k independent draws and produce intervals far too narrow. The movement is
the unit that was actually sampled from the population of Mozart movements.

The probes are fit once (logistic regression with lbfgs is deterministic); seed sensitivity is a
separate axis, handled in exp7b_seeds.py.
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from probe_data import CLASSES, baseline, best_layer, load

B = 4000
SEED = 2021
MIN_TRAIN_PER_KEY = 200
LAYER = best_layer()
rng = np.random.default_rng(SEED)

meta, X_pre, X_rnd, tr, te = load(LAYER)
y = meta["func"].to_numpy()
kid = meta["key_id"].to_numpy().astype(int)
root = meta["root_pc"].to_numpy()
pc = (meta["midi"].to_numpy() % 12).astype(float)
maj = baseline(y[te])

test_mv = meta.loc[te, "movement"].to_numpy()
movements = sorted(set(test_mv))
print(f"layer {LAYER}   test notes {te.sum()}   test movements {len(movements)}")
print(f"majority baseline {maj:.3f}   bootstrap replicates {B}\n", flush=True)


def fit(Xtr, ytr):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(sc.transform(Xtr), ytr)
    return lambda Z: clf.predict(sc.transform(Z))


def per_key_predictions(X, target, route_key=None, partition_key=None):
    """One decoder per key.

    `partition_key` defines the training partitions; `route_key` decides which decoder scores a
    given test note. They differ only for predicted-key routing, where training legitimately uses
    the annotated key (it is known at training time) but test notes are routed by the model's own
    estimate. For the capacity control the SAME shuffled labels must define both — shuffling only
    the routing would measure "send each note to an arbitrary decoder", which is a different and
    much worse thing.
    """
    pk = kid if partition_key is None else partition_key
    rk = pk if route_key is None else route_key
    sc = StandardScaler().fit(X[tr])
    Xs = sc.transform(X)
    fb = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(Xs[tr], target[tr]).predict(Xs)
    probes = {}
    for k in np.unique(pk[tr]):
        m = tr & (pk == k)
        if m.sum() >= MIN_TRAIN_PER_KEY and len(np.unique(target[m])) >= 2:
            probes[k] = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(Xs[m], target[m])
    idx = np.where(te)[0]
    pred = np.empty(len(idx), dtype=object)
    for k in np.unique(rk[idx]):
        sel = rk[idx] == k
        pred[sel] = probes[k].predict(Xs[idx[sel]]) if k in probes else fb[idx[sel]]
    return pred.astype(str)


# ---- fit every readout once, keep a per-test-note correctness vector ---------------------
print("fitting readouts ...", flush=True)
correct = {}

# function readouts, pretrained
g_pre = fit(X_pre[tr], y[tr])
correct["linear (pretrained)"] = g_pre(X_pre[te]) == y[te]

K = np.zeros((len(meta), 24), dtype=np.float32)
K[np.arange(len(meta)), kid] = 1.0
Xk = np.hstack([X_pre, K])
correct["additive key one-hot"] = fit(Xk[tr], y[tr])(Xk[te]) == y[te]

key_pred_pre = fit(X_pre[tr], kid[tr])(X_pre)
correct["routed by predicted key"] = per_key_predictions(X_pre, y, key_pred_pre) == y[te]
correct["routed by true key"] = per_key_predictions(X_pre, y) == y[te]

shuf = rng.permutation(kid)          # same label multiset, no key meaning; used for BOTH roles
correct["capacity control (shuffled key)"] = \
    per_key_predictions(X_pre, y, partition_key=shuf) == y[te]

# function readouts, random-init control
correct["linear (random-init)"] = fit(X_rnd[tr], y[tr])(X_rnd[te]) == y[te]
correct["routed by true key (random-init)"] = per_key_predictions(X_rnd, y) == y[te]
key_pred_rnd = fit(X_rnd[tr], kid[tr])(X_rnd)
correct["routed by predicted key (random-init)"] = \
    per_key_predictions(X_rnd, y, key_pred_rnd) == y[te]

# attribution targets
for name, X in [("pretrained", X_pre), ("random-init", X_rnd)]:
    correct[f"chord root ({name})"] = fit(X[tr], root[tr])(X[te]) == root[te]
    correct[f"local key ({name})"] = fit(X[tr], kid[tr])(X[te]) == kid[te]
    correct[f"pitch class ({name})"] = fit(X[tr], pc[tr])(X[te]) == pc[te]

# the MLP is refit across seeds in exp7b; here one seed enters the bootstrap
from sklearn.neural_network import MLPClassifier
CODE = {c: i for i, c in enumerate(CLASSES)}
DEC = np.array(CLASSES)
yi = np.array([CODE[c] for c in y])
for name, X in [("MLP (pretrained)", X_pre), ("MLP (random-init)", X_rnd)]:
    sc = StandardScaler().fit(X[tr])
    m = MLPClassifier(hidden_layer_sizes=(512,), alpha=1e-4, max_iter=200, random_state=SEED,
                      early_stopping=True, n_iter_no_change=8).fit(sc.transform(X[tr]), yi[tr])
    correct[name] = DEC[m.predict(sc.transform(X[te]))] == y[te]

# ---- movement-level bootstrap ------------------------------------------------------------
by_mv = {mv: np.where(test_mv == mv)[0] for mv in movements}
names = list(correct)
C = np.vstack([correct[n].astype(np.float64) for n in names])          # (n_readouts, n_notes)

boot = np.empty((B, len(names)))
for b in range(B):
    pick = rng.choice(movements, size=len(movements), replace=True)
    idx = np.concatenate([by_mv[mv] for mv in pick])
    boot[b] = C[:, idx].mean(axis=1)

point = C.mean(axis=1)
lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)

print("\n" + "=" * 84)
print(f"MARGINAL 95% CIs  (movement-level bootstrap, B={B})")
print("=" * 84)
print(f"{'readout':<40} {'acc':>6}  {'95% CI':>16}  {'width':>6}")
print("-" * 84)
rows = []
for i, n in enumerate(names):
    print(f"{n:<40} {point[i]:>6.3f}  [{lo[i]:.3f}, {hi[i]:.3f}]  {hi[i] - lo[i]:>6.3f}")
    rows.append(dict(readout=n, acc=point[i], ci_lo=lo[i], ci_hi=hi[i], ci_width=hi[i] - lo[i]))
pd.DataFrame(rows).to_csv("results/exp7_bootstrap_marginal.csv", index=False)

# ---- paired differences ------------------------------------------------------------------
PAIRS = [
    ("chord root (pretrained)", "chord root (random-init)"),
    ("local key (pretrained)", "local key (random-init)"),
    ("linear (pretrained)", "linear (random-init)"),
    ("MLP (pretrained)", "MLP (random-init)"),
    ("routed by true key", "routed by true key (random-init)"),
    ("routed by predicted key", "routed by predicted key (random-init)"),
    ("MLP (pretrained)", "linear (pretrained)"),
    ("routed by predicted key", "linear (pretrained)"),
    ("routed by predicted key", "MLP (pretrained)"),
    ("routed by true key", "routed by predicted key"),
    ("routed by true key", "MLP (pretrained)"),
    ("routed by true key", "capacity control (shuffled key)"),
    ("routed by true key", "routed by true key (random-init)"),
    ("additive key one-hot", "linear (pretrained)"),
]

print("\n" + "=" * 100)
print("PAIRED 95% CIs on the DIFFERENCE  (same resampled movements for both readouts)")
print("=" * 100)
print(f"{'A':<28} {'B':<34} {'A-B':>7}  {'95% CI':>18}  {'P(diff<=0)':>10}")
print("-" * 100)
prows = []
for a, b in PAIRS:
    ia, ib = names.index(a), names.index(b)
    d = boot[:, ia] - boot[:, ib]
    dl, dh = np.percentile(d, [2.5, 97.5])
    p = float((d <= 0).mean())
    excl = "" if dl <= 0 <= dh else "  *"
    print(f"{a:<28} {b:<34} {point[ia] - point[ib]:>+7.3f}  "
          f"[{dl:>+6.3f}, {dh:>+6.3f}]  {p:>10.4f}{excl}")
    prows.append(dict(A=a, B=b, diff=point[ia] - point[ib], ci_lo=dl, ci_hi=dh,
                      p_diff_le_0=p, excludes_zero=not (dl <= 0 <= dh)))
pd.DataFrame(prows).to_csv("results/exp7_bootstrap_paired.csv", index=False)
print("\n  * = the 95% CI of the difference excludes zero")
print("  P(diff<=0) is the bootstrap mass at or below zero (one-sided); it is NOT a p-value")
print("    from a null model, only the fraction of resamples in which A failed to beat B.")

json.dump({"layer": LAYER, "B": B, "n_test_movements": len(movements),
           "majority_baseline": maj,
           "marginal": {n: dict(acc=point[i], lo=lo[i], hi=hi[i]) for i, n in enumerate(names)},
           "paired": prows},
          open("results/exp7_bootstrap.json", "w"), indent=2, default=float)
print("\nsaved results/exp7_bootstrap_marginal.csv + _paired.csv + .json")

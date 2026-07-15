"""Experiment 7b — seed sensitivity, the variance the bootstrap cannot see.

The movement bootstrap resamples the evaluation set. It says nothing about variance from the
random choices *inside* the pipeline, and three of those choices carry real weight:

  * the random-initialized control's WEIGHTS. Every "gap over control" in the paper is a
    difference against one particular random draw. If a different draw scores differently, the
    gap moves. This is the seed that matters most and the one most often left unexamined.
  * the MLP's initialization.
  * the permutation used by the capacity control.

The linear probes themselves are deterministic (lbfgs), so they contribute no seed variance and
appear here only through the representations they are fit on.
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from probe_data import CLASSES, best_layer, load

SEEDS = [2021, 2022, 2023, 2024, 2025]
MIN_TRAIN_PER_KEY = 200
LAYER = best_layer()

meta, X_pre, _, tr, te = load(LAYER, with_random=False)
y = meta["func"].to_numpy()
kid = meta["key_id"].to_numpy().astype(int)
root = meta["root_pc"].to_numpy()
pc = (meta["midi"].to_numpy() % 12).astype(float)

CODE = {c: i for i, c in enumerate(CLASSES)}
DEC = np.array(CLASSES)
yi = np.array([CODE[c] for c in y])


def acc(X, target):
    sc = StandardScaler().fit(X[tr])
    clf = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(sc.transform(X[tr]), target[tr])
    return float(clf.score(sc.transform(X[te]), target[te]))


def per_key_acc(X, partition_key, route_key=None):
    rk = partition_key if route_key is None else route_key
    sc = StandardScaler().fit(X[tr])
    Xs = sc.transform(X)
    fb = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(Xs[tr], y[tr]).predict(Xs)
    probes = {}
    for k in np.unique(partition_key[tr]):
        m = tr & (partition_key == k)
        if m.sum() >= MIN_TRAIN_PER_KEY and len(np.unique(y[m])) >= 2:
            probes[k] = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(Xs[m], y[m])
    idx = np.where(te)[0]
    pred = np.empty(len(idx), dtype=object)
    for k in np.unique(rk[idx]):
        sel = rk[idx] == k
        pred[sel] = probes[k].predict(Xs[idx[sel]]) if k in probes else fb[idx[sel]]
    return float((pred.astype(str) == y[te]).mean())


def mlp_acc(X, seed):
    sc = StandardScaler().fit(X[tr])
    m = MLPClassifier(hidden_layer_sizes=(512,), alpha=1e-4, max_iter=200, random_state=seed,
                      early_stopping=True, n_iter_no_change=8).fit(sc.transform(X[tr]), yi[tr])
    return float((DEC[m.predict(sc.transform(X[te]))] == y[te]).mean())


def summarize(name, vals):
    v = np.array(vals)
    print(f"{name:<44} {v.mean():.3f} +/- {v.std(ddof=1):.3f}   "
          f"[{v.min():.3f}, {v.max():.3f}]   {list(np.round(v, 3))}")
    return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)),
                min=float(v.min()), max=float(v.max()), values=[float(x) for x in v])


out = {}
print("=" * 110)
print("A. RANDOM-INITIALIZED CONTROL: 5 independent weight draws (seeds 2021-2025)")
print("=" * 110)
print(f"{'quantity':<44} {'mean +/- sd':>14}   {'range':>16}   values")
print("-" * 110)

# the cached random-init tensors span the whole corpus; probe_data.load() already dropped the
# OTHER residue from X_pre and meta, so the same mask has to be applied here or the rows misalign
keep = (pd.read_csv("aligned_all.csv")["func"] != "OTHER").to_numpy()
assert keep.sum() == len(meta)

rnd = {}
for s in SEEDS:
    suf = "" if s == 2021 else f"_s{s}"
    E = np.load(f"emb/_randinit_layer{LAYER}_all{suf}.npy")
    assert len(E) == len(keep), f"seed {s}: {len(E)} rows vs {len(keep)}"
    rnd[s] = E[keep]

for label, fn in [
    ("linear (func)", lambda X: acc(X, y)),
    ("MLP (func, probe seed 2021)", lambda X: mlp_acc(X, 2021)),
    ("routed by true key (func)", lambda X: per_key_acc(X, kid)),
    ("chord root", lambda X: acc(X, root)),
    ("local key", lambda X: acc(X, kid)),
    ("pitch class", lambda X: acc(X, pc)),
]:
    out[f"randinit::{label}"] = summarize(label, [fn(rnd[s]) for s in SEEDS])

print()
print("=" * 110)
print("B. PRETRAINED MODEL: probe-side seeds only (the representation is fixed)")
print("=" * 110)
print(f"{'quantity':<44} {'mean +/- sd':>14}   {'range':>16}   values")
print("-" * 110)
out["pretrained::MLP"] = summarize("MLP (5 init seeds)", [mlp_acc(X_pre, s) for s in SEEDS])
cap = []
for s in SEEDS:
    g = np.random.default_rng(s).permutation(kid)
    cap.append(per_key_acc(X_pre, g))
out["pretrained::capacity_control"] = summarize("capacity control (5 shuffle seeds)", cap)
print("\n(linear, additive-key, and both routed decoders are deterministic given the "
      "representation:\n no seed enters them, so they have zero seed variance.)")

print()
print("=" * 110)
print("C. THE GAPS THAT MATTER, recomputed per random-init seed")
print("=" * 110)
print(f"{'gap':<44} {'mean +/- sd':>14}   {'range':>16}   values")
print("-" * 110)
pre_lin = acc(X_pre, y)
pre_mlp_2021 = mlp_acc(X_pre, 2021)
pre_root = acc(X_pre, root)
pre_key = acc(X_pre, kid)
pre_routed = per_key_acc(X_pre, kid)
for label, pre_val, fn in [
    ("chord root: pretrained - control", pre_root, lambda X: acc(X, root)),
    ("local key: pretrained - control", pre_key, lambda X: acc(X, kid)),
    ("linear func: pretrained - control", pre_lin, lambda X: acc(X, y)),
    ("MLP func: pretrained - control", pre_mlp_2021, lambda X: mlp_acc(X, 2021)),
    ("routed func: pretrained - control", pre_routed, lambda X: per_key_acc(X, kid)),
]:
    out[f"gap::{label}"] = summarize(label, [pre_val - fn(rnd[s]) for s in SEEDS])

json.dump({"layer": LAYER, "seeds": SEEDS, **out},
          open("results/exp7b_seeds.json", "w"), indent=2)
print("\nsaved results/exp7b_seeds.json")

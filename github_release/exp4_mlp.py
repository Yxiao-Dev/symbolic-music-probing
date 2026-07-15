"""Experiment 4 — is the binding there non-linearly, and the linear probe just can't read it?

An MLP is a strong probe — strong enough to find structure in nearly anything. So every
condition is run twice: on the pretrained representation, and on a random-init model of the
same architecture fed the same MIDI. The gap between those columns is the only thing that says
anything about pretraining.

Model selection never touches the test movements: hidden sizes are chosen on 8 validation
movements carved out of the 43 training movements, then the winner is refit on all 43.
"""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from probe_data import CLASSES, baseline, best_layer, load, recalls

SEED = 2021
MIN_TRAIN_PER_KEY = 200
HIDDEN = [(256,), (512,), (512, 256)]
LAYER = best_layer()

meta, X_pre, X_rnd, tr, te = load(LAYER)
y = meta["func"].to_numpy()
kid = meta["key_id"].to_numpy().astype(int)
maj = baseline(y[te])

movements = sorted(meta["movement"].unique())
test_mv = set(movements[::5])
train_mv = [m for m in movements if m not in test_mv]
val_mv = set(train_mv[::5][:8])                 # 8 of the 43, for model selection only
val = meta["movement"].isin(val_mv).to_numpy()
inner = tr & ~val

print(f"layer {LAYER}   task = T/S/D   train {tr.sum()} (inner {inner.sum()} / val {val.sum()})"
      f"   test {te.sum()}")
print(f"majority baseline {maj:.3f}")
print(f"validation movements: {sorted(val_mv)}\n", flush=True)

# sklearn 1.6's MLPClassifier crashes on string labels when early_stopping=True (its internal
# scorer calls np.isnan on the predicted labels). Feed it integers and map back.
CODE = {c: i for i, c in enumerate(CLASSES)}
DECODE = np.array(CLASSES)
y_int = np.array([CODE[c] for c in y])


def linear(X, tag):
    sc = StandardScaler().fit(X[tr])
    clf = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(sc.transform(X[tr]), y[tr])
    pred = clf.predict(sc.transform(X[te]))
    acc = float((pred == y[te]).mean())
    print(f"  linear      {tag:<12} acc {acc:.3f}", flush=True)
    return acc, recalls(y[te], pred)


def per_key(X, tag):
    sc = StandardScaler().fit(X[tr])
    Xs = sc.transform(X)
    fb = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(Xs[tr], y[tr]).predict(Xs)
    pred = np.empty(len(meta), dtype=object)
    for k in np.unique(kid):
        tr_k, te_k = tr & (kid == k), te & (kid == k)
        if te_k.sum() == 0:
            continue
        if tr_k.sum() < MIN_TRAIN_PER_KEY or len(np.unique(y[tr_k])) < 2:
            pred[te_k] = fb[te_k]
            continue
        pred[te_k] = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1) \
            .fit(Xs[tr_k], y[tr_k]).predict(Xs[te_k])
    pred = pred[te].astype(str)
    acc = float((pred == y[te]).mean())
    print(f"  per-key     {tag:<12} acc {acc:.3f}", flush=True)
    return acc, recalls(y[te], pred)


def mlp(X, tag):
    sc = StandardScaler().fit(X[inner])
    Xi, Xv = sc.transform(X[inner]), sc.transform(X[val])
    best, best_val = None, -1
    for h in HIDDEN:
        m = MLPClassifier(hidden_layer_sizes=h, alpha=1e-4, max_iter=200, random_state=SEED,
                          early_stopping=True, n_iter_no_change=8).fit(Xi, y_int[inner])
        v = float(m.score(Xv, y_int[val]))
        print(f"    [select] hidden={str(h):<12} val acc {v:.3f}", flush=True)
        if v > best_val:
            best, best_val = h, v
    sc = StandardScaler().fit(X[tr])
    m = MLPClassifier(hidden_layer_sizes=best, alpha=1e-4, max_iter=200, random_state=SEED,
                      early_stopping=True, n_iter_no_change=8).fit(sc.transform(X[tr]), y_int[tr])
    pred = DECODE[m.predict(sc.transform(X[te]))]
    acc = float((pred == y[te]).mean())
    print(f"  MLP         {tag:<12} acc {acc:.3f}   (hidden={best}, val {best_val:.3f})",
          flush=True)
    return acc, recalls(y[te], pred), best


res = {}
for tag, X in [("pretrained", X_pre), ("random-init", X_rnd)]:
    print(f"--- {tag} ---", flush=True)
    res[f"linear_{tag}"] = linear(X, tag)
    res[f"perkey_{tag}"] = per_key(X, tag)
    a, r, h = mlp(X, tag)
    res[f"mlp_{tag}"] = (a, r)
    res[f"mlp_{tag}_hidden"] = str(h)
    print(flush=True)

print("=" * 62)
print(f"{'probe':<22} {'pretrained':>11} {'random-init':>12} {'gap':>7}")
print("-" * 62)
for name, key in [("linear", "linear"), ("MLP", "mlp"), ("per-key linear", "perkey")]:
    p, q = res[f"{key}_pretrained"][0], res[f"{key}_random-init"][0]
    print(f"{name:<22} {p:>11.3f} {q:>12.3f} {p - q:>+7.3f}")
print("-" * 62)
print(f"{'majority baseline':<22} {maj:>11.3f} {maj:>12.3f}\n")
print("per-class recall (pretrained):")
for name, key in [("linear", "linear"), ("MLP", "mlp"), ("per-key", "perkey")]:
    r = res[f"{key}_pretrained"][1]
    print("  " + f"{name:<9}" + "  ".join(f"{c}={r[c]:.3f}" for c in CLASSES))

json.dump({"layer": LAYER, "majority_baseline": maj,
           **{k: v[0] for k, v in res.items() if isinstance(v, tuple)},
           "recalls": {k: v[1] for k, v in res.items() if isinstance(v, tuple)},
           "mlp_hidden_pretrained": res["mlp_pretrained_hidden"],
           "mlp_hidden_random-init": res["mlp_random-init_hidden"]},
          open("results/exp4_mlp.json", "w"), indent=2)
print("\nsaved results/exp4_mlp.json")

"""Experiment 5 — split the linear->oracle gap into "not knowing the key" vs "the wrong readout".

exp2 handed the probe the ground-truth local key and watched func jump. But ground truth is a
gift the model never gets: it has to infer the key from the music, imperfectly. So how much of
that jump is really available, and how much was a free lunch from the oracle?

    global linear                 the baseline readout
      |  <- gain from routing at all, using a key the model actually infers
    predicted-key routing         what the representation can really deliver
      |  <- cost of the key probe's own errors
    true-key routing (oracle)     exp2b's number

Everything repeats on the random-init control: per-key blocking alone lifts a random
representation (key-conditional class priors), and that lift must be subtracted before any of
this means anything.
"""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from probe_data import CLASSES, baseline, best_layer, load, recalls

MIN_TRAIN_PER_KEY = 200
LAYER = best_layer()

meta, X_pre, X_rnd, tr, te = load(LAYER)
y = meta["func"].to_numpy()
kid = meta["key_id"].to_numpy().astype(int)
maj = baseline(y[te])

print(f"layer {LAYER}   task = T/S/D   train {tr.sum()}   test {te.sum()}   baseline {maj:.3f}\n",
      flush=True)


def fit_predict(Xtr, ytr, Xte):
    clf = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1)
    clf.fit(Xtr, ytr)
    return clf.predict(Xte)


def run(X, tag):
    sc = StandardScaler().fit(X[tr])
    Xs = sc.transform(X)

    g_pred = fit_predict(Xs[tr], y[tr], Xs)
    acc_global = float((g_pred[te] == y[te]).mean())

    key_pred = fit_predict(Xs[tr], kid[tr], Xs)          # the key the model can actually infer
    acc_key = float((key_pred[te] == kid[te]).mean())

    probes = {}
    for k in np.unique(kid[tr]):
        m = tr & (kid == k)
        if m.sum() >= MIN_TRAIN_PER_KEY and len(np.unique(y[m])) >= 2:
            probes[k] = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(Xs[m], y[m])

    def route(route_key):
        idx = np.where(te)[0]
        pred = np.empty(len(idx), dtype=object)
        rk = route_key[idx]
        n_fb = 0
        for k in np.unique(rk):
            sel = rk == k
            if k in probes:
                pred[sel] = probes[k].predict(Xs[idx[sel]])
            else:
                pred[sel] = g_pred[idx[sel]]
                n_fb += int(sel.sum())
        return pred.astype(str), n_fb

    p_pred, fb_p = route(key_pred)
    p_true, fb_t = route(kid)
    acc_pred = float((p_pred == y[te]).mean())
    acc_true = float((p_true == y[te]).mean())

    print(f"--- {tag} ---")
    print(f"  key probe (24-way)           acc {acc_key:.3f}")
    print(f"  global linear                acc {acc_global:.3f}")
    print(f"  routed by PREDICTED key      acc {acc_pred:.3f}   ({fb_p} notes fell back)")
    print(f"  routed by TRUE key (oracle)  acc {acc_true:.3f}   ({fb_t} notes fell back)")
    print(f"     readout-form gain   (predicted - global)  : {acc_pred - acc_global:+.3f}")
    print(f"     key-uncertainty cost (oracle - predicted) : {acc_true - acc_pred:+.3f}")
    for nm, p in [("global", g_pred[te]), ("pred-key", p_pred), ("true-key", p_true)]:
        r = recalls(y[te], np.asarray(p, dtype=str))
        print("     " + f"{nm:<9}" + "  ".join(f"{c}={r[c]:.3f}" for c in CLASSES))
    print(flush=True)
    return dict(key_probe=acc_key, global_linear=acc_global, routed_predicted=acc_pred,
                routed_true=acc_true, fallback_predicted=fb_p, fallback_true=fb_t,
                recalls={"global": recalls(y[te], g_pred[te]),
                         "predicted": recalls(y[te], p_pred),
                         "true": recalls(y[te], p_true)})


res = {"layer": LAYER, "majority_baseline": maj}
res["pretrained"] = run(X_pre, "pretrained")
res["random_init"] = run(X_rnd, "random-init control")

p, q = res["pretrained"], res["random_init"]
print("=" * 74)
print(f"{'condition':<29} {'pretrained':>11} {'random-init':>12} {'gap':>8}")
print("-" * 74)
for name, k in [("key probe (24-way)", "key_probe"), ("global linear", "global_linear"),
                ("routed by predicted key", "routed_predicted"),
                ("routed by TRUE key (oracle)", "routed_true")]:
    print(f"{name:<29} {p[k]:>11.3f} {q[k]:>12.3f} {p[k] - q[k]:>+8.3f}")
print("-" * 74)
print(f"{'majority baseline':<29} {maj:>11.3f} {maj:>12.3f}\n")
print("decomposition (pretrained):")
print(f"  global linear                                      {p['global_linear']:.3f}")
print(f"  + routed by the key the model itself infers    ->  {p['routed_predicted']:.3f}  "
      f"({p['routed_predicted'] - p['global_linear']:+.3f})")
print(f"  + handed the true key (oracle)                 ->  {p['routed_true']:.3f}  "
      f"({p['routed_true'] - p['routed_predicted']:+.3f})")

json.dump(res, open("results/exp5_predkey.json", "w"), indent=2)
print("\nsaved results/exp5_predkey.json")

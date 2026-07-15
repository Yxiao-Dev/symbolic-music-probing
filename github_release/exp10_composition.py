"""Experiment 10 — the composition baseline: are the *components* good enough?

The paper's story is "the model encodes the chord and the key but does not compose them into a
key-relative function". That story has an obvious test we had not run:

    take the model's OWN predicted root (r-hat) and OWN predicted key (k-hat), compose them by
    hand into a scale degree, and apply the composition rule g. How well does that do?

  * If g(r-hat, k-hat) lands near the predicted-key routing figure (0.735), the components carry
    enough information and what is missing really is the composition step.
  * If it lands well below, the components are individually decodable but jointly too noisy, and
    "the model has the parts but not the binding" overstates what we can support.

Three reference points make the number readable:
  g(r_true, k_true)   the rule's ceiling — how far scale degree determines function at all
  g(r-hat,  k_true)   root error only
  g(r_true, k-hat)    key error only

g itself is a lookup table over (scale degree, mode), fit by majority vote on the TRAINING notes
only. It is the composition rule, not a probe: it sees no representation.
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from probe_data import CLASSES, baseline, best_layer, load, recalls

LAYER = best_layer()
meta, X, _, tr, te = load(LAYER, with_random=False)
y = meta["func"].to_numpy()
kid = meta["key_id"].to_numpy().astype(int)          # 0..23 = tonic_pc * 2 + is_minor
root = meta["root_pc"].to_numpy().astype(int)        # absolute chord root, 0..11
maj = baseline(y[te])

print(f"layer {LAYER}   train {tr.sum()}   test {te.sum()}   majority baseline {maj:.3f}\n")


def fit_predict(target):
    sc = StandardScaler().fit(X[tr])
    clf = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(sc.transform(X[tr]), target[tr])
    return clf.predict(sc.transform(X))


# the two component probes, exactly as reported in the paper
root_hat = fit_predict(root).astype(int)
key_hat = fit_predict(kid).astype(int)
print(f"component probes:  root {float((root_hat[te] == root[te]).mean()):.3f}   "
      f"key {float((key_hat[te] == kid[te]).mean()):.3f}")


def degree_mode(r, k):
    """(scale degree, mode) — the composition. k is a key_id: tonic_pc*2 + is_minor."""
    tonic, minor = k // 2, k % 2
    return (r - tonic) % 12, minor


# ---- g: the composition rule, fit on TRAINING notes by majority vote ---------------------
deg_tr, mode_tr = degree_mode(root[tr], kid[tr])
g = {}
tab = pd.DataFrame({"deg": deg_tr, "mode": mode_tr, "y": y[tr]})
for (d, m), grp in tab.groupby(["deg", "mode"]):
    g[(int(d), int(m))] = grp["y"].value_counts().idxmax()
fallback = pd.Series(y[tr]).value_counts().idxmax()
print(f"composition rule g: {len(g)} (degree, mode) buckets fit on training notes; "
      f"unseen buckets -> {fallback}\n")


def apply_g(r, k):
    d, m = degree_mode(r, k)
    return np.array([g.get((int(dd), int(mm)), fallback) for dd, mm in zip(d, m)])


conditions = [
    ("g(true root, true key)   — the rule's ceiling", root, kid),
    ("g(pred root, true key)   — root error only", root_hat, kid),
    ("g(true root, pred key)   — key error only", root, key_hat),
    ("g(pred root, pred key)   — THE COMPOSITION BASELINE", root_hat, key_hat),
]

print("=" * 78)
print(f"{'condition':<48} {'acc':>6}  {'vs base':>8}")
print("-" * 78)
res = {}
for name, r, k in conditions:
    pred = apply_g(r, k)[te]
    acc = float((pred == y[te]).mean())
    print(f"{name:<48} {acc:>6.3f}  {acc - maj:>+8.3f}")
    res[name] = dict(acc=acc, recalls=recalls(y[te], pred))
print("-" * 78)
print(f"{'reference: global linear probe on h':<48} {0.627:>6.3f}")
print(f"{'reference: predicted-key routed decoder':<48} {0.735:>6.3f}")
print(f"{'reference: annotated-key routed decoder':<48} {0.812:>6.3f}")

comp = res["g(pred root, pred key)   — THE COMPOSITION BASELINE"]["acc"]
print()
print("READING:")
print(f"  composition baseline = {comp:.3f}")
print(f"  vs predicted-key routing (0.735): {comp - 0.735:+.3f}")
print(f"  vs global linear on h    (0.627): {comp - 0.627:+.3f}")
if comp >= 0.735 - 0.02:
    print("  -> The components suffice. What the model fails to do is COMPOSE them:")
    print("     a hand-written rule over its own two predictions matches a decoder that")
    print("     reads the representation with the key supplied.")
else:
    print("  -> The components do NOT suffice on their own. The composed prediction falls")
    print("     short of the routed decoder, so the routed decoder is extracting more from")
    print("     the representation than r-hat and k-hat jointly carry. The claim 'the parts")
    print("     are there, only the binding is missing' OVERSTATES what this supports.")

print("\nper-class recall:")
for name in res:
    r = res[name]["recalls"]
    print(f"  {name[:34]:<34} " + "  ".join(f"{c}={r[c]:.3f}" for c in CLASSES))

json.dump({"layer": LAYER, "majority_baseline": maj,
           "root_probe_acc": float((root_hat[te] == root[te]).mean()),
           "key_probe_acc": float((key_hat[te] == kid[te]).mean()),
           "n_g_buckets": len(g),
           "conditions": {k: v for k, v in res.items()},
           "reference_linear": 0.627, "reference_routed_predicted": 0.735,
           "reference_routed_true": 0.812},
          open("results/exp10_composition.json", "w"), indent=2)
print("\nsaved results/exp10_composition.json")

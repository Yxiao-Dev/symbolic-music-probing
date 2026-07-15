"""Experiment 17 — does the pattern replicate in a second pretrained model?

The paper's three findings are properties of one checkpoint. This asks whether they are properties
of the model family: a 12-layer BERT over the same CP tokenization, independently pretrained.

Read midibert_probe.py first for what this model is and, importantly, what it is not: the official
MidiBERT-Piano weights are no longer downloadable (the Google Drive folder 404s from every
endpoint), and the checkpoint used here is an independently pretrained MidiBERT-architecture model
from a HuggingFace mirror, distinguishable from the release by its Pitch vocabulary (130 vs. 88)
and its BERT vocab_size (800 vs. the default 30522). It is a genuine pretrained model; it is not
the published one, and nothing here is claimed about the published one.

Protocol is identical to the M2BERT suite, with one correction applied from the outset: the probing
layer is chosen on the eight validation movements, never on the test set. (For M2BERT this was
retrofitted; see Sec. 4.3 of the paper.)

The three findings under test:
  1. chord root is much more decodable after pretraining than from a random-init control
  2. local key is NOT -- the random control matches or beats the pretrained model
  3. key-relative function is poorly exposed to a global linear readout, and key-conditioned
     routing recovers far more
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from keys import note_harmony
from probe_data import CLASSES, DROPPED, baseline, recalls

MIN_TRAIN_PER_KEY = 200

movements = sorted(pd.read_csv("aligned_all.csv")["movement"].unique())
meta = pd.concat([note_harmony(mv) for mv in movements], ignore_index=True)
keep = (meta["func"] != DROPPED).to_numpy()

E = np.load("emb/_midibert_all_layers.npy", mmap_mode="r")
R = np.load("emb/_midibert_randinit_all_layers.npy", mmap_mode="r")
assert len(E) == len(keep)

meta = meta[keep].reset_index(drop=True)
y = meta["func"].to_numpy()
kid = meta["key_id"].to_numpy().astype(int)
root = meta["root_pc"].to_numpy().astype(int)
pc = (meta["midi"].to_numpy() % 12).astype(float)

test_mv = set(movements[::5])
train_mv = [m for m in movements if m not in test_mv]
val_mv = set(train_mv[::5][:8])
te = meta["movement"].isin(test_mv).to_numpy()
tr = ~te
val = meta["movement"].isin(val_mv).to_numpy()
inner = tr & ~val
maj = baseline(y[te])


def layer(A, L):
    return np.array(A[:, L, :], dtype=np.float32)[keep]


def fit(X, target, mtr, mte):
    sc = StandardScaler().fit(X[mtr])
    clf = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(sc.transform(X[mtr]), target[mtr])
    return clf.predict(sc.transform(X[mte])), clf, sc


print("=" * 78)
print("MidiBERT (independently pretrained, NOT the published checkpoint)")
print("=" * 78)
print(f"train {tr.sum()}  (inner {inner.sum()} / val {val.sum()})   test {te.sum()}")
print(f"majority baseline {maj:.3f}\n")

# ---- layer selection ON VALIDATION, never on test ----------------------------------------
print("layer selection on the eight validation movements (test never consulted):")
best, best_v = None, -1
for L in range(13):
    X = layer(E, L)
    p, _, _ = fit(X, y, inner, val)
    v = float((p == y[val]).mean())
    if v > best_v:
        best, best_v = L, v
    print(f"  layer {L:>2}: val {v:.3f}")
print(f"\n>>> selected layer {best} (validation accuracy {best_v:.3f})\n", flush=True)

X = layer(E, best)
Xr = layer(R, best)

# ---- the three findings -------------------------------------------------------------------
res = {}
print("=" * 78)
print(f"ATTRIBUTION at layer {best}")
print("=" * 78)
print(f"{'target':<30} {'pretrained':>11} {'random-init':>12} {'gap':>8} {'majority':>9}")
print("-" * 78)
for name, target in [("absolute chord root (12-way)", root),
                     ("local key (24-way)", kid),
                     ("note pitch class (floor)", pc)]:
    ok = ~pd.isna(target)
    a, b = tr & ok, te & ok
    m = baseline(target[b])
    accs = []
    for Z in (X, Xr):
        p, _, _ = fit(Z, target, a, b)
        accs.append(float((p == target[b]).mean()))
    print(f"{name:<30} {accs[0]:>11.3f} {accs[1]:>12.3f} {accs[0] - accs[1]:>+8.3f} {m:>9.3f}")
    res[name] = dict(pretrained=accs[0], random_init=accs[1], gap=accs[0] - accs[1], majority=m)

print()
print("=" * 78)
print(f"T/S/D FUNCTION at layer {best}")
print("=" * 78)


def routed(Z, route):
    sc = StandardScaler().fit(Z[tr])
    Zs = sc.transform(Z)
    fb = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(Zs[tr], y[tr]).predict(Zs)
    P = {}
    for k in np.unique(kid[tr]):
        m = tr & (kid == k)
        if m.sum() >= MIN_TRAIN_PER_KEY and len(np.unique(y[m])) >= 2:
            P[k] = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(Zs[m], y[m])
    out = np.array(fb, dtype=object)
    for k in np.unique(route):
        s = route == k
        if k in P:
            out[s] = P[k].predict(Zs[s])
    return out.astype(str)


print(f"{'readout':<34} {'pretrained':>11} {'random-init':>12} {'gap':>8}")
print("-" * 78)
rows = []
lin_p, _, _ = fit(X, y, tr, te)
lin_r, _, _ = fit(Xr, y, tr, te)
a1, a2 = float((lin_p == y[te]).mean()), float((lin_r == y[te]).mean())
print(f"{'global linear probe':<34} {a1:>11.3f} {a2:>12.3f} {a1 - a2:>+8.3f}")
rows.append(("global linear probe", a1, a2))

kh_p = fit(X, kid, tr, np.ones(len(y), bool))[0].astype(int)
kh_r = fit(Xr, kid, tr, np.ones(len(y), bool))[0].astype(int)
for nm, route_p, route_r in [("routed by predicted key", kh_p, kh_r),
                             ("routed by annotated key", kid, kid)]:
    p = routed(X, route_p)[te]
    q = routed(Xr, route_r)[te]
    b1, b2 = float((p == y[te]).mean()), float((q == y[te]).mean())
    print(f"{nm:<34} {b1:>11.3f} {b2:>12.3f} {b1 - b2:>+8.3f}")
    rows.append((nm, b1, b2))
print("-" * 78)
print(f"{'majority-class baseline':<34} {maj:>11.3f} {maj:>12.3f}")

print("\nper-class recall (pretrained, global linear):", recalls(y[te], lin_p))

print()
print("=" * 78)
print("DOES THE PATTERN REPLICATE?")
print("=" * 78)
r_root = res["absolute chord root (12-way)"]
r_key = res["local key (24-way)"]
lin = rows[0]
rt = rows[2]
f1 = r_root["gap"] > 0.10
f2 = r_key["gap"] <= 0.02
f3 = (rt[1] - lin[1]) > 0.10
print(f"  1. chord root much more decodable after pretraining : "
      f"{'YES' if f1 else 'NO':<4} (gap {r_root['gap']:+.3f})")
print(f"  2. local key NOT better than the random control     : "
      f"{'YES' if f2 else 'NO':<4} (gap {r_key['gap']:+.3f})")
print(f"  3. key-conditioned routing >> global linear readout : "
      f"{'YES' if f3 else 'NO':<4} ({lin[1]:.3f} -> {rt[1]:.3f}, {rt[1] - lin[1]:+.3f})")
print()
n = sum([f1, f2, f3])
print(f"  {n}/3 of M2BERT's findings replicate in this second pretrained model.")

json.dump({"model": "MidiBERT architecture, independently pretrained (HF KooNakata mirror)",
           "NOT": "the published MidiBERT-Piano checkpoint -- official weights are 404",
           "selected_layer": best, "validation_accuracy": best_v,
           "majority_baseline": maj,
           "attribution": res,
           "function": [dict(readout=a, pretrained=b, random_init=c, gap=b - c) for a, b, c in rows],
           "replicates": {"root_gap": bool(f1), "key_no_gap": bool(f2), "routing_gain": bool(f3)}},
          open("results/exp17_midibert.json", "w"), indent=2)
print("\nsaved results/exp17_midibert.json")

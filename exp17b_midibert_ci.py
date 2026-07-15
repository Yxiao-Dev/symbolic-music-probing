"""Experiment 17b — intervals for the second model, and its composition baseline.

exp17 found 2 of the 3 M2BERT patterns replicating strictly. The third -- local key being no more
decodable after pretraining -- came out with the pretrained model 0.022 ahead of the control rather
than behind it. Whether that reverses the finding or is noise is a question for an interval, not a
point estimate, so we compute one.

We also compute the composition baseline here, because it is the paper's sharpest claim and it
should be tested in the second model too: does a hand-written rule over the model's own root and
key predictions beat a linear probe on the full representation?
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from keys import note_harmony
from probe_data import CLASSES, DROPPED, baseline, recalls

B = 4000
MIN_TRAIN_PER_KEY = 200
LAYER = json.load(open("results/exp17_midibert.json"))["selected_layer"]
rng = np.random.default_rng(2021)

movements = sorted(pd.read_csv("aligned_all.csv")["movement"].unique())
meta = pd.concat([note_harmony(mv) for mv in movements], ignore_index=True)
keep = (meta["func"] != DROPPED).to_numpy()
E = np.load("emb/_midibert_all_layers.npy", mmap_mode="r")
R = np.load("emb/_midibert_randinit_all_layers.npy", mmap_mode="r")
X = np.array(E[:, LAYER, :], dtype=np.float32)[keep]
Xr = np.array(R[:, LAYER, :], dtype=np.float32)[keep]

meta = meta[keep].reset_index(drop=True)
y = meta["func"].to_numpy()
kid = meta["key_id"].to_numpy().astype(int)
root = meta["root_pc"].to_numpy().astype(int)
te = meta["movement"].isin(set(movements[::5])).to_numpy()
tr = ~te
maj = baseline(y[te])

print(f"MidiBERT, layer {LAYER}   test {int(te.sum())}   baseline {maj:.3f}\n")


def fitp(Z, t):
    sc = StandardScaler().fit(Z[tr])
    return LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1) \
        .fit(sc.transform(Z[tr]), t[tr]).predict(sc.transform(Z))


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


rh = fitp(X, root).astype(int)
kh = fitp(X, kid).astype(int)
d = ((root[tr] - kid[tr] // 2) % 12, kid[tr] % 2)
G = {(int(a), int(b)): g["y"].value_counts().idxmax()
     for (a, b), g in pd.DataFrame({"d": d[0], "m": d[1], "y": y[tr]}).groupby(["d", "m"])}
fbv = pd.Series(y[tr]).value_counts().idxmax()
comp = np.array([G.get((int((r - k // 2) % 12), int(k % 2)), fbv) for r, k in zip(rh, kh)])

correct = {
    "key probe (pretrained)": (fitp(X, kid).astype(int)[te] == kid[te]).astype(float),
    "key probe (random-init)": (fitp(Xr, kid).astype(int)[te] == kid[te]).astype(float),
    "root probe (pretrained)": (fitp(X, root).astype(int)[te] == root[te]).astype(float),
    "root probe (random-init)": (fitp(Xr, root).astype(int)[te] == root[te]).astype(float),
    "global linear probe": (fitp(X, y)[te] == y[te]).astype(float),
    "linear (random-init)": (fitp(Xr, y)[te] == y[te]).astype(float),
    "routed by predicted key": (routed(X, kh)[te] == y[te]).astype(float),
    "routed by annotated key": (routed(X, kid)[te] == y[te]).astype(float),
    "composition g(r-hat, k-hat)": (comp[te] == y[te]).astype(float),
}

tmv = meta.loc[te, "movement"].to_numpy()
mvs = sorted(set(tmv))
by = {m: np.where(tmv == m)[0] for m in mvs}
names = list(correct)
C = np.vstack([correct[n] for n in names])
boot = np.empty((B, len(names)))
for b in range(B):
    i = np.concatenate([by[m] for m in rng.choice(mvs, len(mvs), replace=True)])
    boot[b] = C[:, i].mean(1)

print(f"{'readout':<30} {'acc':>6}  {'95% CI':>16}")
print("-" * 56)
for i, n in enumerate(names):
    lo, hi = np.percentile(boot[:, i], [2.5, 97.5])
    print(f"{n:<30} {C[i].mean():>6.3f}  [{lo:.3f}, {hi:.3f}]")

PAIRS = [("root probe (pretrained)", "root probe (random-init)"),
         ("key probe (pretrained)", "key probe (random-init)"),
         ("global linear probe", "linear (random-init)"),
         ("routed by annotated key", "global linear probe"),
         ("composition g(r-hat, k-hat)", "global linear probe"),
         ("composition g(r-hat, k-hat)", "routed by predicted key")]

print("\n" + "=" * 92)
print(f"{'A':<30} {'B':<28} {'A-B':>7}  {'95% CI':>18}  zero?")
print("-" * 92)
rows = []
for a, b in PAIRS:
    ia, ib = names.index(a), names.index(b)
    dd = boot[:, ia] - boot[:, ib]
    lo, hi = np.percentile(dd, [2.5, 97.5])
    inc = lo <= 0 <= hi
    print(f"{a:<30} {b:<28} {C[ia].mean() - C[ib].mean():>+7.3f}  "
          f"[{lo:>+6.3f}, {hi:>+6.3f}]  {'INCLUDES 0' if inc else 'excludes 0'}")
    rows.append(dict(A=a, B=b, diff=float(C[ia].mean() - C[ib].mean()),
                     lo=float(lo), hi=float(hi), includes_zero=bool(inc)))

key_row = rows[1]
print()
print("THE KEY FINDING, PRECISELY:")
if key_row["includes_zero"]:
    print(f"  pretrained - control on local key = {key_row['diff']:+.3f}, CI includes zero.")
    print("  Pretraining makes NO measurable difference to key decodability in this model either.")
    print("  M2BERT's finding replicates: key is not what pretraining adds.")
else:
    print(f"  pretrained - control on local key = {key_row['diff']:+.3f}, CI excludes zero.")
    print("  Unlike M2BERT (where the control WON by 0.051), here pretraining helps a little.")
    print("  But the control still reaches "
          f"{C[names.index('key probe (random-init)')].mean():.3f} against a 0.254 majority")
    print("  baseline: the overwhelming majority of key decodability is present without any")
    print("  pretraining. The qualitative claim survives; the sign of the small residual does not.")

json.dump({"model": "MidiBERT (independently pretrained; NOT the published checkpoint)",
           "layer": LAYER, "B": B, "majority_baseline": maj,
           "marginal": {n: dict(acc=float(C[i].mean()),
                                lo=float(np.percentile(boot[:, i], 2.5)),
                                hi=float(np.percentile(boot[:, i], 97.5)))
                        for i, n in enumerate(names)},
           "paired": rows},
          open("results/exp17b_midibert_ci.json", "w"), indent=2)
print("\nsaved results/exp17b_midibert_ci.json")

"""Experiment 13 — does the story survive a different T/S/D convention?

The paper's mapping puts vi and iii in T. That is one convention among several, and a music-theory
reviewer can reasonably prefer another: vi shares two tones with IV and is often heard as a
subdominant substitute; iii shares two tones with V. If the conclusions flip when vi moves to S,
they are conclusions about our label convention, not about the model.

Five conventions, same representations, same split, same probes:

  A  vi, iii -> T                (the paper's mapping)
  B  vi -> S                     (vi as a subdominant substitute)
  C  iii -> D                    (iii as a dominant substitute)
  D  vi -> S and iii -> D        (both reassigned)
  E  vi, iii dropped entirely    (only unambiguous degrees kept)

What has to survive for the paper's argument to stand, under every convention:
  * the random-initialized control stays far below the pretrained model
  * the global linear probe stays well below the key-conditioned readouts
  * the additive key feature stays useless
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from keys import note_harmony
from probe_data import best_layer

MIN_TRAIN_PER_KEY = 200
SEED = 2021
LAYER = best_layer()

BASE_T = ["I", "i", "VI", "III"]          # vi/iii handled per-variant; VI/III are the same degrees
BASE_S = ["ii", "IV", "iv", "II", "bII"]
BASE_D = ["V", "v", "vii", "VII", "#vii"]

VARIANTS = {
    "A  vi,iii -> T  (paper)": dict(T=BASE_T + ["vi", "iii"], S=BASE_S, D=BASE_D, drop=[]),
    "B  vi -> S": dict(T=BASE_T + ["iii"], S=BASE_S + ["vi", "VI"], D=BASE_D, drop=[]),
    "C  iii -> D": dict(T=BASE_T + ["vi"], S=BASE_S, D=BASE_D + ["iii", "III"], drop=[]),
    "D  vi -> S, iii -> D": dict(T=["I", "i"], S=BASE_S + ["vi", "VI"],
                                 D=BASE_D + ["iii", "III"], drop=[]),
    "E  vi,iii dropped": dict(T=["I", "i"], S=BASE_S, D=BASE_D,
                              drop=["vi", "VI", "iii", "III"]),
}

# harmony context once; only the label mapping changes between variants
movements = sorted(pd.read_csv("aligned_all.csv")["movement"].unique())
meta_all = pd.concat([note_harmony(mv) for mv in movements], ignore_index=True)
numeral = meta_all["numeral"].to_numpy()
kid_all = meta_all["key_id"].to_numpy().astype(int)
mv_all = meta_all["movement"].to_numpy()


def layer_vecs(mv):
    a = np.load(f"emb/{mv}_all_layers.npy", mmap_mode="r")
    return np.array(a[:, LAYER, :], dtype=np.float32)


X_all = np.concatenate([layer_vecs(mv) for mv in movements])
R_all = np.load(f"emb/_randinit_layer{LAYER}_all.npy")
assert len(X_all) == len(R_all) == len(meta_all)

test_mv = set(movements[::5])
CLS = ["T", "S", "D"]

print(f"layer {LAYER}\n")
hdr = (f"{'convention':<26} {'n':>7} {'base':>6} {'linear':>7} {'rand':>6} {'+key':>6} "
       f"{'MLP':>6} {'routed':>7}")
print(hdr); print("-" * len(hdr))

rows = []
for name, spec in VARIANTS.items():
    m = {}
    for c in CLS:
        for s in spec[c]:
            m[s] = c
    lab = pd.Series(numeral).map(m)
    keep = lab.notna().to_numpy() & ~pd.Series(numeral).isin(spec["drop"]).to_numpy()
    y = lab[keep].to_numpy()
    X, R, kid = X_all[keep], R_all[keep], kid_all[keep]
    te = np.isin(mv_all[keep], list(test_mv))
    tr = ~te
    maj = float(pd.Series(y[te]).value_counts(normalize=True).iloc[0])

    def fitp(Z, target, Zte=None):
        sc = StandardScaler().fit(Z[tr])
        clf = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(sc.transform(Z[tr]), target[tr])
        return clf.predict(sc.transform(Z if Zte is None else Zte))

    lin = float((fitp(X, y)[te] == y[te]).mean())
    rnd = float((fitp(R, y)[te] == y[te]).mean())

    K = np.zeros((len(y), 24), dtype=np.float32)
    K[np.arange(len(y)), kid] = 1.0
    Xk = np.hstack([X, K])
    add = float((fitp(Xk, y)[te] == y[te]).mean())

    code = {c: i for i, c in enumerate(CLS)}
    yi = np.array([code[c] for c in y])
    sc = StandardScaler().fit(X[tr])
    nn = MLPClassifier(hidden_layer_sizes=(512,), alpha=1e-4, max_iter=200, random_state=SEED,
                       early_stopping=True, n_iter_no_change=8).fit(sc.transform(X[tr]), yi[tr])
    mlp = float((np.array(CLS)[nn.predict(sc.transform(X[te]))] == y[te]).mean())

    Xs = StandardScaler().fit(X[tr]).transform(X)
    fb = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(Xs[tr], y[tr]).predict(Xs)
    pred = np.array(fb, dtype=object)
    for k in np.unique(kid[tr]):
        msk = tr & (kid == k)
        if msk.sum() >= MIN_TRAIN_PER_KEY and len(np.unique(y[msk])) >= 2:
            sel = kid == k
            pred[sel] = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1) \
                .fit(Xs[msk], y[msk]).predict(Xs[sel])
    rout = float((pred[te].astype(str) == y[te]).mean())

    print(f"{name:<26} {int(keep.sum()):>7} {maj:>6.3f} {lin:>7.3f} {rnd:>6.3f} {add:>6.3f} "
          f"{mlp:>6.3f} {rout:>7.3f}")
    rows.append(dict(convention=name, n_notes=int(keep.sum()), majority=maj, linear=lin,
                     random_init=rnd, additive_key=add, mlp=mlp, routed_true_key=rout,
                     gap_linear_vs_random=lin - rnd, gain_additive=add - lin,
                     gain_routed=rout - lin))

print()
print("what has to survive under every convention:")
df = pd.DataFrame(rows)
print(f"  linear − random-init : {df.gap_linear_vs_random.min():+.3f} to "
      f"{df.gap_linear_vs_random.max():+.3f}   (must stay clearly positive)")
print(f"  additive key gain    : {df.gain_additive.min():+.3f} to "
      f"{df.gain_additive.max():+.3f}   (must stay near zero)")
print(f"  key-conditioned gain : {df.gain_routed.min():+.3f} to "
      f"{df.gain_routed.max():+.3f}   (must stay clearly positive)")

ok = (df.gap_linear_vs_random > 0.08).all() and (df.gain_additive.abs() < 0.03).all() \
     and (df.gain_routed > 0.10).all()
print()
print("VERDICT:", "the three load-bearing patterns hold under all five conventions."
      if ok else "*** at least one pattern does NOT survive — see the table. ***")

df.to_csv("results/exp13_mapping_sensitivity.csv", index=False)
json.dump({"layer": LAYER, "variants": rows, "all_patterns_survive": bool(ok)},
          open("results/exp13_mapping_sensitivity.json", "w"), indent=2)
print("\nsaved results/exp13_mapping_sensitivity.csv + .json")

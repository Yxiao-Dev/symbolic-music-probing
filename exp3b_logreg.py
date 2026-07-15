"""Guard against the obvious objection to exp3's null result.

exp3 found no benefit from 12-key augmentation — but it had to use SGD to fit ~900k rows, and
SGD's own no-augmentation baseline sits below the LogisticRegression number everything else in
the report is quoted against. A skeptic would say the test simply lacked power.

So: run LogisticRegression — the same optimiser as exp1 — on augmented training sets small
enough to fit, and see whether key diversity helps *it*.

  A  the original training notes, one key each        (must reproduce exp1)
  B  the same N, sampled uniformly across 12 keys     (same size, 12x key variety)
  C  3x N, sampled across 12 keys                     (more data AND more keys)

If key diversity is what the probe lacks, B beats A at identical sample size. If data is what
it lacks, C beats B. If neither moves, the ceiling is the linear probe itself.
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from keys import note_harmony
from probe_data import CLASSES, DROPPED, baseline, best_layer, recalls

SEED = 2021
LAYER = best_layer()
SHIFTS = list(range(-5, 7))
rng = np.random.default_rng(SEED)

movements = sorted(pd.read_csv("aligned_all.csv")["movement"].unique())
test_mv = set(movements[::5])
train_mv = [m for m in movements if m not in test_mv]

keep, labels = {}, {}
for mv in movements:
    h = note_harmony(mv)
    keep[mv] = (h["func"] != DROPPED).to_numpy()
    labels[mv] = h["func"].to_numpy()[keep[mv]]

n_train = sum(int(keep[mv].sum()) for mv in train_mv)
y_te = np.concatenate([labels[mv] for mv in sorted(test_mv)])
maj = baseline(y_te)


def layer_vecs(mv):
    a = np.load(f"emb/{mv}_all_layers.npy", mmap_mode="r")
    return np.array(a[:, LAYER, :], dtype=np.float32)


# exp3 wrote one full pass over train_mv per shift, movements in the same order every time
Xaug = np.load("emb/_exp3_aug_train.npy", mmap_mode="r")
one_pass = np.concatenate([labels[mv] for mv in train_mv])
yaug = np.tile(one_pass, len(SHIFTS))
assert len(Xaug) == len(yaug) == n_train * len(SHIFTS), (len(Xaug), len(yaug))

Xte_raw = np.concatenate([layer_vecs(mv)[keep[mv]] for mv in sorted(test_mv)])
print(f"layer {LAYER}   task = T/S/D   test {len(y_te)}   majority baseline {maj:.3f}\n")


def run(name, idx):
    idx = np.sort(idx)
    X = np.array(Xaug[idx], dtype=np.float32)
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(sc.transform(X), yaug[idx])
    pred = clf.predict(sc.transform(Xte_raw))
    acc = float((pred == y_te).mean())
    print(f"--- {name} ---")
    print(f"train notes {len(idx)}   accuracy {acc:.3f}   ({acc - maj:+.3f} vs majority)")
    r = recalls(y_te, pred)
    for c in CLASSES:
        print(f"  {c:<3} n={int((y_te == c).sum()):>6}  recall={r[c]:.3f}")
    print(flush=True)
    del X
    return acc, r


shift0 = np.arange(n_train) + SHIFTS.index(0) * n_train
a, ra = run("A  original training notes (1 key each) — must reproduce exp1", shift0)
b, rb = run("B  same N, sampled across all 12 keys", rng.choice(len(Xaug), n_train, replace=False))
c, rc = run("C  3x N, sampled across all 12 keys", rng.choice(len(Xaug), 3 * n_train, replace=False))

print(f"key diversity at equal N (B - A): {b - a:+.3f}")
print(f"more data on top of that (C - B): {c - b:+.3f}")
print(f"total (C - A):                    {c - a:+.3f}")

json.dump({"layer": LAYER, "majority_baseline": maj, "n_train": n_train,
           "A_original_1key": a, "B_same_N_12keys": b, "C_3x_N_12keys": c,
           "key_diversity_effect_B_minus_A": b - a, "more_data_effect_C_minus_B": c - b,
           "recalls": {"A": ra, "B": rb, "C": rc}},
          open("results/exp3b_logreg.json", "w"), indent=2)
print("saved results/exp3b_logreg.json")

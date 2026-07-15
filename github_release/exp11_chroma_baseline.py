"""Experiment 11 — the chroma baseline: how much of 0.627 is just pitch-class statistics?

The paper reports 0.627 for a linear probe on M2BERT's layer-9 representation, against 0.484 for
the same probe on a random-initialized network. That gap is the pretraining effect. But there is a
second floor the paper never measured: a probe on hand-built pitch-class features, computed from
the score with no network at all.

This matters because local key is recoverable from pitch-class distributions (Krumhansl; Temperley)
and chord identity from the sounding pitch classes. If a 36-dimensional chroma feature already
reaches 0.627, then M2BERT's 768 dimensions add nothing to this task, and the "pretraining gap over
the random control" would be measuring the wrong thing.

Features per note, all from the score, duration-weighted:
  * the note's own pitch class (12, one-hot)
  * chroma of the local harmonic context: +/- 2 quarter notes (12)
  * chroma of the wider tonal context: +/- 8 quarter notes (12)  -- the key-finding window
Same probe, same split, same metric as everywhere else.
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from build_midi import prepared_notes
from probe_data import CLASSES, DROPPED, baseline, best_layer, load, recalls

LOCAL_W = 2.0     # quarter notes
GLOBAL_W = 8.0

meta, X, _, tr, te = load(best_layer(), with_random=False)
y = meta["func"].to_numpy()
maj = baseline(y[te])
movements = sorted(meta["movement"].unique())


def chroma_features(mv):
    """Duration-weighted pitch-class context around each note. No model involved."""
    n, _, _ = prepared_notes(mv)
    keep = None  # filtering happens after, to stay aligned with meta
    qb = n["qb"].to_numpy()
    dur = n["duration_qb"].to_numpy()
    pc = (n["midi"].to_numpy() % 12).astype(int)
    N = len(n)

    own = np.zeros((N, 12), dtype=np.float32)
    own[np.arange(N), pc] = 1.0

    def window(w):
        out = np.zeros((N, 12), dtype=np.float32)
        # notes are sorted by qb; a two-pointer sweep keeps this O(N * notes-in-window)
        lo = hi = 0
        for i in range(N):
            t = qb[i]
            while lo < N and qb[lo] < t - w:
                lo += 1
            while hi < N and qb[hi] <= t + w:
                hi += 1
            np.add.at(out[i], pc[lo:hi], dur[lo:hi])
        s = out.sum(1, keepdims=True)
        return out / np.maximum(s, 1e-9)

    return np.hstack([own, window(LOCAL_W), window(GLOBAL_W)])


print("building chroma features (no model) ...", flush=True)
parts = []
for mv in movements:
    f = chroma_features(mv)
    h = pd.read_csv(f"mozart_piano_sonatas/{'notes'}/{mv}.notes.tsv", sep="\t")  # sanity only
    parts.append(f)
Fall = np.concatenate(parts)

# restrict to the same T/S/D notes probe_data used
a = pd.read_csv("aligned_all.csv")
keep = (a["func"] != DROPPED).to_numpy()
assert len(Fall) == len(keep), f"{len(Fall)} chroma rows vs {len(keep)} corpus notes"
F = Fall[keep]
assert len(F) == len(meta)
print(f"chroma features: {F.shape}\n")

print(f"{'features':<44} {'acc':>6}  {'vs base':>8}")
print("-" * 62)
res = {}
for name, Z in [("chroma only (36-d, no model)", F),
                ("M2BERT layer 9 (768-d)", X),
                ("chroma + M2BERT (804-d)", np.hstack([F, X]))]:
    sc = StandardScaler().fit(Z[tr])
    clf = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(sc.transform(Z[tr]), y[tr])
    pred = clf.predict(sc.transform(Z[te]))
    acc = float((pred == y[te]).mean())
    print(f"{name:<44} {acc:>6.3f}  {acc - maj:>+8.3f}")
    res[name] = dict(acc=acc, recalls=recalls(y[te], pred))
print("-" * 62)
print(f"{'majority baseline':<44} {maj:>6.3f}")
print(f"{'random-initialized control (reference)':<44} {0.484:>6.3f}")

c = res["chroma only (36-d, no model)"]["acc"]
m = res["M2BERT layer 9 (768-d)"]["acc"]
print()
print("READING:")
print(f"  chroma alone reaches {c:.3f}; M2BERT reaches {m:.3f} ({m - c:+.3f}).")
if m - c > 0.03:
    print("  M2BERT's representation carries function-relevant structure beyond pitch-class")
    print("  statistics. The pretraining gap is not an artifact of chroma being decodable.")
else:
    print("  *** M2BERT adds little or nothing over hand-built chroma. The headline linear")
    print("  number would then be largely attributable to pitch-class statistics, and the")
    print("  paper's framing needs revisiting. ***")

print("\nper-class recall:")
for name in res:
    r = res[name]["recalls"]
    print(f"  {name:<44} " + "  ".join(f"{c_}={r[c_]:.3f}" for c_ in CLASSES))

json.dump({"majority_baseline": maj, "random_init_reference": 0.484,
           "local_window_qb": LOCAL_W, "global_window_qb": GLOBAL_W,
           "results": res},
          open("results/exp11_chroma.json", "w"), indent=2)
print("\nsaved results/exp11_chroma.json")

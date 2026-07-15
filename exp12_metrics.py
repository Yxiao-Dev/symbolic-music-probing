"""Experiment 12 — the metric a music-theory reviewer will ask for.

Every number in the paper is note-level accuracy. That silently weights each harmony by how many
notes sit under it: a held whole-note chord counts once per note, so slow, thickly-voiced passages
dominate, and a fast Alberti-bass figure over one chord counts a dozen times. A reviewer from music
theory will call this out immediately.

Three metrics, same predictions, same split:

  note-level         what the paper currently reports
  chord-event-level  each harmony annotation counts ONCE. The event's prediction is the majority
                     vote of the notes under it; the event's label is its annotated function.
  per-movement macro note-level accuracy computed within each held-out movement, then averaged
                     unweighted over the 11 movements — so a long movement cannot dominate.

Also reported: macro-averaged recall (unweighted mean of T/S/D recall), the standard defence
against the class imbalance (D is 45% of the notes).
"""
import json

import numpy as np
import pandas as pd
from fractions import Fraction
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from build_midi import prepared_notes
from keys import note_harmony
from probe_data import CLASSES, DROPPED, baseline, best_layer, load

MIN_TRAIN_PER_KEY = 200
SEED = 2021
LAYER = best_layer()

meta, X_pre, X_rnd, tr, te = load(LAYER)
y = meta["func"].to_numpy()
kid = meta["key_id"].to_numpy().astype(int)
root = meta["root_pc"].to_numpy().astype(int)
movements = sorted(meta["movement"].unique())


# ---- chord-event id: which harmony annotation does each note belong to? ------------------
def chord_ids(mv):
    n, _, _ = prepared_notes(mv)
    h = pd.read_csv(f"mozart_piano_sonatas/{mv.split('-')[0]}".replace(
        f"{mv.split('-')[0]}", f"mozart_piano_sonatas/harmonies/{mv}.harmonies.tsv"), sep="\t") \
        if False else pd.read_csv(f"mozart_piano_sonatas/harmonies/{mv}.harmonies.tsv", sep="\t")
    h = h[h["quarterbeats"].notna() & h["numeral"].notna()].copy()
    h["qb"] = h["quarterbeats"].map(lambda x: float(Fraction(str(x))))
    h = h.sort_values("qb").reset_index(drop=True)
    h["event"] = np.arange(len(h))
    m = pd.merge_asof(n[["qb"]], h[["qb", "event"]], on="qb", direction="backward")
    return m["event"].to_numpy()


ev_parts, keep_parts = [], []
for mv in movements:
    e = chord_ids(mv)
    hh = note_harmony(mv)
    k = (hh["func"] != DROPPED).to_numpy()
    ev_parts.append(np.array([f"{mv}#{int(x)}" if pd.notna(x) else f"{mv}#na" for x in e])[k])
event = np.concatenate(ev_parts)
assert len(event) == len(meta)


# ---- readouts ---------------------------------------------------------------------------
def fitp(Z, target):
    sc = StandardScaler().fit(Z[tr])
    return LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1) \
        .fit(sc.transform(Z[tr]), target[tr]).predict(sc.transform(Z))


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


CODE = {c: i for i, c in enumerate(CLASSES)}
DEC = np.array(CLASSES)
yi = np.array([CODE[c] for c in y])
sc = StandardScaler().fit(X_pre[tr])
mlp = MLPClassifier(hidden_layer_sizes=(512,), alpha=1e-4, max_iter=200, random_state=SEED,
                    early_stopping=True, n_iter_no_change=8).fit(sc.transform(X_pre[tr]), yi[tr])

khat = fitp(X_pre, kid).astype(int)
rhat = fitp(X_pre, root).astype(int)
d_tr = ((root[tr] - kid[tr] // 2) % 12, kid[tr] % 2)
tab = pd.DataFrame({"d": d_tr[0], "m": d_tr[1], "y": y[tr]})
G = {(int(a), int(b)): g["y"].value_counts().idxmax() for (a, b), g in tab.groupby(["d", "m"])}
fbv = pd.Series(y[tr]).value_counts().idxmax()
comp = np.array([G.get((int((r - k // 2) % 12), int(k % 2)), fbv) for r, k in zip(rhat, khat)])

preds = {
    "global linear probe": fitp(X_pre, y),
    "MLP probe": DEC[mlp.predict(sc.transform(X_pre))],
    "routed by predicted key": routed(X_pre, khat),
    "routed by annotated key": routed(X_pre, kid),
    "composition g(r-hat, k-hat)": comp,
    "linear (random-init control)": fitp(X_rnd, y),
}


# ---- metrics -----------------------------------------------------------------------------
def note_acc(p):
    return float((p[te] == y[te]).mean())


def macro_recall(p):
    return float(np.mean([(p[te][y[te] == c] == c).mean() for c in CLASSES]))


def event_acc(p):
    """One vote per harmony annotation: majority of the notes under it."""
    df = pd.DataFrame({"ev": event[te], "p": p[te], "y": y[te]})
    g = df.groupby("ev").agg(pred=("p", lambda s: s.value_counts().idxmax()),
                             true=("y", lambda s: s.value_counts().idxmax()))
    return float((g["pred"] == g["true"]).mean()), len(g)


def movement_macro(p):
    df = pd.DataFrame({"mv": meta.loc[te, "movement"].to_numpy(), "ok": p[te] == y[te]})
    per = df.groupby("mv")["ok"].mean()
    return float(per.mean()), per


maj_note = baseline(y[te])
_, n_events = event_acc(preds["global linear probe"])
print(f"layer {LAYER}   test notes {int(te.sum())}   test chord events {n_events}   "
      f"test movements {meta.loc[te, 'movement'].nunique()}")
print(f"majority baseline (note-level) {maj_note:.3f}\n")

hdr = f"{'readout':<30} {'note':>6} {'event':>6} {'mv-macro':>9} {'macro-rec':>10}"
print(hdr); print("-" * len(hdr))
rows = []
for n, p in preds.items():
    na = note_acc(p)
    ea, _ = event_acc(p)
    ma, per = movement_macro(p)
    mr = macro_recall(p)
    print(f"{n:<30} {na:>6.3f} {ea:>6.3f} {ma:>9.3f} {mr:>10.3f}")
    rows.append(dict(readout=n, note=na, event=ea, movement_macro=ma, macro_recall=mr,
                     per_movement={k: float(v) for k, v in per.items()}))

# the majority baseline under each metric, for reference
dfm = pd.DataFrame({"ev": event[te], "y": y[te], "mv": meta.loc[te, "movement"].to_numpy()})
maj_lab = pd.Series(y[tr]).value_counts().idxmax()
ev_true = dfm.groupby("ev")["y"].agg(lambda s: s.value_counts().idxmax())
maj_event = float((ev_true == maj_lab).mean())
maj_mv = float(dfm.groupby("mv")["y"].apply(lambda s: (s == maj_lab).mean()).mean())
print("-" * len(hdr))
print(f"{'majority-class baseline':<30} {maj_note:>6.3f} {maj_event:>6.3f} {maj_mv:>9.3f} "
      f"{1/3:>10.3f}")

print("\nper-movement accuracy of the global linear probe (spread across the 11 held-out):")
_, per = movement_macro(preds["global linear probe"])
print("  " + "  ".join(f"{k}:{v:.2f}" for k, v in per.items()))

json.dump({"layer": LAYER, "n_test_notes": int(te.sum()), "n_test_events": int(n_events),
           "baselines": {"note": maj_note, "event": maj_event, "movement_macro": maj_mv,
                         "macro_recall": 1 / 3},
           "readouts": rows},
          open("results/exp12_metrics.json", "w"), indent=2)
print("\nsaved results/exp12_metrics.json")

"""One definition of the probing dataset, shared by every experiment.

The task is T/S/D. OTHER is a residue — 336 notes, 0.33% of the corpus, made of numerals
(bVI, bIII, #vi, bvii) that no probe ever gets right (recall ~0.00). It is excluded from
training and from evaluation, here, once, so that no experiment can quietly disagree with
another about which notes are in play or what the majority baseline is.

The exclusion is at probing time only. aligned_all.csv still carries every note and its
OTHER label; nothing is thrown away on disk.
"""
import json

import numpy as np
import pandas as pd

from keys import note_harmony

CLASSES = ["T", "S", "D"]
DROPPED = "OTHER"


def best_layer():
    return json.load(open("results/exp1_best_layer.json"))["best_layer"]


def load(layer=None, with_random=True):
    """Returns (meta, X_pre, X_rnd, tr, te) — all already restricted to T/S/D notes."""
    layer = best_layer() if layer is None else layer
    movements = sorted(pd.read_csv("aligned_all.csv")["movement"].unique())

    meta = pd.concat([note_harmony(mv) for mv in movements], ignore_index=True)

    def layer_vecs(mv):
        # copy the one layer out; a view would pin the whole 13-layer array in memory
        a = np.load(f"emb/{mv}_all_layers.npy", mmap_mode="r")
        return np.array(a[:, layer, :], dtype=np.float32)

    X_pre = np.concatenate([layer_vecs(mv) for mv in movements])
    X_rnd = np.load(f"emb/_randinit_layer{layer}_all.npy") if with_random else None
    assert len(X_pre) == len(meta)

    keep = (meta["func"] != DROPPED).to_numpy()
    meta = meta[keep].reset_index(drop=True)
    X_pre = X_pre[keep]
    if X_rnd is not None:
        assert len(X_rnd) == len(keep)
        X_rnd = X_rnd[keep]

    test_mv = set(movements[::5])
    te = meta["movement"].isin(test_mv).to_numpy()
    return meta, X_pre, X_rnd, ~te, te


def all_layers(with_random=False):
    """(meta, E, tr, te) with E of shape (n_notes, 13, 768) — for the layer sweep."""
    movements = sorted(pd.read_csv("aligned_all.csv")["movement"].unique())
    meta = pd.concat([note_harmony(mv) for mv in movements], ignore_index=True)
    E = np.concatenate([np.load(f"emb/{mv}_all_layers.npy") for mv in movements])
    assert len(E) == len(meta)

    keep = (meta["func"] != DROPPED).to_numpy()
    meta = meta[keep].reset_index(drop=True)
    E = E[keep]

    test_mv = set(movements[::5])
    te = meta["movement"].isin(test_mv).to_numpy()
    return meta, E, ~te, te


def baseline(y_test):
    return float(pd.Series(y_test).value_counts(normalize=True).iloc[0])


def recalls(y_true, pred):
    return {c: float((pred[y_true == c] == c).mean())
            for c in CLASSES if (y_true == c).any()}


def header(meta, tr, te, layer):
    y = meta["func"].to_numpy()
    b = baseline(y[te])
    print(f"layer {layer}   task = T/S/D (OTHER excluded: {DROPPED} residue dropped)")
    print(f"train {tr.sum()}   test {te.sum()}   majority baseline {b:.3f}")
    print(f"test distribution: {pd.Series(y[te]).value_counts().to_dict()}\n", flush=True)
    return y, b

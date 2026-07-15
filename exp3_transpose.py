"""Experiment 3 — is the bottleneck that the probe hasn't seen enough keys?

Transpose every TRAINING movement into all 12 keys, re-run M2BERT on each, and train the same
linear probe on the 12x-larger set. The test set stays untransposed — the same 11 held-out
movements in their original keys — so the number answers the question exp1 asked.

func is defined relative to the local key, so transposing a movement transposes its keys too
and the labels are unchanged. The corpus spans MIDI 29-89, so shifts of -5..+6 stay inside
M2BERT's 22-107 vocabulary and no pitch is clamped (build_midi asserts it).

Memory discipline, learned the hard way (a first version drove this 16 GB machine 26 GB into
swap and had to be killed): the design matrix lives in a disk memmap and is streamed back in
chunks; single layers are copied out of the npys rather than viewed; training is SGD over
minibatches. SGD is not the optimiser exp1 used, so the no-augmentation condition is re-run
here under SGD too — augmented-vs-not is then a controlled comparison.
"""
import json
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "M2BERT")
from data_creation.prepare_data.model import CP

from build_midi import build
from extract_embed import DICT_PATH, build_model
from keys import note_harmony
from probe_data import CLASSES, DROPPED, baseline, best_layer, recalls

SHIFTS = list(range(-5, 7))
MAX_LEN = 1024
CHUNK = 20_000
EPOCHS = 8
ALPHA = 1e-5
SEED = 2021
LAYER = best_layer()
AUG_PATH = "emb/_exp3_aug_train.npy"

rng = np.random.default_rng(SEED)

movements = sorted(pd.read_csv("aligned_all.csv")["movement"].unique())
test_mv = set(movements[::5])
train_mv = [m for m in movements if m not in test_mv]

# per-movement T/S/D masks and labels, in the same note order the embeddings use
keep, labels = {}, {}
for mv in movements:
    h = note_harmony(mv)
    keep[mv] = (h["func"] != DROPPED).to_numpy()
    labels[mv] = h["func"].to_numpy()[keep[mv]]

n_train = sum(int(keep[mv].sum()) for mv in train_mv)
y_te = np.concatenate([labels[mv] for mv in sorted(test_mv)])
maj = baseline(y_te)

print(f"layer {LAYER}   task = T/S/D   train {n_train}   test {len(y_te)}   baseline {maj:.3f}")
print(f"12 transpositions -> {n_train * len(SHIFTS)} augmented training notes\n", flush=True)

cp = CP(DICT_PATH)
model, _ = build_model(cp)


def layer_vecs(mv):
    a = np.load(f"emb/{mv}_all_layers.npy", mmap_mode="r")
    return np.array(a[:, LAYER, :], dtype=np.float32)


def embed(mv, shift):
    """Layer-LAYER vectors for one movement at one transposition, T/S/D notes only."""
    if shift == 0:
        v = layer_vecs(mv)
    else:
        path = f"{tempfile.gettempdir()}/t_{mv}_{shift}.mid"
        build(mv, path, verbose=False, transpose=shift)
        events = cp.extract_events_stretch_to_4_4(path)
        words = [[cp.event2word[e.name][f"{e.name} {e.value}"] for e in t] for t in events]
        outs = []
        with torch.no_grad():
            for s in range(0, len(words), MAX_LEN):
                c = words[s:s + MAX_LEN]
                real = len(c)
                c = c + [cp.pad_word] * (MAX_LEN - real)
                ids = torch.tensor(np.array([c], dtype=np.int64))
                mask = torch.zeros((1, MAX_LEN), dtype=torch.long)
                mask[0, :real] = 1
                hs = model(ids, attn_mask=mask, output_hidden_states=True)["hidden_states"]
                outs.append(hs[LAYER][0, :real, :].numpy())
        v = np.concatenate(outs).astype(np.float32)
    assert len(v) == len(keep[mv]), f"{mv} shift {shift}: {len(v)} vs {len(keep[mv])}"
    return v[keep[mv]]


Xaug = np.lib.format.open_memmap(AUG_PATH, mode="w+", dtype=np.float32,
                                 shape=(n_train * len(SHIFTS), 768))
yaug = np.empty(n_train * len(SHIFTS), dtype="<U5")
cos_sum, cos_sq, cos_n = 0.0, 0.0, 0
t0, w = time.time(), 0
for shift in SHIFTS:
    for mv in train_mv:
        v = embed(mv, shift)
        Xaug[w:w + len(v)] = v
        yaug[w:w + len(v)] = labels[mv]
        w += len(v)
        if shift != 0:
            v0 = layer_vecs(mv)[keep[mv]]
            c = (v * v0).sum(1) / (np.linalg.norm(v, axis=1) * np.linalg.norm(v0, axis=1) + 1e-9)
            cos_sum += float(c.sum()); cos_sq += float((c ** 2).sum()); cos_n += len(c)
    Xaug.flush()
    print(f"  shift {shift:+d} done  ({time.time() - t0:.0f}s)", flush=True)
assert w == len(Xaug)

cos_mean = cos_sum / cos_n
cos_sd = (cos_sq / cos_n - cos_mean ** 2) ** 0.5
print(f"\ntransposition invariance: mean cosine(note, same note transposed) = "
      f"{cos_mean:.3f} (sd {cos_sd:.3f})")
print("  1.0 would mean the representation ignores key entirely.\n", flush=True)

sc = StandardScaler()
for s in range(0, len(Xaug), CHUNK):
    sc.partial_fit(Xaug[s:s + CHUNK])

Xte = sc.transform(np.concatenate([layer_vecs(mv)[keep[mv]] for mv in sorted(test_mv)]))
assert len(Xte) == len(y_te)


def train_sgd(idx, tag):
    clf = SGDClassifier(loss="log_loss", alpha=ALPHA, random_state=SEED, learning_rate="optimal")
    order = np.array(idx)
    for _ in range(EPOCHS):
        rng.shuffle(order)
        for s in range(0, len(order), CHUNK):
            b = np.sort(order[s:s + CHUNK])
            clf.partial_fit(sc.transform(Xaug[b]), yaug[b], classes=CLASSES)
    pred = clf.predict(Xte)
    acc = float((pred == y_te).mean())
    print(f"--- {tag} ---")
    print(f"train notes {len(idx)}   accuracy {acc:.3f}   ({acc - maj:+.3f} vs majority {maj:.3f})")
    r = recalls(y_te, pred)
    for c in CLASSES:
        print(f"  {c:<3} n={int((y_te == c).sum()):>6}  recall={r[c]:.3f}")
    print(flush=True)
    return acc, r


noaug_idx = np.arange(n_train) + SHIFTS.index(0) * n_train
acc_noaug, rec_noaug = train_sgd(noaug_idx, "no augmentation (SGD control)")
acc_aug, rec_aug = train_sgd(np.arange(len(Xaug)), "12-key transposition augmentation (SGD)")

json.dump({"layer": LAYER, "majority_baseline": maj,
           "sgd_no_aug": acc_noaug, "sgd_augmented": acc_aug,
           "aug_gain_vs_sgd_control": acc_aug - acc_noaug,
           "mean_transposition_cosine": cos_mean, "sd_transposition_cosine": cos_sd,
           "recall_no_aug": rec_noaug, "recall_augmented": rec_aug,
           "n_train": n_train, "n_augmented": int(len(Xaug)),
           "epochs": EPOCHS, "alpha": ALPHA},
          open("results/exp3_transpose.json", "w"), indent=2)
print(f"augmentation effect (SGD vs SGD): {acc_aug - acc_noaug:+.3f}")

import resource
print(f"\npeak resident memory: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 3:.2f} GB")
print("saved results/exp3_transpose.json")

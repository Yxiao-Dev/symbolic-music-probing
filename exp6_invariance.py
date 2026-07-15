"""Transposition invariance, layer by layer.

The report quotes a single number — mean cosine 0.680 between a note's vector and the same
note's vector after the movement is transposed — as the reason 12-key augmentation cannot move
the linear probe. That number is layer 9 only. The curve across all 13 layers says more: it
shows where in the network key-dependence is introduced or removed.

Identical protocol to the 0.680 figure, so layer 9 here MUST come out at 0.680. If it doesn't,
this script is wrong and the number in the report is unverified:
  * 43 training movements only (the 11 held-out movements are not touched)
  * T/S/D notes only (the OTHER residue is excluded)
  * 11 non-zero transpositions (-5..+6, skipping 0, which would trivially be 1.0)
  * 11 x 80,397 = 884,367 (note, transposition) pairs per layer
"""
import argparse
import json
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "M2BERT")
from data_creation.prepare_data.model import CP

from build_midi import build
from extract_embed import DICT_PATH, build_model
from keys import note_harmony
from probe_data import DROPPED, best_layer

ap = argparse.ArgumentParser()
ap.add_argument("--random-init", action="store_true",
                help="same architecture, random weights, same seed as every other control")
args = ap.parse_args()

SHIFTS = [s for s in range(-5, 7) if s != 0]
MAX_LEN = 1024
N_LAYERS = 13
SEED = 2021
REF_LAYER = best_layer()
TAG = "_randinit" if args.random_init else ""

movements = sorted(pd.read_csv("aligned_all.csv")["movement"].unique())
test_mv = set(movements[::5])
train_mv = [m for m in movements if m not in test_mv]

keep = {}
for mv in train_mv:
    keep[mv] = (note_harmony(mv)["func"] != DROPPED).to_numpy()
n_train = sum(int(k.sum()) for k in keep.values())

print(f"{len(train_mv)} training movements   {n_train} T/S/D notes   {len(SHIFTS)} transpositions")
print(f"-> {n_train * len(SHIFTS)} (note, transposition) pairs per layer")
print(f"layer {REF_LAYER} must reproduce the 0.680 quoted in the report\n", flush=True)

cp = CP(DICT_PATH)
torch.manual_seed(SEED)          # so the control is THE random model, not a new one each run
model, _ = build_model(cp, random_init=args.random_init)


def run_model(midi_path, n_expected):
    events = cp.extract_events_stretch_to_4_4(midi_path)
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
            outs.append(torch.stack(hs, dim=1)[0, :, :real, :].permute(1, 0, 2).numpy())
    v = np.concatenate(outs).astype(np.float32)                  # (n_all, 13, 768)
    assert len(v) == n_expected
    return v


def orig_all_layers(mv):
    """Untransposed vectors. Cached on disk for the pretrained model; the random control has no
    cache, so it is recomputed — same model, same MIDI, so it is the same comparison."""
    if args.random_init:
        return run_model(f"midi/{mv}.mid", len(keep[mv]))[keep[mv]]
    a = np.load(f"emb/{mv}_all_layers.npy", mmap_mode="r")
    return np.array(a[:, :, :], dtype=np.float32)[keep[mv]]


def transposed_all_layers(mv, shift):
    path = f"{tempfile.gettempdir()}/inv_{mv}_{shift}.mid"
    build(mv, path, verbose=False, transpose=shift)
    return run_model(path, len(keep[mv]))[keep[mv]]


# Movement outer, transposition inner: the original vectors are computed once per movement and
# dropped, so peak memory is one movement (~80 MB) rather than all 43 at once (~3.2 GB).
s1 = np.zeros(N_LAYERS)
s2 = np.zeros(N_LAYERS)
cnt = 0
t0 = time.time()
for i, mv in enumerate(train_mv, 1):
    v0 = orig_all_layers(mv)                                     # (n, 13, 768) original
    for shift in SHIFTS:
        v = transposed_all_layers(mv, shift)                     # (n, 13, 768) transposed
        num = (v * v0).sum(-1)                                                # (n, 13)
        den = np.linalg.norm(v, axis=-1) * np.linalg.norm(v0, axis=-1) + 1e-9
        c = num / den
        s1 += c.sum(0)
        s2 += (c ** 2).sum(0)
        cnt += len(c)
    del v0
    if i % 10 == 0 or i == len(train_mv):
        print(f"  {i}/{len(train_mv)} movements  ({time.time() - t0:.0f}s)", flush=True)

mean = s1 / cnt
sd = np.sqrt(np.maximum(s2 / cnt - mean ** 2, 0))

print(f"\npairs per layer: {cnt}")
print(f"\n{'layer':>5} | {'mean cosine':>11} | {'sd':>6}")
print("-" * 28)
for L in range(N_LAYERS):
    star = "  <- quoted in the report" if L == REF_LAYER else ""
    print(f"{L:>5} | {mean[L]:>11.3f} | {sd[L]:>6.3f}{star}")

pd.DataFrame({"layer": range(N_LAYERS), "mean_cosine": mean, "sd_cosine": sd,
              "n_pairs": cnt}).to_csv(f"results/exp6_invariance{TAG}.csv", index=False)

got = round(float(mean[REF_LAYER]), 3)
if args.random_init:
    print(f"\nrandom-init control: layer {REF_LAYER} = {got:.3f}  "
          f"(pretrained is 0.680 — the comparison, not a target to hit)")
else:
    print(f"\nverification: layer {REF_LAYER} = {got:.3f}  (report says 0.680) -> "
          f"{'MATCH' if got == 0.680 else '*** MISMATCH — the reported number is not reproducible ***'}")

json.dump({"reference_layer": REF_LAYER, "n_pairs_per_layer": cnt,
           "n_train_movements": len(train_mv), "n_notes": n_train, "shifts": SHIFTS,
           "mean_cosine_by_layer": [float(x) for x in mean],
           "sd_cosine_by_layer": [float(x) for x in sd]},
          open(f"results/exp6_invariance{TAG}.json", "w"), indent=2)
print(f"saved results/exp6_invariance{TAG}.csv + .json")

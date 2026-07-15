"""Random-init control embeddings for all 54 movements, at the probing layer.

The MLP probe needs a control, and the control has to be matched: same architecture, same
MIDI, same note order, same layer — only the weights differ. Anything an MLP can squeeze out
of THESE vectors is capacity, not pretraining.

Only layer 9 is kept (315 MB) rather than all 13; the control is only ever read at the
probing layer.
"""
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "M2BERT")
from data_creation.prepare_data.model import CP

from extract_embed import DICT_PATH, build_model

import argparse
import json

_ap = argparse.ArgumentParser()
_ap.add_argument("--seed", type=int, default=2021)
_args = _ap.parse_args()

ALL_LAYERS = True   # R6: the control needs its own layer sweep, not the pretrained model's layer
LAYER = json.load(open("results/exp1_best_layer.json"))["best_layer"]
MAX_LEN = 1024
SEED = _args.seed

torch.manual_seed(SEED)          # so the control is reproducible, not a different model each run
cp = CP(DICT_PATH)
model, _ = build_model(cp, random_init=True)

movements = sorted(pd.read_csv("aligned_all.csv")["movement"].unique())
out, order = [], []
for i, mv in enumerate(movements, 1):
    events = cp.extract_events_stretch_to_4_4(f"midi/{mv}.mid")
    words = [[cp.event2word[e.name][f"{e.name} {e.value}"] for e in t] for t in events]
    chunks = []
    with torch.no_grad():
        for s in range(0, len(words), MAX_LEN):
            c = words[s:s + MAX_LEN]
            real = len(c)
            c = c + [cp.pad_word] * (MAX_LEN - real)
            ids = torch.tensor(np.array([c], dtype=np.int64))
            mask = torch.zeros((1, MAX_LEN), dtype=torch.long)
            mask[0, :real] = 1
            hs = model(ids, attn_mask=mask, output_hidden_states=True)["hidden_states"]
            chunks.append(hs[LAYER][0, :real, :].numpy())
    v = np.concatenate(chunks).astype(np.float32)
    n_real = int((pd.read_csv("aligned_all.csv")["movement"] == mv).sum()) if i == 1 else None
    out.append(v)
    order.append(mv)
    if i % 18 == 0:
        print(f"  {i}/54 ...", flush=True)

E = np.concatenate(out)
a = pd.read_csv("aligned_all.csv")
assert len(E) == len(a), f"{len(E)} vs {len(a)} — random-init rows must match aligned_all"
suffix = "" if SEED == 2021 else f"_s{SEED}"
np.save(f"emb/_randinit_layer{LAYER}_all{suffix}.npy", E)
print(f"saved emb/_randinit_layer{LAYER}_all{suffix}.npy  {E.shape}  seed={SEED}")

"""Run the whole pipeline over all 54 movements: MIDI -> M2BERT -> labels -> emb_<mv>.csv.

The model is loaded once and reused. Every movement re-runs the same alignment assertions
K279-1 passed (note count, pitch sequence) — a movement that fails them is reported and
skipped rather than silently written out misaligned.
"""
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "M2BERT")
from data_creation.prepare_data.model import CP

from build_midi import build
from extract_embed import DICT_PATH, build_model
from make_emb_csv import labels_for

LAYER = 3  # middle layer: best func-probe accuracy (0.795 vs 0.697 at the final layer)
MAX_LEN = 1024

movements = sorted(
    os.path.basename(f).replace(".notes.tsv", "")
    for f in glob.glob("mozart_piano_sonatas/notes/*.notes.tsv")
)
print(f"{len(movements)} movements\n")

cp = CP(DICT_PATH)
model, _ = build_model(cp)

all_labels, summary, failures = [], [], []
t0 = time.time()

for i, mv in enumerate(movements, 1):
    try:
        notes, stats = build(mv, f"midi/{mv}.mid", verbose=False)
        events = cp.extract_events_stretch_to_4_4(f"midi/{mv}.mid")

        # Same two assertions K279-1 passed: row i of the tensor must BE note i.
        if len(events) != len(notes):
            raise AssertionError(f"note count: {len(events)} events vs {len(notes)} notes")
        ev_pitch = np.array([int(e[2].value) for e in events])
        if not np.array_equal(ev_pitch, notes["midi_clamped"].to_numpy()):
            raise AssertionError("pitch sequence mismatch")

        words = [[cp.event2word[e.name][f"{e.name} {e.value}"] for e in tup] for tup in events]
        outs = []
        with torch.no_grad():
            for s in range(0, len(words), MAX_LEN):
                chunk = words[s:s + MAX_LEN]
                real = len(chunk)
                chunk = chunk + [cp.pad_word] * (MAX_LEN - real)
                ids = torch.tensor(np.array([chunk], dtype=np.int64))
                mask = torch.zeros((1, MAX_LEN), dtype=torch.long)
                mask[0, :real] = 1
                hs = model(ids, attn_mask=mask, output_hidden_states=True)["hidden_states"]
                h = torch.stack(hs, dim=1)[0, :, :real, :]      # (13, real, 768)
                outs.append(h.permute(1, 0, 2).numpy())
        emb = np.concatenate(outs, axis=0).astype(np.float32)   # (n_notes, 13, 768)
        assert emb.shape[0] == len(notes)
        np.save(f"emb/{mv}_all_layers.npy", emb)

        lab = labels_for(mv)
        assert len(lab) == len(notes)
        assert np.array_equal(lab["quarterbeats"].to_numpy(), notes["qb"].to_numpy())
        assert np.array_equal(lab["midi"].to_numpy(), notes["midi"].to_numpy())

        v = emb[:, LAYER, :]
        pd.concat(
            [lab.reset_index(drop=True),
             pd.DataFrame(v, columns=[f"d{j}" for j in range(v.shape[1])])],
            axis=1,
        ).to_csv(f"emb_{mv}.csv", index=False)
        all_labels.append(lab)

        summary.append(dict(movement=mv, **stats, unlabeled=int(lab["numeral"].isna().sum())))
        print(f"[{i:>2}/54] {mv:<8} tsv={stats['total']:>5} -volta={stats['volta_dropped']:>3} "
              f"-grace={stats['grace_dropped']:>3} -> {stats['kept']:>5} notes   "
              f"({time.time() - t0:.0f}s)", flush=True)

    except Exception as e:
        failures.append((mv, repr(e)))
        print(f"[{i:>2}/54] {mv:<8} *** FAILED: {e!r}", flush=True)

aligned = pd.concat(all_labels, ignore_index=True)
aligned.to_csv("aligned_all.csv", index=False)
pd.DataFrame(summary).to_csv("results/per_movement_summary.csv", index=False)

print("\n" + "=" * 60)
print(f"movements OK       : {len(summary)} / {len(movements)}")
if failures:
    print(f"movements FAILED   : {len(failures)}")
    for mv, e in failures:
        print(f"   {mv}: {e}")
print(f"aligned_all.csv    : {len(aligned)} notes")
print(f"notes dropped      : volta={sum(s['volta_dropped'] for s in summary)}  "
      f"grace={sum(s['grace_dropped'] for s in summary)}")
print(f"unlabeled (no chord above them): {sum(s['unlabeled'] for s in summary)}")
print(f"elapsed            : {time.time() - t0:.0f}s")
print("\nfunc distribution:")
print(aligned["func"].value_counts().to_string())
print("\nnumerals landing in OTHER (top 15):")
print(aligned[aligned["func"] == "OTHER"]["numeral"].value_counts().head(15).to_string())

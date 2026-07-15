"""A second pretrained model — with an honest account of what it is.

WHAT WE WANTED. The natural second model is MidiBERT-Piano (Chou et al.), the direct ancestor of
M2BERT: same CP tokenization, same four sub-token types, a 12-layer BERT instead of ModernBERT.
If the pattern we report (root readable, key free, binding gap) reappears there, it is a property
of this family of models rather than of one checkpoint.

WHAT WE FOUND. The official weights are gone. Every branch of wazenmai/MIDI-BERT points to one
Google Drive folder, and that folder now returns 404 from every endpoint we tried (the folder view,
the embedded folder view, and gdown). There is no Zenodo copy; the Zenodo link in the README is for
the Pianist8 dataset.

WHAT WE USE INSTEAD, AND WHY IT IS NOT THE SAME THING. The only mirror we located is
huggingface.co/KooNakata/MIDI-BERT, which points at github.com/NakataKoo/MIDI-BERT -- an
independent repository, not a fork of the original. Its checkpoint is a genuine pretrained CP-
tokenized symbolic-music BERT (12 layers, hidden 768, epoch 15, masked-token validation accuracy
[.998, .968, .855, .900] over Bar/Position/Pitch/Duration), and it loads into the OFFICIAL MidiBERT
model class. But it is demonstrably NOT the released MidiBERT-Piano checkpoint: its Pitch
vocabulary has 130 entries where the official one has 88 (the official model.py states
n_tokens = [3, 18, 88, 66]).

So we report this as what it is: an independently pretrained model of the MidiBERT architecture,
not the published MidiBERT-Piano. A replication here is evidence about the architecture and the
objective family; it is not a check on the specific published model, and we do not claim it is.

Bar, Position and Duration vocabularies are identical to ours, and both Pitch vocabularies start at
22 and cover our corpus (MIDI 29-89) with no clamping, so the CP extraction pipeline transfers
unchanged -- only the dictionary that maps events to integer ids differs.
"""
import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import torch
from transformers import BertConfig

# Order matters: both repos ship data_creation/prepare_data/model.py, but only M2BERT's CP has
# extract_events_stretch_to_4_4. M2BERT must win the import; MidiBERT_official is on the path only
# for its MidiBERT.model.MidiBert class.
sys.path.insert(0, "MidiBERT_official")
sys.path.insert(0, "M2BERT")
from data_creation.prepare_data.model import CP           # M2BERT's CP: has the 4/4-stretch extractor
assert hasattr(CP, "extract_events_stretch_to_4_4"), "wrong CP class imported"

CKPT = "midibert_ckpt/model.ckpt"
DICT = "midibert_ckpt/CP_midibert.pkl"
MAX_LEN = 512            # MidiBERT's max_seq_len, not M2BERT's 1024
SEED = 2021


def build(cp, random_init=False):
    from MidiBERT.model import MidiBert                   # the OFFICIAL model class
    # The official script leaves vocab_size at BertConfig's default (30522); this checkpoint was
    # trained with 800. The embedding is never used -- MidiBert feeds inputs_embeds -- but
    # strict=True compares shapes, so we match the checkpoint. It is one more piece of evidence
    # that these are not the released weights.
    cfg = BertConfig(max_position_embeddings=MAX_LEN,
                     position_embedding_type="relative_key_query",
                     hidden_size=768,
                     vocab_size=800)
    torch.manual_seed(SEED)
    model = MidiBert(bertConfig=cfg, e2w=cp.event2word, w2e=cp.word2event)

    def fp(m):
        return {k: hashlib.sha256(v.detach().numpy().tobytes()).hexdigest()[:12]
                for k, v in m.state_dict().items()}

    before = fp(model)
    if random_init:
        print("*** RANDOM-INIT MidiBERT (control) — checkpoint NOT loaded ***")
        model.eval()
        return model

    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    print(f"  checkpoint epoch    : {ck['epoch']}")
    print(f"  checkpoint best_acc : {ck['best_acc']:.4f}")
    print(f"  masked-token valid  : {ck['valid_acc']}  (Bar/Position/Pitch/Duration)")
    res = model.load_state_dict(ck["state_dict"], strict=True)
    print(f"  missing_keys        : {list(res.missing_keys)}")
    print(f"  unexpected_keys     : {list(res.unexpected_keys)}")
    after = fp(model)
    changed = sum(1 for k in before if before[k] != after[k])
    print(f"  tensors changed by the load: {changed} / {len(before)}")
    model.eval()
    return model


def embed(model, cp, midi_path, n_expected):
    events = cp.extract_events_stretch_to_4_4(midi_path)
    words = [[cp.event2word[e.name][f"{e.name} {e.value}"] for e in t] for t in events]
    assert len(words) == n_expected, f"{len(words)} events vs {n_expected} notes"
    outs = []
    with torch.no_grad():
        for s in range(0, len(words), MAX_LEN):
            chunk = words[s:s + MAX_LEN]
            real = len(chunk)
            chunk = chunk + [cp.pad_word] * (MAX_LEN - real)
            ids = torch.tensor(np.array([chunk], dtype=np.int64))
            mask = torch.zeros((1, MAX_LEN), dtype=torch.long)
            mask[0, :real] = 1
            y = model(ids, attn_mask=mask, output_hidden_states=True)
            hs = y.hidden_states
            h = torch.stack(hs, dim=1)[0, :, :real, :].permute(1, 0, 2)   # (real, 13, 768)
            outs.append(h.numpy())
    return np.concatenate(outs).astype(np.float32)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--movement", default="K279-1")
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--all", action="store_true", help="all 54 movements")
    args = ap.parse_args()

    from build_midi import prepared_notes

    cp = CP(DICT)
    print("vocab:", {k: len(cp.event2word[k]) for k in ["Bar", "Position", "Pitch", "Duration"]})
    print()
    model = build(cp, random_init=args.random_init)
    print()

    movements = (sorted(pd.read_csv("aligned_all.csv")["movement"].unique())
                 if args.all else [args.movement])
    import time
    t0 = time.time()
    out = []
    for i, mv in enumerate(movements, 1):
        n, _, _ = prepared_notes(mv)
        v = embed(model, cp, f"midi/{mv}.mid", len(n))
        out.append(v)
        if args.all and i % 18 == 0:
            print(f"  {i}/54  ({time.time() - t0:.0f}s)", flush=True)
        if not args.all:
            print(f"{mv}: {v.shape}  (notes, layers, dim)   {time.time() - t0:.1f}s")
    E = np.concatenate(out)
    if args.all:
        a = pd.read_csv("aligned_all.csv")
        assert len(E) == len(a), f"{len(E)} vs {len(a)}"
        tag = "_randinit" if args.random_init else ""
        np.save(f"emb/_midibert{tag}_all_layers.npy", E)
        print(f"\nsaved emb/_midibert{tag}_all_layers.npy  {E.shape}  "
              f"({E.nbytes / 1e9:.2f} GB, {time.time() - t0:.0f}s)")
    import resource
    print(f"peak RSS: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3:.2f} GB")

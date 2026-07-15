"""Extract note-level M2BERT representations for one movement, with integrity checks.

Two things this script refuses to take on faith:

1. That the pretrained weights actually landed in the model. MidiModernBERT builds a
   randomly-initialised ModernBERT via AutoModel.from_config() and only then loads the
   checkpoint, so "random model" is a real failure mode. Checks 1 and 2 prove it didn't
   happen. Check 3 (a probe accuracy comparison against the same model with random
   weights) lives in probe_check.py, since it needs the func labels.

2. That embedding row i corresponds to note i. M2BERT rebuilds its own timeline
   (stretch-every-bar-to-4/4) and silently drops zero-length notes, so we reproduce its
   note list ourselves, carry the original quarterbeats alongside, and assert the pitch
   sequences match element-for-element before trusting the mapping.
"""
import argparse
import hashlib
import sys

import numpy as np
import pandas as pd
import torch
from fractions import Fraction
from transformers import AutoConfig

sys.path.insert(0, "M2BERT")
from data_creation.prepare_data.model import CP
from M2BERT.model import MidiModernBERT
from build_midi import prepared_notes

DICT_PATH = "M2BERT/data_creation/prepare_data/dict/CP.pkl"
CKPT = "M2BERT_files/M2BERT_pretrained_model/model_best.ckpt"
TPB = 480


def build_model(cp, random_init=False):
    cfg = AutoConfig.from_pretrained("answerdotai/ModernBERT-base")
    cfg.vocab_size = 10
    cfg.max_position_embeddings = 1024
    cfg.num_hidden_layers = 12
    cfg.attention_dropout = 0.1
    cfg.mlp_dropout = 0.1
    cfg.pad_token_id = -1
    model = MidiModernBERT(bertConfig=cfg, e2w=cp.event2word, w2e=cp.word2event)

    def fingerprint(m):
        return {k: hashlib.sha256(v.detach().numpy().tobytes()).hexdigest()[:12]
                for k, v in m.state_dict().items()}

    before = fingerprint(model)
    if random_init:
        print("\n*** RANDOM-INIT model (control condition) — checkpoint NOT loaded ***")
        model.eval()
        return model, None

    print("\n" + "=" * 72)
    print("WEIGHT INTEGRITY CHECK 1 — load_state_dict missing/unexpected keys")
    print("=" * 72)
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    print(f"  checkpoint epoch      : {ck['epoch']}")
    print(f"  checkpoint best_acc   : {ck['best_acc']:.6f}")
    res = model.load_state_dict(ck["state_dict"], strict=True)  # strict=True: raises on any mismatch
    print(f"  missing_keys          : {list(res.missing_keys)}")
    print(f"  unexpected_keys       : {list(res.unexpected_keys)}")
    print(f"  -> strict=True load succeeded; every one of the {len(ck['state_dict'])} "
          f"checkpoint tensors mapped onto a model parameter.")

    print("\n" + "=" * 72)
    print("WEIGHT INTEGRITY CHECK 2 — per-tensor checksums, random-init vs loaded")
    print("=" * 72)
    after = fingerprint(model)
    changed = [k for k in before if before[k] != after[k]]
    unchanged = [k for k in before if before[k] == after[k]]
    print(f"  tensors whose bytes CHANGED after load : {len(changed)} / {len(before)}")
    print(f"  tensors whose bytes are UNCHANGED      : {len(unchanged)} / {len(before)}")
    if unchanged:
        print(f"  (unchanged, expected to be only non-random buffers/constants): {unchanged}")
    print("\n  sample tensors (sha256[:12] of raw bytes):")
    print(f"  {'tensor':<42} {'random-init':>13} {'after load':>13}")
    for k in ["word_emb.2.lut.weight", "in_linear.weight",
              "note_bert1.layers.0.attn.Wqkv.weight",
              "note_bert1.layers.11.mlp.Wo.weight",
              "note_bert1.final_norm.weight"]:
        if k in before:
            print(f"  {k:<42} {before[k]:>13} {after[k]:>13}")

    model.eval()
    return model, ck


def note_list(movement):
    """Reproduce, note for note, the list M2BERT's extractor ends up with — and keep the
    original quarterbeats attached to each row. Shared with build_midi so the two can't
    drift apart on which notes are in and which are out."""
    n, _, _ = prepared_notes(movement)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--movement", default="K279-1")
    ap.add_argument("--random-init", action="store_true",
                    help="control: run the SAME architecture with random weights")
    ap.add_argument("--no-attn-mask", action="store_true",
                    help="reproduce the official script exactly (it passes attn_mask=None)")
    args = ap.parse_args()
    mv = args.movement

    cp = CP(DICT_PATH)
    events = cp.extract_events_stretch_to_4_4(f"midi/{mv}.mid")
    notes = note_list(mv)

    print("\n" + "=" * 72)
    print("ALIGNMENT CHECK — does M2BERT's note list match ours, element for element?")
    print("=" * 72)
    print(f"  events emitted by M2BERT extractor : {len(events)}")
    print(f"  notes in our aligned list          : {len(notes)}")
    assert len(events) == len(notes), (
        f"NOTE COUNT MISMATCH: {len(events)} events vs {len(notes)} notes — alignment unsafe")

    ev_pitch = np.array([int(e[2].value) for e in events])
    our_pitch = notes["midi_clamped"].to_numpy()
    n_bad = int((ev_pitch != our_pitch).sum())
    print(f"  pitch sequence mismatches          : {n_bad}")
    assert n_bad == 0, "PITCH SEQUENCE MISMATCH — row i is not note i; alignment unsafe"
    print("  -> row i of the embedding IS note i. 1:1 correspondence proven, not assumed.")

    # CP is compound-word: each note is ONE sequence position carrying 4 fused sub-tokens
    # (Bar/Position/Pitch/Duration). So there is no token->note aggregation to do.
    words = [[cp.event2word[e.name][f"{e.name} {e.value}"] for e in tup] for tup in events]
    n_notes = len(words)
    max_len = 1024
    chunks, lens = [], []
    for i in range(0, n_notes, max_len):
        c = words[i:i + max_len]
        real = len(c)
        c = c + [cp.pad_word] * (max_len - real)
        chunks.append(c)
        lens.append(real)
    print(f"\n  sliced into {len(chunks)} chunk(s) of {max_len}: real notes per chunk = {lens}")

    model, _ = build_model(cp, random_init=args.random_init)

    print("\n" + "=" * 72)
    print("FORWARD PASS (CPU, inference only, no grad)")
    print("=" * 72)
    outs = []
    with torch.no_grad():
        for idx, (chunk, real) in enumerate(zip(chunks, lens)):
            ids = torch.tensor(np.array([chunk], dtype=np.int64))
            if args.no_attn_mask:
                mask = None
            else:
                # The official script passes attn_mask=None, so the 70 pad slots in the last
                # chunk are attended to as if they were notes. We mask them out instead.
                mask = torch.zeros((1, max_len), dtype=torch.long)
                mask[0, :real] = 1
            hs = model(ids, attn_mask=mask, output_hidden_states=True)["hidden_states"]
            h = torch.stack(hs, dim=1)              # (1, 13, 1024, 768)
            h = h[0, :, :real, :]                   # drop padding -> (13, real, 768)
            print(f"  chunk {idx}: hidden_states={len(hs)} layers, kept shape {tuple(h.shape)}")
            outs.append(h.permute(1, 0, 2).numpy())  # (real, 13, 768)

    emb = np.concatenate(outs, axis=0)              # (n_notes, 13, 768)
    print(f"\n  final embedding tensor: {emb.shape}  (notes, layers[0=input +12], hidden)")
    assert emb.shape[0] == len(notes)

    tag = "_randinit" if args.random_init else ""
    np.save(f"emb/{mv}{tag}_all_layers.npy", emb.astype(np.float32))
    notes[["qb", "midi", "mc", "staff", "voice"]].to_csv(f"emb/{mv}_notes.csv", index=False)
    print(f"  saved emb/{mv}{tag}_all_layers.npy  +  emb/{mv}_notes.csv")


if __name__ == "__main__":
    main()

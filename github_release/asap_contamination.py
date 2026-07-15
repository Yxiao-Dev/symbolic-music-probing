"""Enumerate the ASAP -> DCML-Mozart overlap, for the paper's Limitations section.

M2BERT pretrains on ASAP, and ASAP contains Mozart. The question is exactly which of our test
pieces the model has already seen.

Two things are established by evidence rather than by convention here:

  * WHICH ASAP files pretraining actually used. ASAP ships 1067 performances of 222 pieces,
    but MidiBERT's pipeline (which M2BERT reuses verbatim: main_pretrain.py loads
    `ASAP_song.pkl` and M2BERT's README defers to MidiBERT for ASAP preparation) feeds only
    the 65 files listed in that pickle — all of them `midi_score.mid`, not performances.
  * WHICH pieces those are. ASAP numbers Mozart's sonatas 8-1, 11-3, 12-x in the traditional
    scheme, not by Köchel, and the traditional numbering is not unambiguous across editions.
    So each ASAP score MIDI is matched against all 54 of our score MIDIs by pitch-sequence
    alignment, and the identification is the empirical best match — not a lookup table.
"""
import glob
import json
import os
import pickle
import difflib

import miditoolkit
import numpy as np
import pandas as pd


def pitches(path):
    m = miditoolkit.midi.parser.MidiFile(path)
    ns = sorted([n for i in m.instruments for n in i.notes], key=lambda x: (x.start, x.pitch))
    return [n.pitch for n in ns]


def identify(asap_mid):
    """Best-matching DCML movement, by real (order-sensitive) sequence alignment."""
    pa = pitches(asap_mid)
    scored = []
    for g in sorted(glob.glob("midi/*.mid")):
        r = difflib.SequenceMatcher(None, pa, pitches(g), autojunk=False).ratio()
        scored.append((r, os.path.basename(g)[:-4]))
    scored.sort(reverse=True)
    return scored[0], scored[1], len(pa)


asap = pd.read_csv("asap_metadata.csv")
moz = asap[asap["composer"] == "Mozart"]
pretrain_files = pickle.load(open("ASAP_song.pkl", "rb"))
moz_pretrained = sorted(f for f in pretrain_files if "Mozart" in str(f))

print("=" * 78)
print("ASAP -> DCML Mozart overlap")
print("=" * 78)
print(f"ASAP entries (performances)      : {len(asap)}")
print(f"  of which Mozart                : {len(moz)}  ({moz['folder'].nunique()} distinct works)")
print(f"Files MidiBERT/M2BERT pretrain on: {len(pretrain_files)}  (all midi_score.mid)")
print(f"  of which Mozart                : {len(moz_pretrained)}")
for f in moz_pretrained:
    print(f"      {f}")
print()

print("Identifying every ASAP Mozart piece against our 54 movements (sequence alignment):")
print(f"{'ASAP piece':<22} {'ASAP notes':>10}   {'best match':<10} {'ratio':>6}   {'runner-up':<10} {'ratio':>6}   pretrained?")
print("-" * 108)

rows = []
for folder in sorted(moz["folder"].unique()):
    name = folder.replace("Mozart/", "")
    local = f"asap_check/{name.replace('/', '_')}.mid"
    if not os.path.exists(local):
        continue
    (r1, mv1), (r2, mv2), n = identify(local)
    used = f"{folder}/midi_score.mid" in pretrain_files
    matched = mv1 if r1 > 0.4 else None       # Fantasie 475 is not a sonata; it matches nothing
    rows.append(dict(asap_piece=name, asap_notes=n, dcml_movement=matched,
                     match_ratio=round(r1, 3), runner_up=mv2, runner_up_ratio=round(r2, 3),
                     in_pretraining=used))
    print(f"{name:<22} {n:>10}   {mv1:<10} {r1:>6.3f}   {mv2:<10} {r2:>6.3f}   "
          f"{'YES' if used else 'no'}")

print()
a = pd.read_csv("aligned_all.csv")
movements = sorted(a["movement"].unique())
test_mv = set(movements[::5])
n_tsd_total = int((a["func"] != "OTHER").sum())

contaminated = [r["dcml_movement"] for r in rows if r["in_pretraining"] and r["dcml_movement"]]
print("=" * 78)
print("CONTAMINATION")
print("=" * 78)
tot_notes = tot_tsd = 0
for mv in contaminated:
    sub = a[a["movement"] == mv]
    n_all, n_tsd = len(sub), int((sub["func"] != "OTHER").sum())
    tot_notes += n_all
    tot_tsd += n_tsd
    print(f"  {mv}  {n_all:>5} notes ({n_tsd} T/S/D)   probe split = "
          f"{'TEST (held out)' if mv in test_mv else 'TRAIN'}")

works = sorted({mv.split("-")[0] for mv in contaminated})
print()
print(f"  works overlapping   : {len(works)}  {works}")
print(f"  movements           : {len(contaminated)}  {sorted(contaminated)}")
print(f"  notes               : {tot_notes}  ({tot_tsd} T/S/D = "
      f"{tot_tsd / n_tsd_total * 100:.2f}% of the evaluated corpus)")
print(f"  in the 11 test movements: "
      f"{sorted(set(contaminated) & test_mv) or 'NONE — both fall in the training split'}")

# near miss worth reporting: ASAP holds test movements that pretraining happened not to use
in_asap_not_pretrained = [r["dcml_movement"] for r in rows
                          if not r["in_pretraining"] and r["dcml_movement"]]
near = sorted(set(in_asap_not_pretrained) & test_mv)
print()
print(f"  present in ASAP but NOT in the 65-file pretraining subset: "
      f"{sorted(x for x in in_asap_not_pretrained if x)}")
print(f"    of those, in our test set: {near or 'none'}"
      + ("   <- would have been contaminated test data had the full ASAP been used" if near else ""))

json.dump({"asap_mozart_pieces": rows,
           "contaminated_movements": sorted(contaminated),
           "contaminated_works": works,
           "contaminated_notes": tot_notes,
           "contaminated_notes_tsd": tot_tsd,
           "pct_of_evaluated_corpus": round(tot_tsd / n_tsd_total * 100, 2),
           "contaminated_in_test_split": sorted(set(contaminated) & test_mv),
           "in_asap_but_not_pretrained": sorted(x for x in in_asap_not_pretrained if x),
           "of_those_in_our_test_split": near},
          open("results/asap_contamination.json", "w"), indent=2)
print("\nsaved results/asap_contamination.json")

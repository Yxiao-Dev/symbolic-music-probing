"""Attach harmony labels to notes, then join them onto the M2BERT vectors.

Two different joins, deliberately:
  note -> harmony     : merge_asof(direction="backward") on quarterbeats — a note inherits
                        the last harmony label at or before its onset.
  note -> embedding   : positional. extract_embed.py proved row i of the tensor IS note i
                        (same count, identical pitch sequence), so there is nothing to
                        match on time here, and doing so would only invite off-by-one drift.
"""
import argparse
from fractions import Fraction

import numpy as np
import pandas as pd

from build_midi import prepared_notes

# Revised 2026-07-11: #vii -> D, bII -> S, following standard practice (the Neapolitan is a
# subdominant, the leading-tone chord a dominant). Under the original rule both fell in OTHER,
# and #vii alone was 85% of that class.
FUNC_MAP = {}
for s in ["I", "i", "vi", "VI", "iii", "III"]:
    FUNC_MAP[s] = "T"
for s in ["ii", "IV", "iv", "II", "bII"]:
    FUNC_MAP[s] = "S"
for s in ["V", "v", "vii", "VII", "#vii"]:
    FUNC_MAP[s] = "D"


def qb(x):
    return float(Fraction(str(x)))


def labels_for(movement):
    # Same note filtering/ordering the MIDI and the embeddings were built from — one source
    # of truth, so the label rows cannot drift out of step with the tensor rows.
    n, _, _ = prepared_notes(movement)
    h = pd.read_csv(f"mozart_piano_sonatas/harmonies/{movement}.harmonies.tsv", sep="\t")

    h = h[h["quarterbeats"].notna()].copy()
    h["qb"] = h["quarterbeats"].map(qb)
    h = h[h["numeral"].notna()].sort_values("qb").reset_index(drop=True)

    m = pd.merge_asof(n[["qb", "midi"]], h[["qb", "numeral"]], on="qb", direction="backward")
    m["movement"] = movement
    m["func"] = m["numeral"].map(FUNC_MAP).fillna("OTHER")
    m = m.rename(columns={"qb": "quarterbeats"})
    return m[["quarterbeats", "midi", "movement", "numeral", "func"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--movement", default="K279-1")
    ap.add_argument("--layer", type=int, default=12, help="0=input embedding, 1..12=transformer layers")
    args = ap.parse_args()
    mv, layer = args.movement, args.layer

    lab = labels_for(mv)
    emb = np.load(f"emb/{mv}_all_layers.npy")           # (n_notes, 13, 768)
    order = pd.read_csv(f"emb/{mv}_notes.csv")          # the exact row order of `emb`

    print(f"label rows: {len(lab)}   embedding rows: {emb.shape[0]}   order rows: {len(order)}")
    assert len(lab) == emb.shape[0] == len(order), "row counts disagree — refusing to join"
    # Both were built by the same recipe; prove they really are the same notes in the same order.
    assert np.array_equal(lab["quarterbeats"].to_numpy(), order["qb"].to_numpy()), "qb order differs"
    assert np.array_equal(lab["midi"].to_numpy(), order["midi"].to_numpy()), "midi order differs"
    print("joined positionally: quarterbeats and midi agree row-for-row with the tensor's order.\n")

    v = emb[:, layer, :]                                # (n_notes, 768)
    out = pd.concat(
        [lab.reset_index(drop=True),
         pd.DataFrame(v, columns=[f"d{i}" for i in range(v.shape[1])])],
        axis=1,
    )
    path = f"emb_{mv}.csv"
    out.to_csv(path, index=False)

    print(f"=== notes with no harmony label above them (before first chord): "
          f"{int(lab['numeral'].isna().sum())} ===")
    print("\n=== func distribution ===")
    print(lab["func"].value_counts().to_string())
    print("\n=== numerals landing in OTHER ===")
    print(lab[lab["func"] == "OTHER"]["numeral"].value_counts(dropna=False).to_string())
    print(f"\n=== wrote {path}: {len(out)} notes x ({v.shape[1]} dims from layer {layer} + 5 meta cols) ===")


if __name__ == "__main__":
    main()

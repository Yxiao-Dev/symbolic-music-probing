"""Absolute local key (and absolute chord root) per note, from the DCML harmony columns.

ms3 would do this for us but it won't import on this Python (3.9; it needs typing.TypeAlias),
so the conversion is spelled out here.

`localkey` is a roman numeral *relative to globalkey*, so the absolute tonic is
    global tonic pc + scale-degree offset (read in the GLOBAL mode) + accidental.
`root` is a fifths interval *relative to the local tonic*, so the absolute root is
    local tonic pc + fifths2pc(root).
"""
import re

import numpy as np
import pandas as pd

from build_midi import prepared_notes, qb

PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
MAJ_DEG = {1: 0, 2: 2, 3: 4, 4: 5, 5: 7, 6: 9, 7: 11}   # major scale
MIN_DEG = {1: 0, 2: 2, 3: 3, 4: 5, 5: 7, 6: 8, 7: 10}   # natural minor
ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7}


def key_pc(name):
    """'Bb' -> 10, 'f' -> 5. Case carries the mode, not the pitch."""
    pc = PC[name[0].upper()]
    for ch in name[1:]:
        pc += {"#": 1, "b": -1}[ch]
    return pc % 12


def local_tonic_pc(globalkey, localkey, global_is_minor):
    """Absolute pitch class of the local tonic."""
    m = re.fullmatch(r"([#b]*)([iIvV]+)", str(localkey))
    if not m:
        return np.nan
    acc, roman = m.groups()
    deg = ROMAN[roman.lower()]
    offset = (MIN_DEG if global_is_minor else MAJ_DEG)[deg]
    offset += acc.count("#") - acc.count("b")
    return (key_pc(globalkey) + offset) % 12


def fifths2pc(f):
    return int((7 * f) % 12) if pd.notna(f) else np.nan


def note_harmony(movement):
    """One row per note (same filtering/order as the embeddings), with harmony context.

    Columns: quarterbeats, midi, movement, numeral, func, localkey_pc, localkey_is_minor,
             key_id (0-23), root_pc (absolute chord root, 0-11).
    """
    from make_emb_csv import FUNC_MAP

    n, _, _ = prepared_notes(movement)
    h = pd.read_csv(f"mozart_piano_sonatas/harmonies/{movement}.harmonies.tsv", sep="\t")
    h = h[h["quarterbeats"].notna()].copy()
    h["qb"] = h["quarterbeats"].map(qb)
    h = h[h["numeral"].notna()].sort_values("qb").reset_index(drop=True)

    cols = ["qb", "numeral", "globalkey", "localkey", "globalkey_is_minor",
            "localkey_is_minor", "root"]
    m = pd.merge_asof(n[["qb", "midi"]], h[cols], on="qb", direction="backward")

    m["movement"] = movement
    m["func"] = m["numeral"].map(FUNC_MAP).fillna("OTHER")
    m["localkey_pc"] = [
        local_tonic_pc(g, l, bool(gm))
        for g, l, gm in zip(m["globalkey"], m["localkey"], m["globalkey_is_minor"])
    ]
    m["key_id"] = m["localkey_pc"] * 2 + m["localkey_is_minor"]     # 0..23
    m["root_pc"] = [
        (t + fifths2pc(r)) % 12 if pd.notna(t) and pd.notna(r) else np.nan
        for t, r in zip(m["localkey_pc"], m["root"])
    ]
    return m.rename(columns={"qb": "quarterbeats"})


if __name__ == "__main__":
    d = note_harmony("K331-1")
    print(d[["quarterbeats", "midi", "numeral", "func", "globalkey", "localkey",
             "localkey_pc", "localkey_is_minor", "key_id", "root", "root_pc"]].head(8).to_string(index=False))
    print("\nK331 is A major -> localkey_pc should be 9 for localkey 'I':",
          sorted(d["localkey_pc"].dropna().unique()))

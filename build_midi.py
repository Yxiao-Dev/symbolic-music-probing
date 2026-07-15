"""Build a score MIDI for one movement straight from the DCML notes.tsv.

MuseScore isn't installed, so ms3 can't shell out to export MIDI. Going through
notes.tsv instead is actually the safer route for a probing study: the TSV *is* the score
note list ms3 would export from, and it keeps a note-for-note identity with the
quarterbeats we align on, with no export/quantisation drift.

Three things across the 54 movements need care, none of which K279-1 happened to exercise:

  * Notes in second endings carry no `quarterbeats` (the folded timeline skips them), so
    they cannot be placed on the timeline we align against. Dropped, and counted.
  * M2BERT never reads barlines from the MIDI — it recomputes them by marching
    `ticks_per_bar` forward from each time-signature change. An anacrusis would therefore
    throw every barline in the movement off by the length of the missing beats, so we
    shift the whole movement right until the first *full* bar lands on a bar boundary.
  * Two movements change time signature mid-piece, so the MIDI carries every change.

ticks_per_beat is pinned to 480 to match M2BERT's DEFAULT_RESOLUTION.
"""
import sys
from fractions import Fraction

import pandas as pd
import miditoolkit
from miditoolkit.midi import containers as ct

TPB = 480  # == data_creation.prepare_data.utils.DEFAULT_RESOLUTION


def qb(x):
    return float(Fraction(str(x)))


def pickup_offset(measures):
    """Quarters of silence to prepend so the first full bar starts on a bar boundary."""
    r0 = measures.iloc[0]
    act = qb(r0["act_dur"]) * 4      # act_dur is in whole notes
    nom = qb(r0["timesig"]) * 4
    return nom - act if act < nom else 0.0


def prepared_notes(movement):
    """The note list, filtered and ordered exactly as M2BERT's extractor will end up with.

    `qb` is the ORIGINAL quarterbeat (what we align labels on); `qb_midi` is the shifted
    one actually written to the MIDI. The anacrusis shift is monotonic, so it cannot
    reorder notes.
    """
    n = pd.read_csv(f"mozart_piano_sonatas/notes/{movement}.notes.tsv", sep="\t")
    m = pd.read_csv(f"mozart_piano_sonatas/measures/{movement}.measures.tsv", sep="\t")

    n_total = len(n)
    n_volta = int(n["quarterbeats"].isna().sum())
    n = n[n["quarterbeats"].notna()].copy()

    n_grace = int((n["duration_qb"] == 0).sum())
    n = n[n["duration_qb"] > 0].copy()   # M2BERT drops zero-length notes

    n["qb"] = n["quarterbeats"].map(qb)
    n["qb_midi"] = n["qb"] + pickup_offset(m)
    n["midi_clamped"] = n["midi"].clip(22, 107)   # M2BERT clamps pitch to [22, 107]
    n = n.sort_values(["qb", "midi"], kind="mergesort").reset_index(drop=True)

    stats = dict(total=n_total, volta_dropped=n_volta, grace_dropped=n_grace, kept=len(n))
    return n, m, stats


def timesig_changes(measures, offset):
    """Every time-signature change, at its tick in the shifted timeline.

    Each change is snapped *down* onto the bar grid of the region before it. M2BERT walks
    bars forward from a region's start in fixed `ticks_per_bar` steps and collects a bar's
    notes with a plain onset-window filter that ignores the region boundary — so if a
    region's length isn't a whole number of bars, its final bar overhangs into the next
    region and those notes get emitted twice. (K284-3 changes meter mid-bar, where a
    truncated 2/2 bar and the 3/4 variation's own anacrusis together make one 3/4 bar;
    unsnapped, it duplicated 5 notes.) Snapping makes every region an exact number of
    bars, so the overhang cannot happen.
    """
    m = measures[measures["quarterbeats"].notna()].copy()
    m["qb"] = m["quarterbeats"].map(qb)
    m = m.sort_values("qb")

    raw, last = [], None
    for r in m.itertuples():
        if r.timesig != last:
            num, den = (int(v) for v in str(r.timesig).split("/"))
            tick = int(round((r.qb + offset) * TPB)) if raw else 0
            raw.append([num, den, tick])
            last = r.timesig

    for i in range(1, len(raw)):
        p_num, p_den, p_tick = raw[i - 1]
        ticks_per_bar = int(TPB * p_num * 4 / p_den)
        span = raw[i][2] - p_tick
        raw[i][2] = p_tick + (span // ticks_per_bar) * ticks_per_bar

    return [ct.TimeSignature(numerator=n, denominator=d, time=t) for n, d, t in raw]


def build(movement, out_path, verbose=True, transpose=0):
    """`transpose` shifts every pitch by N semitones. The corpus spans MIDI 29-89, so any
    shift in -5..+6 stays inside M2BERT's 22-107 vocabulary and nothing gets clamped —
    checked, not assumed. func labels are key-relative and so survive transposition
    unchanged."""
    n, measures, stats = prepared_notes(movement)
    offset = pickup_offset(measures)
    ts = timesig_changes(measures, offset)

    midi = miditoolkit.midi.parser.MidiFile()
    midi.ticks_per_beat = TPB
    midi.time_signature_changes = ts
    inst = ct.Instrument(program=0, is_drum=False, name="piano")
    for r in n.itertuples():
        start = int(round(r.qb_midi * TPB))
        end = int(round((r.qb_midi + r.duration_qb) * TPB))
        if end <= start:
            continue
        pitch = int(r.midi_clamped) + transpose
        assert 22 <= pitch <= 107, f"{movement}: transpose {transpose:+d} pushed pitch to {pitch}"
        inst.notes.append(ct.Note(velocity=80, pitch=pitch, start=start, end=end))
    midi.instruments = [inst]
    midi.dump(out_path)

    if verbose:
        sig = "|".join(f"{t.numerator}/{t.denominator}@{t.time}" for t in ts)
        print(f"[{movement}] tsv={stats['total']:>5}  -volta={stats['volta_dropped']:>3}  "
              f"-grace={stats['grace_dropped']:>3}  -> midi={len(inst.notes):>5}  "
              f"pickup_shift={offset:g}q  timesig={sig}")
    assert len(inst.notes) == len(n), "a note was dropped writing the MIDI"
    return n, stats


if __name__ == "__main__":
    mv = sys.argv[1] if len(sys.argv) > 1 else "K279-1"
    build(mv, f"midi/{mv}.mid")

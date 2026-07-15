"""Experiment 16 — the authors' own chroma ablation, and what it can and cannot support.

M2BERT's README publishes an ablation the ISMIR paper omitted for space. Three pretraining
objective configurations, evaluated by FINE-TUNING on the SMCBenchmark tasks:

    RC              token denoising only
    RC + Pianoroll (nochroma)   adds pianoroll prediction, without the chroma term
    RC + Pianoroll (proposed)   adds pianoroll prediction WITH the chroma term

The temptation is to cite this as the mechanism behind our local-key result: "key is decodable
because pretraining explicitly supervised chroma." That reading is wrong, and citing it that way
would contradict our own controls. Our probe finds local key decodable from a RANDOM-INITIALIZED
network at 0.812, *better* than from the pretrained one (0.761). Whatever makes key readable in
the frozen representation, it is not something pretraining added.

What the ablation does support is narrower and, we think, more interesting: the objective really
does target pitch-class content — and even so, that supervision buys only a small amount, and only
under fine-tuning. It never shows up as linear accessibility in the frozen representation, because
pitch-class content is already there in any projection of the notes.

Two scope caveats that must travel with any citation of these numbers:
  * they are FINE-TUNING accuracies on SMCBenchmark, not probes of a frozen representation;
  * they are trained on the REDUCED corpus (no Lakh), so none of the three ablation models is the
    released full-corpus checkpoint we probe.
"""
import json

import pandas as pd

# Transcribed verbatim from M2BERT/README.md, "Additional experiment results".
ABLATION = pd.DataFrame([
    dict(objective="RC (denoising only)", chroma=False, pianoroll=False,
         SGC=.404, BP=.867, DbP=.779, CR=.838, LK=.791, ME=.983,
         VE=.534, OTC=.707, PS=.740, ER=.658, VF=.511, MNID=.719),
    dict(objective="RC + Pianoroll, nochroma", chroma=False, pianoroll=True,
         SGC=.419, BP=.869, DbP=.765, CR=.840, LK=.796, ME=.981,
         VE=.535, OTC=.703, PS=.744, ER=.674, VF=.523, MNID=.724),
    dict(objective="RC + Pianoroll + chroma (proposed)", chroma=True, pianoroll=True,
         SGC=.405, BP=.867, DbP=.768, CR=.847, LK=.804, ME=.982,
         VE=.532, OTC=.725, PS=.742, ER=.667, VF=.536, MNID=.718),
])

TONAL = {"LK": "local key", "CR": "chord recognition"}

print("=" * 84)
print("M2BERT's published objective ablation (fine-tuning on SMCBenchmark, Reduced corpus)")
print("=" * 84)
print(ABLATION[["objective", "CR", "LK", "SGC", "BP", "DbP", "ME"]].to_string(index=False))

print()
print("=" * 84)
print("DECOMPOSITION on the two tonal tasks")
print("=" * 84)
base = ABLATION.iloc[0]
nochroma = ABLATION.iloc[1]
full = ABLATION.iloc[2]

rows = []
for t, name in TONAL.items():
    d_pr = nochroma[t] - base[t]          # what the pianoroll objective adds, without chroma
    d_ch = full[t] - nochroma[t]          # what the chroma term adds on top
    d_all = full[t] - base[t]
    print(f"\n{name} ({t}):")
    print(f"  denoising only                    {base[t]:.3f}")
    print(f"  + pianoroll, no chroma            {nochroma[t]:.3f}   ({d_pr:+.3f})")
    print(f"  + chroma term (the full objective){full[t]:>7.3f}   ({d_ch:+.3f})")
    print(f"  total effect of the pianoroll objective     ({d_all:+.3f})")
    rows.append(dict(task=t, name=name, denoising_only=base[t], pianoroll_nochroma=nochroma[t],
                     full=full[t], chroma_term=round(d_ch, 3), pianoroll_term=round(d_pr, 3),
                     total=round(d_all, 3)))

print()
print("=" * 84)
print("WHAT THIS CAN AND CANNOT BE USED FOR")
print("=" * 84)
deltas = {t: round(full[t] - nochroma[t], 3) for t in
          ["SGC", "BP", "DbP", "CR", "LK", "ME", "VE", "OTC", "PS", "ER", "VF", "MNID"]}
order = sorted(deltas.items(), key=lambda kv: -kv[1])
print("\nthe chroma term's effect across all twelve benchmark tasks (proposed - nochroma):")
for t, d in order:
    tag = "   <- tonal" if t in TONAL else ""
    print(f"  {t:>5} {d:>+7.3f}{tag}")

print("""
CAN be used for:
  * The pretraining objective explicitly supervises pitch-class (chroma) content. That is a design
    fact, and the ablation quantifies what it buys: +0.008 on fine-tuned local key, +0.007 on
    chord recognition, relative to the same objective without the chroma term.

CANNOT be used for:
  * It cannot explain why local key is decodable from our frozen representation. Our control shows
    key is decodable from a RANDOM-INITIALIZED network at 0.812 -- BETTER than from the pretrained
    one (0.761). Nothing pretraining does is responsible for that, and citing this ablation as the
    mechanism behind key decodability would contradict our own Table 1.
  * It cannot be read as chroma supervision *selectively* helping tonal tasks. The largest gain in
    the table is OTC (+0.022), not local key; and the chroma term *hurts* SGC (-0.014). Whatever
    the chroma objective does, it is not a clean tonal intervention.

THE READING WE ADOPT:
  Even an objective built specifically to instill pitch-class content buys only +0.008 on the key
  task, and only after fine-tuning, where the network can reshape its own features. In the frozen
  representation, under a linear probe, it buys nothing at all relative to a random projection.
  Local key is an easy, surface-available quantity: that is what our random-initialized control
  says, and the authors' own ablation is consistent with it rather than a counterweight to it.
""")

pd.DataFrame(rows).to_csv("results/exp16_chroma_ablation.csv", index=False)
json.dump({"source": "M2BERT README.md, 'Additional experiment results'",
           "protocol": "fine-tuning on SMCBenchmark (NOT probing)",
           "corpus": "Reduced (no Lakh) -- not the released full-corpus checkpoint we probe",
           "table": ABLATION.to_dict(orient="records"),
           "tonal_decomposition": rows,
           "caveat": "cannot explain frozen-representation key decodability: our random-init "
                     "control reaches 0.812 vs 0.761 pretrained"},
          open("results/exp16_chroma_ablation.json", "w"), indent=2)
print("saved results/exp16_chroma_ablation.csv + .json")

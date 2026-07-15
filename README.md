# Absolute but Not Fully Relational

Code for the paper **"Absolute but Not Fully Relational: Probing Chord Root, Local
Key, and Harmonic Function in a Pretrained Symbolic Music Transformer."**

YANG XIAO, Biola University.

We probe the frozen representations of a pretrained symbolic-music Transformer
(M2BERT) on the expert-annotated Mozart piano sonatas, asking which aspects of
tonal harmony — absolute chord root, local key, and key-relative T/S/D function —
are linearly accessible, and which are attributable to pretraining rather than to
input statistics. Every probe is run twice: on the pretrained model and on an
architecture-matched random-initialized control.

This repository contains the **analysis code only**. The corpus, the model
checkpoints, and the extracted embeddings are not redistributed here; see
[Data you need to obtain](#data-you-need-to-obtain).

---

## Environment

Python 3.9+. Install dependencies with:

```bash
pip install -r requirements.txt
```

The core stack is `numpy`, `pandas`, `scikit-learn`, `torch`, `transformers`, and
`matplotlib`. Probes are `scikit-learn` logistic regression / MLP; only embedding
extraction needs `torch`.

Two external model repositories must also be importable (they supply the compound-
word tokenizer and the model classes, and are added to `sys.path` at the top of the
extraction scripts):

- `M2BERT/` — the M2BERT code (provides `data_creation.prepare_data.model.CP`, the
  compound-word extractor with `extract_events_stretch_to_4_4`).
- `MidiBERT_official/` — the official MidiBERT-Piano code (provides
  `MidiBERT.model.MidiBert`), needed only for the second-model experiments.

Place both alongside these scripts, or adjust the `sys.path.insert(...)` lines.

---

## Data you need to obtain

| What | Where | Used for |
|------|-------|----------|
| **DCML Annotated Mozart Sonatas** | <https://github.com/DCMLab/mozart_piano_sonatas> (Hentschel et al. 2021) | harmony/key/root labels; expected at `mozart_piano_sonatas/{harmonies,notes}/*.tsv` |
| **M2BERT (code + weights)** | code <https://github.com/york135/M2BERT>, weights <https://github.com/york135/M2BERT_files> | the pretrained representation under study |
| **MidiBERT mirror** | <https://huggingface.co/KooNakata/MIDI-BERT> (backing repo <https://github.com/NakataKoo/MIDI-BERT>) | the second, independently pretrained model |

Expected working directories (created/consumed by the scripts):

```
mozart_piano_sonatas/   # DCML corpus (harmonies/, notes/)
midi/                   # per-movement MIDI synthesized from the corpus note tables
emb/                    # extracted representations (*.npy) — large, not redistributed
results/                # experiment outputs (csv/json) and figures
midibert_ckpt/          # MidiBERT checkpoint + CP dictionary (second model)
```

> **On the second model — read before running exp17.** The official MidiBERT-Piano
> weights are no longer downloadable; the checkpoint used here is an *independently
> pretrained* model of the MidiBERT architecture from the HuggingFace mirror above.
> It is **not** the published MidiBERT-Piano (its Pitch vocabulary is 130 vs. the
> official 88, and its BERT `vocab_size` is 800), and the paper claims nothing about
> the published checkpoint. See the docstring of `midibert_probe.py` for the full
> account.

---

## How to reproduce

### Step 0 — extract representations (prerequisite for everything)

```bash
python run_all.py                     # M2BERT: writes aligned_all.csv + emb/{mv}_all_layers.npy (54 movements)
python extract_randinit_all.py        # architecture-matched random-initialized control
```

`run_all.py` synthesizes MIDI from the corpus note tables, runs frozen M2BERT, and
verifies the note↔representation correspondence per movement (note count + pitch
sequence) before writing anything. `aligned_all.csv` is the note→harmony label
table every experiment reads.

### Step 1 — the experiments

Each script reads `emb/` + `aligned_all.csv`, writes to `results/`, and prints its
own summary. They are independent and can be run in any order once Step 0 is done.

| Script | Produces (paper artifact) |
|--------|---------------------------|
| `exp1_layer_sweep.py` | linear-probe accuracy per layer, pretrained (layer-sweep figure) |
| `exp14_randinit_layer_sweep.py` | the control's own layer sweep (§transposition/layers) |
| `exp2_key.py`, `exp2b_control.py`, `exp2c_control.py` | local-key decodability + controls (attribution table) |
| `exp3_transpose.py`, `exp3b_logreg.py` | transposition-augmentation experiments (§augmentation) |
| `exp4_mlp.py` | nonlinear (MLP) probe (function-readouts table) |
| `exp5_predkey.py` | predicted-key routed decoder (function-readouts table) |
| `exp6_invariance.py` | transposition similarity by layer (invariance figure data) |
| `exp7_bootstrap.py` | movement-level bootstrap; marginal + **paired** CIs (paired-differences table) |
| `exp7b_seeds.py` | seed variance of the controls (§uncertainty) |
| `exp7c_mlp_seed_robust.py` | MLP-seed robustness of the routing-over-MLP gap (§uncertainty) |
| `exp8_layer_select_val.py` | validation-set layer selection (the un-leaked re-selection of layer 9) |
| `exp9_within_movement.py` | within-movement split (the inflated-baseline caveat) |
| `exp10_composition.py`, `exp10b_composition_ci.py`, `exp10c_marginal_ci.py` | composition baseline g(r̂−τ(k̂)) + CIs (function-readouts + paired tables) |
| `exp11_chroma_baseline.py` | chroma-feature baseline, no network (function-readouts table) |
| `exp12_metrics.py` | note / chord-event / movement-macro / macro-recall aggregations (metrics table) |
| `exp13_mapping_sensitivity.py` | five T/S/D conventions (appendix sensitivity table) |
| `exp15_offset_verification.py` | offset-by-offset check of the g(r−τ(k)) target (Remark on the mode-indexed label space) |
| `exp16_chroma_ablation.py` | chroma-concatenation ablation (§pitch-class baseline) |

### Step 2 — the second model

```bash
python midibert_probe.py --all                 # MidiBERT embeddings (all 54 movements)
python midibert_probe.py --all --random-init   # its random-initialized control
python exp17_midibert.py                        # replication of the three findings
python exp17b_midibert_ci.py                    # paired CIs + composition baseline (second-model table)
```

### Step 3 — figures

```bash
python plot_probes.py       # -> results/fig_probes.png     (function readouts vs. controls)
python plot_layers.py       # -> results/fig_layer_sweep.png (linear probe by layer)
python plot_invariance.py   # -> results/fig_invariance.png  (transposition similarity by layer)
```

---

## Shared modules (imported, not run directly)

- `build_midi.py` — synthesize per-movement MIDI from the corpus note tables.
- `keys.py` — key/root/function label derivation (`note_harmony`).
- `make_emb_csv.py` — note→harmony (backward merge on quarterbeats) and note→embedding
  (positional) joins. Imported by `keys.py`, so it is required by every experiment.
- `probe_data.py` — class definitions, majority baseline, per-class recall.
- `extract_embed.py` — frozen-M2BERT forward pass for one movement (driven by `run_all.py`).

---

## Note on `asap_contamination.py`

This script quantifies the pretraining-corpus overlap reported in the Limitations
section (the two ASAP works that also appear in our corpus, ≈4.29% of the labelled
evaluation notes). It has a **data dependency not covered above**: it reads an
`asap_check/` directory containing the ASAP metadata used to identify the overlap.
That directory is not part of this code release. The script is included for
transparency about how the overlap figure was computed; to re-run it you must supply
the ASAP dataset metadata yourself.

---

## Citation

YANG XIAO, Biola University.
*Absolute but Not Fully Relational: Probing Chord Root, Local Key, and Harmonic
Function in a Pretrained Symbolic Music Transformer.* (arXiv link: TODO.)

```bibtex
@misc{xiao2026absolute,
  author = {Xiao, Yang},
  title  = {Absolute but Not Fully Relational: Probing Chord Root, Local Key,
            and Harmonic Function in a Pretrained Symbolic Music Transformer},
  year   = {2026},
  note   = {arXiv: TODO}
}
```

## License

MIT — see [LICENSE](LICENSE).

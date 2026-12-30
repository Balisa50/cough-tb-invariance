# Is cough screening learning the disease, or the phone?

> **Being revised, December 2026.** The first version said the recording site had
> been removed. The check behind that was too weak to support it. Please do not
> cite the September paper.

Cough-audio classifiers for respiratory disease report strong accuracy and then
fail at a new clinic. In August 2026, Zhang et al. ([arXiv 2608.25846][zhang])
ran a cross-dataset evaluation and reported that audio
representations organise by **recording device and dataset rather than by
disease status**, predicted probability tracks **country-level prevalence**,
and acquisition variability matters more than population shift. Cross-dataset
AUC falls below 0.6. A model trained in Zambia scored 0.755 at home and 0.581
on CODA.

That work identified the problem. This repository tests one way of correcting
it, with an evaluation designed to show whether the correction works.

[zhang]: https://arxiv.org/abs/2608.25846

## The claim being tested

> A cough classifier can be made invariant to the recording site, and that
> invariance survives being tested on a country it has never seen.

Two mechanisms, deliberately separable so each can be credited or blamed alone:

- **Device simulation.** Every clip is re-coloured through a randomly sampled
  imaginary microphone: band-limiting, a tilt across the spectrum, two
  resonances, gain, noise floor, occasional saturation. A device that changes
  every epoch cannot identify a site.
- **Adversarial site head.** A second head predicts the site, and its gradient
  is negated on the way back, so the encoder is trained to make the site
  unpredictable from its own features.

## How the claim can fail

Disease accuracy cannot tell you whether the site was removed. So a fresh
**probe** is trained on frozen features and asked to recover the site.

- probe at chance → this probe could not find the site, which is not proof that
  it is gone
- probe still succeeds → the encoder hid the site from its own adversary
  without discarding it, and the invariance claim fails whatever the headline
  number says

Every fold reports `site-leak`, the probe's accuracy above the majority-class
baseline. A gain in accuracy without a fall in site leak is not invariance. It
is a better model that still knows where it is.

## Evaluation

Two rules, enforced in `src/evaluation.py` so they cannot be skipped:

1. **No participant spans a split.** One person contributes many clips.
   Splitting clips at random puts the same larynx on both sides and measures
   memorisation.
2. **The test site is unseen.** Leave-one-site-out means the model cannot
   score well simply by recognising the site.

Reported metric is **specificity at 90% sensitivity**, the WHO triage operating
point, not AUC. Reported alongside is the AUC obtainable from site prevalence
alone, so a model that has learned geography is visible as one. The headline is
the **worst** site, because a screening tool is limited by where it performs
worst.

## Checking the evaluation itself

Validated on a cohort built with **no disease signal at all**, where the label
is reachable only through site prevalence:

| evaluation | AUC |
| --- | --- |
| same-site random split | **0.634** |
| predicting each site's base rate, ignoring audio | **0.637** |
| leave-one-site-out | **0.499** |

A model with no real signal to learn still scores 0.634 on a random split, which is why the leave-one-site-out evaluation is used.
That is the published result reproduced where the ground truth is known.

## Running it

```bash
pip install -r requirements.txt
python run_experiment.py --dataset synthetic     # end to end, no data needed
pytest -q                                        # 17 tests
```

With real audio:

```bash
python run_experiment.py --dataset coughvid --root data/raw/coughvid/public_dataset
python run_experiment.py --dataset coswara  --root data/raw/coswara --meta combined_data.csv
python run_experiment.py --dataset coda     --root data/raw/coda    --meta metadata.csv
```

A full leave-one-country-out sweep is eighteen CPU folds and takes hours, so
`scripts/run_resumable.py` writes each fold to disk as it finishes and skips
what is already there. Re-running continues rather than restarting.

CPU only. No GPU required.

## Data

Any corpus reduces to one table: `filepath`, `participant_id`, `site`, `label`.
Adding a dataset means writing one function in `src/data.py` and changing
nothing else.

- **CODA TB** ([syn31472953](https://www.synapse.org/Synapse:syn31472953)) is
  the target: 2,143 participants across seven countries, four of them African,
  with microbiological ground truth. Access requires Synapse profile validation,
  which requires an identity attestation on institutional letterhead.
- **COUGHVID** ([Zenodo 4048312](https://zenodo.org/records/4048312), CC-BY-4.0)
  is downloaded by `scripts/fetch_coughvid.py` and needs no permission. It is
  the corpus used here: 20,072 crowdsourced submissions,
  of which 2,739 carry a label, an actual cough and a location. COVID rather
  than TB, and self-reported, but recorded on thousands of different handsets,
  which makes the device shift real rather than a proxy for it.
- **Coswara** is likewise open, and its adapter is written but unexercised.

`--dataset synthetic` writes its own WAV files and needs nothing. Those numbers
describe the pipeline, never cough classification, and must not be reported.

## Layout

```
src/evaluation.py   leave-one-site-out, participant grouping, WHO metric
src/audio.py        log-mel features, device simulation
src/models.py       encoder, disease head, adversarial site head, probe
src/data.py         manifest validation and per-dataset adapters
src/train.py        training, the probe audit, baseline vs intervention
run_experiment.py   one command
```

## Status

The COUGHVID result and the paper are being revised. The code and the raw fold
outputs from September are still here.

```bash
python scripts/fetch_coughvid.py                     # 951 MB, checksum verified
python scripts/run_resumable.py --root data/raw/coughvid/public_dataset
```

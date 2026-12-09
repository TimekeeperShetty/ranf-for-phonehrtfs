# Sparse HRTF Upsampling with a Retrieval-Augmented Neural Field

**Deep Learning for Media, final project, Abhijeet Shetty (NYU, Fall 2026)**

How well can a retrieval-augmented neural field (RANF) rebuild a listener's frontal half-circle HRTF from only
13 horizontal-plane measurements, and where does it fail?

This repository is built on the official RANF code from MERL (Masuyama et al., ICASSP 2025, release v1.0.0).
MERL's original README, with full instructions for their code, is kept in
[README_RANF_original.md](README_RANF_original.md).

> **Branch `kemar-horizontal-circle` (3D Audio final project).** This branch adds what is needed to compare RANF
> with a VBAP interpolation on KEMAR
> ([comparison repo](https://github.com/denvashch/3-HRTF-Interpolation-Methods-Comparative-Evaluation)):
>
> - **Sparsity level 24, the full horizontal circle** (`ranf/utils/config.py`): the 72 SONICOM directions at 0°
>   elevation, azimuth 0°–355° every 5° (counter-clockwise, 90° = left ear). The 24 directions every 15° are
>   measured; the other 48 are predicted and scored. This is the same split as the VBAP comparison.
> - **Extra test listeners** (`ranf/utils/subjects.py`): `compute_spec_ild_itd_for_sonicom_datasets.py --extra_sofa`
>   appends listeners such as KEMAR after P0001–P0200 (KEMAR becomes subject index 200). They are always test
>   subjects. Retrieval only picks SONICOM training/validation listeners for them, the model gets a LoRA slot for
>   them (`n_listeners` 201), and the summary reports them separately from the 20 SONICOM test subjects.
> - **`--save_results` in stage 5** now also saves the reconstructed HRIRs (`pred_hrirs` in `prediction.npz`)
>   and keeps `pred_kemar.sofa` / `target_kemar.sofa` (the 48 unseen directions), for the comparison figures.
> - **HPC:** `sbatch --export=ALL,SP_LEVEL=24 hpc/ranf_baseline_1gpu.sbatch` runs RANF and both learning-free
>   baselines with KEMAR (`KEMAR_SOFA` in `hpc/config.sh`). Outputs go to separate `*_kemar` folders
>   (`npzs_kemar`, `sp_level_024_no_azimuth_calibration_kemar`, `ranf_splevel024_kemar`, ...), so the
>   level-13/19 features and results are not touched.
>
> KEMAR is `KEMAR_FreeFieldComp_48kHz.sofa` from the comparison repo (SONICOM grid, 48 kHz). It is not
> minimum-phase, unlike the SONICOM files RANF is trained on. RANF only models log-magnitude spectra and ITD, so
> this does not change its inputs, but its reconstructed HRIRs are minimum-phase plus ITD.

## Table of contents

1. [Idea and goals](#1-idea-and-goals)
2. [Data](#2-data)
3. [Method](#3-method)
4. [Code structure](#4-code-structure)
5. [How to run](#5-how-to-run)
6. [Results and key findings](#6-results-and-key-findings)
7. [Who did what](#7-who-did-what)
8. [References, copyright and license](#8-references-copyright-and-license)

## 1. Idea and goals

A **head-related transfer function (HRTF)** describes how a listener's head and ears filter sound coming from each
direction. It is what makes binaural audio over headphones sound like it comes from outside the head. A personal
HRTF localizes better than a generic one. But measuring one normally needs an anechoic chamber and hundreds of
loudspeaker directions (SONICOM measures 793).

My thesis captures HRTFs at home with a phone: the phone plays sine sweeps while in-ear microphones record. In
practice this gives **13 directions**, all at 0° elevation, from −90° (right ear) to +90° (left ear) in 15° steps.
This class project is the machine-learning part of the thesis. It asks whether a learned HRTF model can fill in the
directions in between.

**Goals**

1. Reproduce the published RANF result on SONICOM so the pipeline can be trusted.
2. Add a new sparsity level, **level 13 (the frontal arc)**: 13 measured inputs on the horizontal plane, and
   24 directions in between to predict (every 5°).
3. Compare RANF with learning-free baselines on that arc. Does the neural model beat simply copying the nearest
   measured direction, or picking the most similar listener from the database?
4. Find where and why the model fails.

## 2. Data

**SONICOM HRTF dataset** ([sonicom.eu](https://www.sonicom.eu/tools-and-resources/hrtf-dataset/), MIT license).

- Free-field-compensated, minimum-phase head-related impulse responses (HRIRs), `*_FreeFieldCompMinPhase_48kHz.sofa`.
- 793 directions per subject over the full sphere, 2 ears, 48 kHz.
- This project uses **subjects P0001–P0200**, the same subset as the RANF paper. That is about 317k HRIRs.
  432 subjects are downloaded on the NYU HPC for later scaling.
- **Features** (RANF preprocessing): for each subject, direction and ear, a log-magnitude spectrum with 129 bins
  (0–24 kHz, 187.5 Hz spacing), plus the interaural time difference (ITD).
- **Split** (`results/ranf_splevel019/config.yaml`): 160 training subjects, 19 validation subjects and
  20 test subjects (P0181–P0200). P0079 is excluded from training because its ITD measurements are atypical, as
  in the paper.
- **Frontal arc (level 13):** the 37 SONICOM directions at 0° elevation from −90° to +90° every 5°. The 13 directions
  every 15° are the "measured" inputs; the other 24 are predicted and scored.

The dataset is not included in this repository. See [How to run](#5-how-to-run).

## 3. Method

**RANF** (retrieval-augmented neural field) predicts a new listener's HRTF at any direction from a few measurements:

1. **Retrieve:** compare the new listener's measured directions with every training listener. Take the 5 most
   similar listeners, matched on ITD.
2. **Neural field:** a network takes a target direction plus the retrieved listeners' HRTFs at that direction.
   It outputs log-magnitude spectra (left and right ear) and the ITD. Inside it: a Conv1d spectrum encoder, a
   Fourier-feature direction embedding, and 4 blocks of BiLSTM + TAC (transform-average-concatenate across the
   5 retrieved listeners). Hidden size is 128.
3. **Adapt:** for a new listener, only small rank-1 LoRA vectors are trained on their measured directions. The shared
   network stays frozen.

**Baselines** (no learning):

- **Nearest neighbour (NN):** copy the HRTF of the closest measured direction.
- **HRTF selection (SEL):** use the whole HRTF of the training listener that best matches the measurements.

**Metrics** (from the Listener Acoustic Personalization (LAP) Challenge 2024), computed only at unmeasured
directions. Each metric is averaged per subject over those directions, then over the 20 test subjects:

- **LSD (dB):** log-spectral distortion, i.e. how wrong the spectral shape (pinna cues) is.
- **ITD error (µs):** error in the left/right timing cue.
- **ILD error (dB):** error in the left/right level cue.

## 4. Code structure

```
ranf-for-phonehrtfs/
├── run_example.sh                  # Full RANF pipeline, stages 1–5 (set paths and sp_level at the top)
├── run_learningfree_methods.sh     # Nearest-neighbour and HRTF-selection baselines
├── preprocess_sonicom.sh           # Copies the SOFA files from the raw SONICOM folder
├── config_template/                # Model/training configs (ranf, nfcbc, nflora, nearest_neighbor, hrtf_selection)
├── ranf/
│   ├── compute_spec_ild_itd_for_sonicom_datasets.py   # Stage 1: SOFA → spectra + ITD features (.npz)
│   ├── compute_distance_matrices_for_spec_itd.py      # Stage 2: listener-to-listener distances for retrieval
│   ├── prepare_single_fold.py                         # Stage 2: train/valid/test split → config.yaml
│   ├── 1_pretraining_neural_field.py                  # Stage 3: multi-subject pretraining
│   ├── 2_adapting_neural_field.py                     # Stage 4: LoRA adaptation to each test subject
│   ├── 3_evaluating_neural_field.py                   # Stage 5: inference + LAP metrics
│   ├── summarize_evaluation_result.py                 # Stage 5: mean/max over subjects → summary.txt
│   ├── evaluating_nearest_neighbor.py                 # Baseline
│   ├── evaluating_hrtf_selection.py                   # Baseline
│   └── utils/
│       ├── config.py                    # Direction sets per sparsity level (incl. my level 13)
│       ├── neural_field_icassp.py       # Network definitions (RANF, NF-CbC, NF-LoRA)
│       ├── sonicom_dataset_retrieval.py # PyTorch datasets with retrieval
│       ├── loss_functions.py, reconstruction.py, util.py
├── hpc/                            # My scripts for running everything on the NYU HPC (see hpc/README.md)
│   ├── config.sh                   # All paths and settings
│   ├── download_sonicom.sh         # Downloads the SONICOM SOFA files
│   ├── make_sonicom_links.sh       # Links P0001–P0200 into the folder RANF reads
│   ├── run_ranf.sh                 # One method × one sparsity level, any range of stages
│   └── ranf_baseline_1gpu.sbatch   # SLURM job: RANF stages 1–5 + both baselines
├── results/                        # Configs and logs of every run reported below (checkpoints not included)
│   ├── ranf_splevel019/            # Paper baseline: training/adaptation/eval logs, figure
│   ├── ranf_splevel013/            # Frontal arc, RANF: training/adaptation/eval logs, figure
│   ├── nearest_neighbor_splevel013/  # Frontal arc, nearest-neighbour baseline: per-subject eval log
│   └── hrtf_selection_splevel013/    # Frontal arc, HRTF-selection baseline: per-subject eval log
├── tests/                          # Unit tests from MERL (pytest)
└── README_RANF_original.md         # MERL's original README
```

**What I changed in MERL's code** (commit `fd66962`, "Add sparsity level 13: frontal horizontal arc"):

- `ranf/utils/config.py`: added `FRONTAL_ARC_DIDXS` (the 37 arc directions, ordered right → front → left),
  `TGTDIDXS013` (the 13 measured inputs), `get_direction_sets(upsample)` and `check_frontal_arc()`. The last one
  checks that every index really points at 0° elevation and the expected azimuth.
- Five scripts each had their own copy of an `if upsample == 3 / 5 / 19 / 100` chain. They now all call
  `get_direction_sets()`, so a new sparsity level only has to be defined in one place.
- For level 13, pretraining uses only the arc directions of the training subjects. Validation and evaluation score
  only the 24 unmeasured arc directions. Stage 5 predicts only the arc and saves `domain_didxs` in `prediction.npz`.
- Levels 3, 5, 19 and 100 behave exactly as before (full sphere, 793 directions).

## 5. How to run

Tested with Python 3.10 on Linux (NYU HPC, one GPU, CUDA 12.1 Singularity image).

**On the NYU HPC (how the results here were produced):** use the scripts in [`hpc/`](hpc/). After setting the
paths in `hpc/config.sh`, and the `#SBATCH` lines and `HPC_DIR` in `hpc/ranf_baseline_1gpu.sbatch`, a whole
experiment is one job:

```bash
sbatch --export=ALL,SP_LEVEL=13 hpc/ranf_baseline_1gpu.sbatch   # frontal arc; SP_LEVEL=19 for the paper baseline
```

See [hpc/README.md](hpc/README.md) for the environment, data download and output locations.

**Anywhere else, with MERL's generic scripts:**

```bash
pip install -r requirements.txt
```

1. Download SONICOM and unzip it (folders `P0001-P0005`, …, `P0196-P0200`). If P0051's 48 kHz folder contains
   `P0050_FreeFieldCompMinPhase_48kHz.sofa`, copy it to `P0051_FreeFieldCompMinPhase_48kHz.sofa`.
2. In `run_example.sh`, set `original_path`, `preprocessed_dataset_path` and `exp_base_path`. Set
   `config_path=config_template/ranf` and `sp_level` to `13` (frontal arc) or `19` (paper baseline).
3. Run `bash run_example.sh`. Change `stage` / `stop_stage` to run single stages. Stage 1 only has to run once.
4. Baselines: set the same paths in `run_learningfree_methods.sh` and run it.

Outputs go to `$exp_base_path/<method>_splevel<NNN>/`: `config.yaml`, `best.ckpt`, `adaptation.ckpt`,
`log/exp.log` (training), `log/adaptation/adaptation.log`, `log/eval/eval.log` (per-subject metrics) and
`log/eval/summary.txt`.

Unit tests: `pip install -r requirements-dev.txt && pytest tests`.

## 6. Results and key findings

### 6.1 Baseline reproduced (level 19, full sphere)

19 measured directions spread over the sphere; errors over the other 774 directions for the 20 test subjects.
Logs are in [`results/ranf_splevel019/`](results/ranf_splevel019/).

| | ITD error (µs) | ILD error (dB) | LSD (dB) |
|---|---|---|---|
| RANF, paper (Table I) | 14.2 | 1.0 | 3.6 |
| **RANF, this repo** | **15.0** | **1.00** | **3.65** |

Pretraining stopped early at epoch 136. The result matches the paper within run-to-run variation, so the
pipeline is trustworthy.

### 6.2 Level 13: frontal arc (13 measured, 24 predicted)

20 test subjects, errors over the 24 unmeasured arc directions. Per-subject metrics are in `log/eval/eval.log` in
[`results/ranf_splevel013/`](results/ranf_splevel013/),
[`results/nearest_neighbor_splevel013/`](results/nearest_neighbor_splevel013/) and
[`results/hrtf_selection_splevel013/`](results/hrtf_selection_splevel013/).

| Method | ITD error (µs) | ILD error (dB) | LSD (dB) |
|---|---|---|---|
| HRTF selection | 14.8 | 1.53 | 6.51 |
| Nearest neighbour | 38.3 | 0.97 | **2.72** |
| **RANF** | **7.86** | **0.55** | 2.82 |

### 6.3 Key findings

- **RANF wins clearly on the binaural cues.** Its ITD error is about 5× lower than nearest neighbour's and its ILD
  error is about half. ITD and ILD are the main cues for left/right localization, and they change smoothly with
  azimuth, so the model can interpolate them well.
- **On spectral shape (LSD), RANF does not beat nearest neighbour** (2.82 vs 2.72 dB). With measurements every 15°,
  the nearest measured direction is at most 5° away, and spectra change little over 5° on the horizontal plane.
- **RANF has a spectral floor of about 2.7 dB.** Even at the 13 directions it was adapted on, its LSD is 2.76 dB.
  So the LSD limit is not only a lack of data between measurements. It also reflects how closely the adapted model
  can fit a single listener (here with rank-1 LoRA vectors). Testing more adaptation capacity is a natural next step.
- **HRTF selection fails for some listeners.** 6 of the 20 test subjects have LSD above 7.4 dB. Borrowing another
  person's whole HRTF only works when a close match exists in the database.
- Level-13 pretraining stopped early at epoch 102 (validation LSD 3.46 dB).

### 6.4 Limitations and next steps

- Per-direction error maps (Stage 5 with `--save_results`) to see which azimuths fail.
- A linear-interpolation baseline for the arc, and scoring the level-19 model on the same 24 arc points.
- Phone-like perturbations: noise in the measured HRTFs and a few degrees of direction error.
- Retraining on all 432 SONICOM subjects (needs RANF's 200-subject assumptions removed).
- Testing on real phone captures (the thesis).

## 7. Who did what

**This was a solo project. All work was done by Abhijeet Shetty:**

- Set up the environment on the NYU HPC (Singularity container, conda environment) and wrote the download, run and
  SLURM scripts in `hpc/`.
- Reproduced the RANF level-19 baseline.
- Designed and implemented sparsity level 13 (frontal arc) in MERL's code, including the refactor to
  `get_direction_sets()`.
- Ran the RANF and learning-free experiments, analyzed the results and wrote this README and the presentation.

The RANF model, training pipeline and baselines were written by MERL (Masuyama et al.). Coding assistance was
provided by Claude (Anthropic), as marked in the commit messages.

## 8. References, copyright and license

```bibtex
@InProceedings{Masuyama2024ICASSP_ranf,
  author    = {Masuyama, Yoshiki and Wichern, Gordon and Germain, Fran\c{c}ois G. and Ick, Christopher and {Le Roux}, Jonathan},
  title     = {Retrieval-Augmented Neural Field for HRTF Upsampling and Personalization},
  booktitle = {IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year      = {2025}
}
```

- Original code: [merlresearch/ranf-hrtf](https://github.com/merlresearch/ranf-hrtf), Copyright (C) 2024
  Mitsubishi Electric Research Laboratories (MERL).
- Released under `AGPL-3.0-or-later`; see [LICENSE.md](LICENSE.md). My changes are released under the same license.
- SONICOM HRTF dataset: MIT license.

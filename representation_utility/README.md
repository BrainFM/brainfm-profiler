# Dataset-Specific Encoding of Image Content Underlies Cross-Dataset Failure in Brain MRI Foundation Models

[![arXiv](https://img.shields.io/badge/arXiv-2610.13027-b31b1b)](https://arxiv.org/abs/2610.13027)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](../LICENSE)
[![Python](https://img.shields.io/badge/Python-3.14-3776ab)](requirements.txt)

Why do frozen foundation models fail on new brain MRI datasets? Code and result tables for probing 8 encoders on 4,167 volumes from 17 public datasets.

<p align="center"><img src="../figures/teaser/fig_teaser_encoders.svg" width="100%" alt="Overview: encoders recognise the sequence within a dataset but lose it on unseen datasets because sequence directions disagree across datasets; removing the dataset signal does not help"></p>

**Frozen encoders recognise the MRI sequence inside every dataset but lose it on an unseen one, because each dataset encodes the sequence along a different direction.**

## Main findings

- **The models already know the MRI sequence, but encode it differently in each dataset.** Within one dataset, every encoder separates T1, T2 and FLAIR well. Across datasets, the feature direction for each sequence changes, so a classifier trained on some datasets points the wrong way on a new one.
- **A simple check warns of failure in advance.** Measuring whether these directions agree across datasets shows which encoder will transfer and, on a new dataset without labels, whether it is likely to fail.
- **Erasing the dataset fingerprint does not help.** Standard removal methods take out the dataset signal but take the sequence information with it, because both lie along the same feature directions.
- **Broad pretraining matters more than brain-specific pretraining.** Only the two models pretrained on many organs and scanners (3DINO, SAM-Med3D) transfer; the two brain-specific models do no better than an untrained network.

## Comparison with related work

Earlier work shows that the dataset is visible in the features, but not why this breaks transfer or whether removing it helps. We answer all three.

| Study | Images | Shift tested | Frozen encoders | Dataset/site decodable | Transfer to unseen data | Explains why transfer fails | Dataset-signal removal |
|---|---|---|:-:|:-:|:-:|:-:|---|
| [Wachinger et al. (2021)](https://github.com/ai-med/Dataset-Bias) | Brain MRI | 17 studies | — | ✅ | ❌ | ❌ | ❌ |
| [Rahbar (2026)](https://github.com/saman-rahbar/scanner-fingerprints) | Brain MRI | Sites within ABIDE I/II | 3 | ✅ | ✅ | Partly | INLP, ComBat |
| [Navarro-González et al. (2026)](https://www.medrxiv.org/content/10.64898/2026.03.23.26348808v2) | Brain MRI | 8 scanners, same 20 subjects (reliability, no transfer) | 5 | ✅ | ❌ | ❌ | ❌ |
| [Germani et al. (2026)](https://doi.org/10.1016/j.media.2026.104258) | Mammography | 10 datasets | 5 | ✅ | ✅ | Partly | DANN, FairDisCO, FADES |
| [Nguyen et al. (2026)](https://github.com/biomedia-mira/mammo-ood) | Mammography | Train on 3 datasets, test on 12 | 15 | ❌ | ✅ | ❌ | ❌ |
| [de Jong et al. (2025)](https://arxiv.org/abs/2501.18055) | Pathology | Medical centres | 10 | ✅ | ✅ | ❌ | ❌ |
| [PathoROB (2025)](https://github.com/bifold-pathomics/PathoROB) | Pathology | 34 centres | 20 | ✅ | ✅ | ❌ | ❌ |
| **This work** | **Brain MRI** | **17 independent datasets** | **8 + 3 controls** | ✅ | ✅ | ✅ | **4 methods, with controls** |

✅ = studied, ❌ = not studied, — = no frozen encoder probed. "Partly" = gives a cause for the failure but does not test it. Full references are in the paper.

## Encoders

| Group | Encoders |
|---|---|
| Baselines | Image statistics, untrained DenseNet-121, MedicalNet, SwinUNETR |
| Brain-specific | BrainIAC, BrainFM |
| General medical | 3DINO, SAM-Med3D |
| Controls | Random-weight 3DINO, z-scored 3DINO, percentile MedicalNet |

Volumes are reoriented to RAS, resampled to 2 mm and cropped or padded to 128³; each encoder then gets its own input scaling (`scripts/extract_fm_embeddings.py`).

## Data

Datasets and embeddings are not redistributed. Download the 17 datasets (sources in the paper) into `DATASETS_DIR`, one subfolder per dataset, and set it in `.env`. Included:

- `results/tables/sampled_scans.csv`: the 4,167 scans used.
- `configs/datasets.yaml`: datasets and metadata CSVs; use `path_rewrite` if a local folder name differs.
- `metadata/`: IXI age and sex ([CC BY-SA 3.0](https://brain-development.org/ixi-dataset/)) and the UPENN-GBM clinical table ([CC BY 4.0](https://doi.org/10.7937/TCIA.709X-DN49)).

Place the OASIS-2 sheet `oasis_longitudinal_demographics.xlsx` ([OASIS](https://sites.wustl.edu/oasisbrains/)) in `$DATASETS_DIR/OASIS-2/` by hand.

## Installation

```bash
git clone https://github.com/BrainFM/brainfm-profiler.git
cd brainfm-profiler/representation_utility
python -m venv .venv
source configs/env.sh              # activates .venv, keeps model caches in weights/
pip install -r requirements.txt
cp .env.example .env               # set DATASETS_DIR; optionally add a Hugging Face token
```

### Foundation model code and weights

Not included. After setup:

```
representation_utility/
├── external/                      # model code, cloned at the commits used for the paper
│   ├── 3DINO/
│   ├── BrainFM/
│   └── SAM-Med3D/
└── weights/
    ├── model_swinvit.pt           # SwinUNETR (baseline)
    ├── brainiac/BrainIAC.ckpt
    ├── 3dino/3dino_vit_weights.pth
    ├── brainfm/assets/brainfm_pretrained.pth
    └── sammed3d/sam_med3d_turbo.pth
```

**1. Model code**, pinned to the commits used (BrainIAC needs none):

```bash
git clone https://github.com/AICONSlab/3DINO.git external/3DINO
git -C external/3DINO checkout 85bd4435c1b2ada41cd34cd15cad17c4d3c88d89
git clone https://github.com/jhuldr/BrainFM.git external/BrainFM
git -C external/BrainFM checkout f1731a15026db790fdbc251ff135ce083917fa56
git clone https://github.com/uni-medical/SAM-Med3D.git external/SAM-Med3D
git -C external/SAM-Med3D checkout f3de1fa10da98e46f49f176773d2b1e306ba131f
```

**2. Checkpoints.** 3DINO is gated: accept the terms on [Hugging Face](https://huggingface.co/AICONSlab/3DINO-ViT), then `hf auth login` or set `HF_TOKEN` in `.env`.

```bash
hf download AICONSlab/3DINO-ViT 3dino_vit_weights.pth \
    --revision 8a00a2bb14becb3fbe955064837322a3217f7ac0 --local-dir weights/3dino
hf download peirong26/BrainFM assets/brainfm_pretrained.pth \
    --revision e8a77e99088d681c594ba306985abba5a5b75cbe --local-dir weights/brainfm
hf download blueyo0/SAM-Med3D sam_med3d_turbo.pth \
    --revision fc482a040ea69cdc9ae576a1d6bd9db02ab1994c --local-dir weights/sammed3d
curl -L -o weights/model_swinvit.pt \
    https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/model_swinvit.pt
```

BrainIAC: get `BrainIAC.ckpt` from the [BrainIAC README](https://github.com/AIM-KannLab/BrainIAC#model-checkpoints) into `weights/brainiac/`. MedicalNet downloads itself on first use.

**3. Verify** the checksums:

```bash
shasum -a 256 -c configs/weights.sha256      # Linux: sha256sum -c configs/weights.sha256
```

3DINO (CC BY-NC-ND 4.0) and BrainIAC weights are for non-commercial use only.

## Reproducing the results

Run from this folder after `source configs/env.sh`:

```bash
# 1. index of all volumes and the per-dataset sample
python scripts/build_index.py

# 2. features and labels
python scripts/features_r1.py                                       # handcrafted
python scripts/extract_embeddings.py --model untrained              # also: medical, selfsup
python scripts/extract_fm_embeddings.py --model 3dino               # also: brainiac, brainfm, sammed3d,
                                                                    #       3dino_rand, 3dino_z, medical_pct
python scripts/qc_factors.py                                        # per-scan acquisition factors
python scripts/content_labels.py                                    # age and sex, where available

# 3. analyses
python scripts/benchmark_fm.py                # dataset decodability, leave-one-dataset-out transfer
python scripts/within_dataset_fm.py           # sequence decodability within each dataset
python scripts/sequence_consistency.py        # direction consistency and centring test, sequence
python scripts/lodo_age_sex.py                # sex and age transfer
python scripts/sex_consistency.py             # direction consistency and centring test, sex
python scripts/failure_prediction.py          # label-free failure prediction
python scripts/removal_lodo.py --reps 3dino   # dataset-signal removal, one run per representation,
python scripts/removal_lodo.py --merge        #   then merge

# 4. figures
python scripts/fig_transfer.py                # transfer per encoder, identification vs transfer
```

`benchmark_fm.py` also reads the committed `decodability.csv` and `pairwise_transfer.csv`.

## Where each result comes from

| Result in the paper | Script | Table in `results/tables/` |
|---|---|---|
| Dataset and acquisition decodability | `benchmark_fm.py` | `decodability_fm.csv` |
| Sequence transfer to an unseen dataset | `benchmark_fm.py` | `lodo_transfer_fm.csv`, `benchmark_fm_summary.csv` |
| Sequence within each dataset | `within_dataset_fm.py` | `within_dataset_fm.csv` |
| Direction consistency and centring, sequence | `sequence_consistency.py` | `sequence_consistency{,_summary}.csv` |
| Sex transfer | `lodo_age_sex.py` | `lodo_age_sex{,_summary}.csv` |
| Direction consistency and centring, sex | `sex_consistency.py` | `sex_consistency{,_summary}.csv` |
| Label-free failure prediction | `failure_prediction.py` | `failure_prediction{,_summary}.csv` |
| Dataset-signal removal | `removal_lodo.py` | `removal_lodo{,_summary}.csv` |

Figures go to `results/figures/`. Scripts not listed here belong to earlier analyses (outputs in `results/archive/`).

## Citation

> Luu, M.S.K.; Tuchinov, B.N.
> Dataset-Specific Encoding of Image Content Underlies Cross-Dataset Failure in Brain MRI Foundation Models.
> arXiv:2610.13027, 2026. https://arxiv.org/abs/2610.13027

```bibtex
@article{luu2026datasetspecific,
  title   = {Dataset-Specific Encoding of Image Content Underlies Cross-Dataset Failure in Brain {MRI} Foundation Models},
  author  = {Luu, Minh Sao Khue and Tuchinov, Bair N.},
  journal = {arXiv preprint arXiv:2610.13027},
  year    = {2026},
  url     = {https://arxiv.org/abs/2610.13027}
}
```

## License

The code is released under the [MIT License](../LICENSE). The datasets and the foundation models keep their own licences and terms of use.

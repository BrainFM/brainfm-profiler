# Dataset-specific encoding of image content underlies cross-dataset failure in brain MRI foundation models

Code and result tables for the preprint **[Dataset-Specific Encoding of Image Content Underlies Cross-Dataset Failure in Brain MRI Foundation Models](https://arxiv.org/abs/2610.13027)**.

Frozen features of medical foundation models are known to retain where a scan came from and to lose accuracy on new datasets. This work asks why. Eight frozen representations are evaluated on 4,167 volumes from 17 public brain MRI datasets by predicting the MRI sequence (T1, T1c, T2, FLAIR) on a dataset held out from training.

<p align="center"><img src="../figures/teaser/fig_teaser_encoders.png" width="100%" alt="Overview: encoders recognise the sequence within a dataset but lose it on unseen datasets because sequence directions disagree across datasets; removing the dataset signal does not help"></p>

**Frozen encoders recognise the MRI sequence inside every dataset but lose it on an unseen one, because each dataset encodes the sequence along a different direction.**
(a) Sequence balanced accuracy within a dataset (open circles) and on a held-out dataset (filled). Only 3DINO and SAM-Med3D keep most of it. (b) Schematic: when the T1→T2 direction is the same in every dataset, a probe trained on A–C works on a new dataset, even if the datasets sit in different places; when the directions differ, it fails. Direction consistency is measured per held-out dataset and tracks transfer. (c) Removing the dataset signal from 3DINO features with four methods never raises transfer above the uncorrected 0.72, and no encoder gains, because dataset and sequence share feature directions.

## Main findings

- Every representation identifies the source dataset (balanced accuracy 0.84–0.95) and recognizes the sequence within a dataset (0.84–0.97).
- On an unseen dataset, only the broadly pretrained 3DINO (0.72) and SAM-Med3D (0.69) keep the sequence. All others, including two brain-specific foundation models, fall to 0.44–0.55. Controls attribute the advantage to pretraining.
- Transfer follows **direction consistency**: whether the directions that separate the sequences agree across datasets. It explains which held-out datasets fail (for the sequence and for sex), ranks representations from the training datasets alone, and, computed on an unlabelled new dataset, warns of failure better than confidence-based estimators.
- Removing the dataset signal (INLP, LEACE, CORAL, adversarial), each against a matched control, never improves sequence transfer, because dataset and sequence share feature directions. A centring test shows when alignment can help instead.

## Comparison with related work

Earlier studies show that frozen features encode where a scan came from and fail on new datasets. This work explains why the failure happens and why removing the dataset signal does not fix it.

| Study | Images | Domains | Frozen encoders | Source decodable | Transfer to unseen domains | Explains the failure | Dataset-signal removal |
|---|---|---|---|:-:|:-:|:-:|---|
| Wachinger et al. (2021) | Brain MRI | 17 studies | – | ✓ | – | – | – |
| Rahbar (2026) | Brain MRI | Sites of ABIDE I/II | 3 SwinUNETR (brain, CT, untrained) | ✓ | ✓ (held-out sites) | Partly (says the target is weakly encoded) | INLP, ComBat |
| Mielcarz et al. (2026) | Brain MRI | 7 simulated artifacts | 5 brain and medical FMs | – | – | – | – |
| Germani et al. (2026) | Mammography | 10 datasets | Several | ✓ | ✓ | Partly (shortcut-risk diagnostics) | Adversarial, worst-group |
| Nguyen et al. (2026) | Mammography | 3 training, 12 test datasets | 15 | – | ✓ | – | – |
| de Jong et al. (2025); PathoROB (2025) | Pathology | Up to 34 centres | 10–20 | ✓ | ✓ | – | – |
| **This work** | **Brain MRI** | **17 public datasets** | **8, plus 3 controls** | ✓ | ✓ (sequence, sex) | ✓ (direction consistency, centring test) | **INLP, LEACE, CORAL, adversarial, each with a matched control** |

✓ = studied, – = not studied. "Explains the failure" means the study identifies what in the features makes transfer fail. Here the cause is that datasets encode the content along different directions, and a centring test separates this from a per-dataset shift. Full references are in the paper.

## Data

The 17 datasets are public and must be downloaded from their original sources under their own licences (see the paper for the list and references). The images and the extracted embeddings are not redistributed here. The repository contains only per-scan descriptors (shape, voxel spacing, orientation, intensity range) and the following lists and labels:

- `results/tables/sampled_scans.csv`: the 4,167 scans used (dataset, patient, image ID, sequence).
- `configs/datasets.yaml`: the datasets and their metadata CSVs (in `../characterization/metadata/`). Image paths in the CSVs are relative to `DATASETS_DIR`, the folder that holds one subfolder per dataset (`IXI/`, `NFBS/`, `BraTS25/`, ...). Set it in `.env`. If a local folder is named differently, use `path_rewrite`.
- `metadata/`: age and sex for IXI (ID, sex and age only, from the IXI demographics sheet; IXI data are CC BY-SA 3.0, https://brain-development.org/ixi-dataset/) and the UPENN-GBM clinical table (TCIA, CC BY 4.0, https://doi.org/10.7937/TCIA.709X-DN49).

Age and sex for the other datasets are read from files that come with each download. One of them must be placed by hand: the OASIS-2 demographics sheet `oasis_longitudinal_demographics.xlsx` from https://sites.wustl.edu/oasisbrains/ goes in `$DATASETS_DIR/OASIS-2/`.

## Representations

| Group | Representations |
|---|---|
| Baselines | Handcrafted image statistics, untrained 3D DenseNet-121, MedicalNet (ResNet-34), SwinUNETR (self-supervised on CT) |
| Brain-specific foundation models | BrainIAC, BrainFM |
| Broadly pretrained medical foundation models | 3DINO, SAM-Med3D |

Controls: 3DINO with random weights, 3DINO with z-score input, MedicalNet with percentile input.

All volumes are reoriented to RAS, resampled to 2 mm and cropped or padded to 128³. Each encoder then gets only its own input size and intensity scaling (see `scripts/extract_fm_embeddings.py`).

## Installation

```bash
git clone https://github.com/BrainFM/brainfm-profiler.git
cd brainfm-profiler/representation_utility
python -m venv .venv
source configs/env.sh              # activates .venv, keeps model caches in weights/
pip install -r requirements.txt
cp .env.example .env               # set DATASETS_DIR; optionally add a Hugging Face token
```

Tested with Python 3.14 and the versions pinned in `requirements.txt`.

### Foundation model code and weights

The model code and checkpoints are not included. After setup, this folder should contain:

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

**1. Model code.** Only three repositories are imported (BrainIAC is rebuilt with MONAI's ViT, so its code is not needed):

```bash
git clone https://github.com/AICONSlab/3DINO.git external/3DINO
git -C external/3DINO checkout 85bd4435c1b2ada41cd34cd15cad17c4d3c88d89
git clone https://github.com/jhuldr/BrainFM.git external/BrainFM
git -C external/BrainFM checkout f1731a15026db790fdbc251ff135ce083917fa56
git clone https://github.com/uni-medical/SAM-Med3D.git external/SAM-Med3D
git -C external/SAM-Med3D checkout f3de1fa10da98e46f49f176773d2b1e306ba131f
```

No extra installation is needed: the scripts add these folders to the Python path themselves.

**2. Checkpoints.** The 3DINO weights are gated: accept the terms on https://huggingface.co/AICONSlab/3DINO-ViT, then log in with `hf auth login` or set `HF_TOKEN` in `.env`.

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

BrainIAC is distributed through the link in the [BrainIAC README](https://github.com/AIM-KannLab/BrainIAC#model-checkpoints). Download `BrainIAC.ckpt` from there and save it as `weights/brainiac/BrainIAC.ckpt`. MedicalNet (ResNet-34) needs no manual step: MONAI downloads it from `TencentMedicalNet/MedicalNet-Resnet34` into `weights/hf_cache/` on first use.

**3. Check** that the files are identical to the ones used for the paper:

```bash
shasum -a 256 -c configs/weights.sha256      # Linux: sha256sum -c configs/weights.sha256
```

The checkpoints keep their own licences. The 3DINO weights (CC BY-NC-ND 4.0) and BrainIAC (Mass General Brigham non-commercial licence) are for non-commercial use only.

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

`benchmark_fm.py` reuses `results/tables/decodability.csv` and `pairwise_transfer.csv` from earlier analyses; both are committed.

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

The committed tables are the ones behind the reported numbers. Figures are written to `results/figures/`. Other scripts in `scripts/` belong to earlier analyses and are not needed for the paper. Their outputs are kept in `results/archive/` (see its README).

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

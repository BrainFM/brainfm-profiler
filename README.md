# brainfm-profiler

Code and results for profiling public brain MRI datasets for foundation model development.

This repository accompanies the paper
**[A Structured Review and Quantitative Profiling of Public Brain MRI Datasets for Foundation Model Development](https://www.mdpi.com/2313-433X/11/12/454)**
(*Journal of Imaging*, 2025, 11(12), 454; preprint: [arXiv:2510.20196](https://arxiv.org/abs/2510.20196)).
It also contains new experiments added after the paper was published: a cross-dataset probing study of frozen representations from eight encoders, including brain-specific and general medical foundation models, on 17 public datasets (`representation_utility/`). These experiments are described in the preprint **[Dataset-Specific Encoding of Image Content Underlies Cross-Dataset Failure in Brain MRI Foundation Models](https://arxiv.org/abs/2610.13027)**.

<p align="center"><img src="figures/teaser/fig_teaser_review.png" width="100%" alt="Four levels of profiling public brain MRI datasets (dataset, image, preprocessing, feature), each with a check to run before pooling datasets for foundation-model training"></p>

**We profile public brain MRI datasets at four levels, from the whole dataset down to learned features, and turn each level into a check to run before pooling datasets for foundation-model training (blue boxes).**
(1) Dataset level: size, disease and modality of 55 public datasets; one cohort, UK Biobank, is far larger than the rest (subjects per dataset, log scale). (2) Image level: per-scan voxel size, orientation and intensity of 17 datasets; there is no common format. (3) Preprocessing: the effect of each step on these statistics (real IXI scan before and after skull stripping); scans become consistent within a dataset. (4) Feature level: DenseNet121 features of NFBS and IXI can still be told apart after preprocessing (schematic of the case study in `covariate_shift/`). The [probing study](representation_utility/README.md) tests whether this shift hurts foundation models.

## How this review compares with earlier ones

Earlier surveys list datasets but do not measure the images. Some are too broad, covering every body part, and others are too narrow, covering one disease. This review is the only one that covers all four levels, and its code is released.

| Work | Scope | Brain MRI datasets | Dataset catalogue | Image statistics measured | Preprocessing effects measured | Learned features checked | Code |
|---|---|---|:-:|:-:|:-:|:-:|:-:|
| MedSegBench (Kuş & Aydin, 2024) | Segmentation, all modalities | 1 of 35 | ✓ | – | – | – | ✓ |
| Dishner et al. (2024) | MRI of all body parts | 49 of 110 | ✓ | – | – | – | – |
| Yearley et al. (2022) | Glioma registries | Glioma only | ✓ | – | – | – | – |
| Andaloussi et al. (2024) | Adult glioma | Glioma only | ✓ | – | – | – | – |
| Bonato et al. (2025) | BraTS challenges 2012–2025 | BraTS only | ✓ | – | – | – | – |
| **This review** | **Adult 3D structural brain MRI** | **55** | ✓ | ✓ (17 datasets) | ✓ (5 steps) | ✓ | ✓ |

✓ = covered, – = not covered. The image level covers voxel spacing, orientation and intensity. The preprocessing level covers bias field correction, intensity normalization, skull stripping, registration and interpolation. The feature level checks whether datasets can still be told apart in DenseNet121 features. The [probing study](representation_utility/README.md#comparison-with-related-work) extends the feature level to eight encoders and 17 datasets.

## What is in this repository

| Folder | Contents | Used in |
|---|---|---|
| `characterization/` | Literature search, per-scan metadata extraction (shape, voxel spacing, orientation, intensity), image-level analysis, and the corpus composition figure | Paper and new experiments |
| `characterization/metadata/` | One CSV per dataset with the per-scan descriptors | Paper and new experiments |
| `preprocessing/` | Preprocessing pipeline: histogram-matching intensity normalization, N4 bias field correction (SimpleITK), FSL BET skull stripping, and ANTs SyN registration to MNI152 | Paper |
| `covariate_shift/` | Residual covariate shift between NFBS and IXI after preprocessing, using DenseNet121 features of a central axial slice | Paper |
| `figures/` | Preprocessing example figures from the paper; `figures/teaser/` holds the TikZ sources of the two overview figures | Paper and new experiments |
| `representation_utility/` | Probing study of frozen representations: embedding extraction, dataset and sequence probes, leave-one-dataset-out transfer, and removal of the dataset signal | New experiments |
| `arxiv/` | LaTeX source, figures and PDF of the preprint for the new experiments | New experiments |

## Probing study of frozen representations

The probing study of frozen representations on 17 public datasets has its own README with findings, installation, reproduction steps and citation: **[representation_utility/README.md](representation_utility/README.md)**.

## Installation

```bash
git clone https://github.com/BrainFM/brainfm-profiler.git
cd brainfm-profiler
```

For the paper code (`characterization/`, `preprocessing/`, `covariate_shift/`):

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

`preprocessing/` also needs [FSL](https://fsl.fmrib.ox.ac.uk/fsl/) for skull stripping.

## Data

The datasets are not redistributed. Download them from their original sources, listed in the paper, into one folder with one subfolder per dataset, and set the environment variable `DATASETS_DIR` to that folder. The scripts in `representation_utility/` also read it from `representation_utility/.env`, and `source representation_utility/configs/env.sh` exports it for the rest of the repository. Image paths in the metadata CSVs in `characterization/metadata/` are relative to `DATASETS_DIR`. If a local folder is named differently, use `path_rewrite` in `representation_utility/configs/datasets.yaml`.

## Citation

If you use the dataset review and profiling code, please cite:

> Luu, M.S.K.; Benedichuk, M.V.; Roppert, E.I.; Kenzhin, R.M.; Tuchinov, B.N.
> A Structured Review and Quantitative Profiling of Public Brain MRI Datasets for Foundation Model Development.
> *Journal of Imaging* **2025**, *11*(12), 454. https://doi.org/10.3390/jimaging11120454

```bibtex
@article{luu2025brainmri,
  title     = {A Structured Review and Quantitative Profiling of Public Brain {MRI} Datasets for Foundation Model Development},
  author    = {Luu, Minh Sao Khue and Benedichuk, Margaret V. and Roppert, Ekaterina I. and Kenzhin, Roman M. and Tuchinov, Bair N.},
  journal   = {Journal of Imaging},
  volume    = {11},
  number    = {12},
  pages     = {454},
  year      = {2025},
  publisher = {MDPI},
  doi       = {10.3390/jimaging11120454},
  url       = {https://www.mdpi.com/2313-433X/11/12/454}
}
```

Citation metadata is also in [CITATION.cff](CITATION.cff). For the probing study, cite the preprint listed in [representation_utility/README.md](representation_utility/README.md#citation).

## License

The code is released under the [MIT License](LICENSE). The public datasets and the foundation models used here keep their own licenses and terms of use.

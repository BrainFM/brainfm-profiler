# Profiling Public Brain MRI Datasets for Foundation Model Development

[![Journal of Imaging](https://img.shields.io/badge/J.%20Imaging-2025-1f6feb)](https://www.mdpi.com/2313-433X/11/12/454)
[![arXiv](https://img.shields.io/badge/arXiv-2510.20196-b31b1b)](https://arxiv.org/abs/2510.20196)
[![arXiv](https://img.shields.io/badge/arXiv-2610.13027-b31b1b)](https://arxiv.org/abs/2610.13027)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

| | Paper | Code |
|---|---|---|
| 📄 Review and profiling of 55 public datasets | [A Structured Review and Quantitative Profiling of Public Brain MRI Datasets for Foundation Model Development](https://www.mdpi.com/2313-433X/11/12/454) (J. Imaging 2025) | `characterization/` `preprocessing/` `covariate_shift/` |
| 🧠 Probing 8 encoders on 17 datasets | [Dataset-Specific Encoding of Image Content Underlies Cross-Dataset Failure in Brain MRI Foundation Models](https://arxiv.org/abs/2610.13027) (arXiv 2026) | [`representation_utility/`](representation_utility/README.md) |

<p align="center"><img src="figures/teaser/fig_teaser_review.svg" width="100%" alt="Four levels of profiling public brain MRI datasets (dataset, image, preprocessing, feature), each with a check to run before pooling datasets for foundation-model training"></p>

**Four levels of profiling, from dataset to learned features, each turned into a check to run before pooling datasets.**

## How this review compares with earlier ones

A catalogue alone cannot tell if datasets can be pooled. Scans differ in size and orientation, and even after preprocessing a model can still tell the datasets apart.

| Work | Scope | Brain MRI datasets | Catalogue | Image | Preprocessing | Features | Code |
|---|---|:-:|:-:|:-:|:-:|:-:|:-:|
| [MedSegBench (2024)](https://github.com/zekikus/MedSegBench) | All modalities · segmentation tasks | 1 of 35 | ✅ | ❌ | ❌ | ❌ | ✅ |
| [Dishner et al. (2024)](https://doi.org/10.1002/jmri.29101) | MRI of all body parts · any condition | 49 of 110 | ✅ | ❌ | ❌ | ❌ | ❌ |
| [Yearley et al. (2022)](https://doi.org/10.1093/noajnl/vdac099) | Clinical and molecular registries · glioma | — (no imaging) | ✅ | ❌ | ❌ | ❌ | ❌ |
| [Andaloussi et al. (2024)](https://arxiv.org/abs/2409.00109) | Brain MRI · adult glioma | 28 | ✅ | ❌ | ❌ | ❌ | ❌ |
| [Bonato et al. (2025)](https://doi.org/10.3390/s25061838) | Brain MRI · BraTS challenges 2012–2024 | BraTS editions only | ✅ | ❌ | ❌ | ❌ | ❌ |
| **This review** | **Adult 3D brain MRI · healthy and any disease** | **55** | ✅ | ✅ | ✅ | ✅ | ✅ |

✅ = covered, ❌ = not covered. Brain MRI datasets: number of brain MRI datasets reviewed ("x of y" when the review also covers other data). For more feature-level results, see the [probing study](representation_utility/README.md#comparison-with-related-work).

## Repository layout

| Folder | Contents |
|---|---|
| `characterization/` | Literature search, per-scan metadata, image-level analysis |
| `preprocessing/` | Intensity normalization, N4, skull stripping, MNI registration |
| `covariate_shift/` | NFBS vs IXI feature shift after preprocessing |
| `representation_utility/` | Probing study of frozen encoders ([README](representation_utility/README.md)) |
| `figures/` | Paper figures and teaser TikZ sources |
| `arxiv/` | LaTeX source of the probing preprint |

## Installation

```bash
git clone https://github.com/BrainFM/brainfm-profiler.git && cd brainfm-profiler
pip install -r requirements.txt   # FSL is also needed for preprocessing/
```

The probing study has its own setup in [representation_utility/README.md](representation_utility/README.md).

## Data

Datasets are not redistributed. Download them (sources in the paper) into one folder, one subfolder per dataset, and point `DATASETS_DIR` to it. Paths in `characterization/metadata/` are relative to `DATASETS_DIR`.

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

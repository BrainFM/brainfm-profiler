# Earlier analyses

Tables and figures from analyses run before the preprint. They are not used in the paper and are kept for reference only.

| Files | Script |
|---|---|
| `variance_explained`, `fig1_decodability` | `analyze_representations.py` |
| `lodo_transfer`, `within_dataset`, `retrieval_purity`, `fig2_transfer` | `cross_dataset_transfer.py` |
| `drus_ranking`, `drus_validation`, `fig3_drus` | `dataset_utility.py` |
| `geometry_transferability{,_corr}` | `geometry_transferability.py` |
| `holdout_recommendation` | `guidelines.py` |
| `isolation_predictor{,_correlations}`, `fig_isolation_predictor` | `isolation_predictor.py` |
| `invariance_lodo`, `invariance_stability` | `invariance.py`, `invariance_stability.py` |
| `debias_*`, `fig_debias_tradeoff` | `debias.py`, `debias_analysis.py` (INLP) |
| `leace_comparison` | `leace_analysis.py` |
| `coral_*` | `coral_analysis.py` |
| `adversarial_*` | `adversarial_removal.py` |
| `removal_comparison`, `removal_fm` | `removal_comparison.py`, `removal_fm.py` |
| `entanglement`, `fig_entanglement` | `entanglement.py` |
| `conditional_erasure{,_summary}` | `conditional_erasure.py` |
| `cap_pilot_gates`, `fig_cap_pilot` | `cap_setup.py`, `cap_simulate.py`, `cap_embed.py`, `cap_pilot.py` |
| `sanity_pca_*` | `extract_embeddings.py` (PCA check of the CNN embeddings) |
| `dataset_composition` | no longer produced |

The scripts still write to `results/tables/` and `results/figures/`, not to this folder. Some of them read tables written by another script in this list (for example `lodo_transfer.csv`), so run the producing script first.

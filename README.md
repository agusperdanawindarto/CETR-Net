# CETR-Net — Counterfactual Evidence-Constrained Topology Refinement

**Evaluating Evidence-Constrained Topology Refinement for Retinal Vessel Segmentation: A Multi-Seed Empirical Study**

Research manuscript prepared for **SN Computer Science (Springer Nature)**; not published or accepted. Evidence revision: 3 December 2026. The locked primary result is negative: CETR-Net does not outperform the independently trained backbone.

## Research questions and contributions

- **RQ1 / C1 — Controlled factorized evaluation.** Controlled factorized evaluation of evidence-constrained topology refinement. Seven head variants and a shared seed-matched frozen backbone disentangle observed effects of natural versus counterfactual supervision, geometry and probability statistics, appearance evidence, and symmetric versus asymmetric correction weights. This design evaluates the added correction mechanism rather than treating increased model complexity as evidence of benefit.
- **RQ2 / C2 — Direction-specific correction reliability.** Direction-specific empirical characterization of correction reliability. The locked paired Dice comparison and visual-group bootstrap quantify the net benefit of refinement, while a retrospective audit of 600 archived prediction pairs distinguishes correct and erroneous additions from correct and erroneous deletions. This reveals why the measured overlap can deteriorate despite individual successful edits and provides a reproducible diagnostic criterion for future selective refiners. Nine later comparator evaluations contextualize the findings without changing the locked contrast.

## Research framework

![Research framework](figures/springer_20261203/Fig02_Research_Framework.png)

FIVES: 800 image/mask records (official 600 development / 200 test); two development records excluded; 508 training and 90 validation records per seed; 200 official test annotations, 197 screened visual groups and 199 distinct image hashes. RGB resized to 512 x 512 and divided by 255; masks nearest-neighbor and binarized. Backbone training augmentation only. Seeds 42, 123, 2025. Validation-only checkpoint selection; fixed threshold 0.5. Test proposals do not receive reference labels.

## Architecture

![Baseline and proposed architecture](figures/springer_20261203/Fig04_Baseline_Proposed_Architecture.png)

Independent encoder-decoder: 45 epochs, Adam 1e-4, batch 4; seven frozen-backbone head variants per seed, eight epochs, Adam 3e-4. CDES (training-only opposing perturbations), IECTR (appearance/statistics/geometry), ATCO (asymmetric action weights 0.45/0.75, symmetric 0.30/0.30, soft-clDice weight 0.025). No joint end-to-end optimization. MaskVSC is a methodological predecessor and unsuccessful adapted comparator; U-Net and Attention U-Net are exploratory supplementary comparators. Other cited methods provide context, not executed comparisons.

## Results: all 33 evaluations

| Configuration | Scope | Dice mean | Dice SD | IoU mean | clDice mean |
|---|---|---:|---:|---:|---:|
| Independent backbone | Locked | 0.851540 | 0.001420 | 0.749034 | 0.871657 |
| Natural full symmetric | Locked | 0.849690 | 0.001428 | 0.746154 | 0.870457 |
| Break only | Locked | 0.849537 | 0.000762 | 0.746062 | 0.870684 |
| False-link only | Locked | 0.850137 | 0.001175 | 0.746830 | 0.870423 |
| Dual full symmetric | Locked | 0.849384 | 0.001349 | 0.745624 | 0.870468 |
| Dual geometry | Locked | 0.846104 | 0.000712 | 0.741045 | 0.866646 |
| Dual confidence | Locked | 0.848910 | 0.001435 | 0.744859 | 0.870072 |
| **CETR-Net (locked primary)** | Locked | 0.849389 | 0.001374 | 0.745639 | 0.870490 |
| U-Net | Exploratory | 0.849791 | 0.003333 | 0.746894 | 0.871630 |
| Attention U-Net | Exploratory | 0.848258 | 0.002556 | 0.744742 | 0.869203 |
| Adapted MaskVSC (failed adaptation) | Exploratory | 0.053429 | 0.069529 | 0.028490 | 0.025966 |

Mean primary Dice difference -0.002152, negative in all three seeds. Full appearance evidence improves weaker routing controls; asymmetry contributes negligible benefit. All seven head variants fall below the backbone in mean Dice. Adapted MaskVSC's ViG stage failed; its low scores do not establish superiority over the published algorithm.

![Evaluation protocol](figures/springer_20261203/Fig05_Training_Test_Evaluation_Integrity.png)

24 locked evaluations (3 backbones + 21 heads), 9 later exploratory evaluations on the already-exposed test, 6,600 masks. Grouped macro Dice, IoU, clDice, sample SD across seeds; 2,000 paired group-bootstrap resamples per seed for the locked primary contrast. No post-test model selection or threshold fitting.

## Retrospective reliability audit

600 matched pairs, 85,529 changed pixels: 11,540 correct additions, 41,412 false additions, 26,826 false deletions, 5,751 correct deletions. **79.78% harmful** (68,238), 21.79% of additions and 17.65% of deletions correct; net 50,947 additional disagreements. 170/197 visual groups lost Dice in every seed. These pooled descriptive counts are not independent patients or candidate-level clinical connectivity accuracy.

![Fixed-index comparisons](figures/springer_20261203/Fig11_Qualitative_Comparison_seed42.png)

All panels use actual archived masks for fixed indices 001, 080, 160, not score-selected. Seed 42 is in the manuscript; seeds 123 and 2025 are supplementary. Dice/IoU independently reconciled for 45 displayed masks; clDice from the archived scores. Selected FIVES RGB and annotation panels: Jin et al. (2022), Scientific Data 9, 475, [paper](https://doi.org/10.1038/s41597-022-01564-3), [dataset](https://doi.org/10.6084/m9.figshare.19688169), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Resized and arranged; full raw data, individual source mask archives and weights are excluded.

## Evidence and reproduction

- [Original frozen metrics (2 December)](results/release_20261202/README.md) — [33 evaluations](results/release_20261202/per_configuration_metrics.csv), [6,600 records](results/release_20261202/per_record_all_6600.csv), [prediction hashes](results/release_20261202/prediction_sha256_manifest.csv), [checkpoint hashes](results/release_20261202/checkpoint_sha256_manifest.csv), [paired exploratory bootstrap](results/release_20261202/exploratory_paired_bootstrap.csv).
- [New diagnostic evidence](results/release_20261203/README.md) — [600 record pairs](results/release_20261203/primary_pixel_edit_diagnostics_600.csv), [591 group differences](results/release_20261203/primary_group_deltas_591.csv), [directional summary](results/release_20261203/directional_edit_summary.json), [45 comparison records](results/release_20261203/qualitative_comparison_45_records.csv).
- [All 11 current figures](figures/springer_20261203/README.md) — Figures 2, 4, 5 native vector PDF/SVG; supplementary comparisons for other seeds.
- [Reproduction scripts](scripts/diagnostics_20261203/README.md), [frozen test plan](protocol/frozen_fives_v2_test_plan.json), [manuscript alignment](results/release_20261203/manuscript_alignment.json).

Original metrics remain at commit 182cc64a61ccb60c7bd6b8dabd5fac1cf77a5412. Full binary predictions and checkpoints are retained locally and verifiable against the public hashes. No credentials or private dataset bundles are distributed. No external validation, latency/FLOPs, patient-level independence or candidate-level error-rate claim. Full manuscript submission files are retained by the authors; earlier IEEE V5 files in manuscript/ are historical, not the current Springer manuscript.

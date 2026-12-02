# Supplementary evidence release - 2 December 2026

All 33 configuration-seed evaluations (24 locked primary-suite and 9 supplementary) are technically complete; 6,600 prediction masks verified locally. The nine supplementary comparisons use already-exposed FIVES V2 and are exploratory, not new independent confirmation. The locked negative primary result remains unchanged. No post-test model or threshold selection.

| Method | Mean Dice | SD | Mean IoU | Mean clDice |
|---|---:|---:|---:|---:|
| independent_backbone | 0.851540 | 0.001420 | 0.749034 | 0.871657 |
| natural_full_symmetric | 0.849690 | 0.001428 | 0.746154 | 0.870457 |
| break_only | 0.849537 | 0.000762 | 0.746062 | 0.870684 |
| false_only | 0.850137 | 0.001175 | 0.746830 | 0.870423 |
| dual_full_symmetric | 0.849384 | 0.001349 | 0.745624 | 0.870468 |
| dual_geometry | 0.846104 | 0.000712 | 0.741045 | 0.866646 |
| dual_confidence | 0.848910 | 0.001435 | 0.744859 | 0.870072 |
| dual_full_asymmetric | 0.849389 | 0.001374 | 0.745639 | 0.870490 |
| unet | 0.849791 | 0.003333 | 0.746894 | 0.871630 |
| attention-unet | 0.848258 | 0.002556 | 0.744742 | 0.869203 |
| maskvsc | 0.053429 | 0.069529 | 0.028490 | 0.025966 |

## Critical MaskVSC limitation
The adapted common-budget MaskVSC is not an exact reproduction. Its first-stage segmentation learned, but the 8-epoch ViG refinement had very low validation soft Dice across all three seeds. The last test Dice was approximately 0.000064. The original MaskVSC budget and implementation differ; low scores are retained as evidence of unsuccessful adaptation, not evidence of CETR-Net superiority. Do not use this comparator as a credible SOTA benchmark. Further scientific root-cause audit is pending. The frozen primary comparison is negative. The exploratory paired group bootstrap is descriptive, unadjusted for multiplicity, and not a substitute for a new confirmatory test.

## Evidence files
- [33 configurations](per_configuration_metrics.csv), [cross-seed summaries](cross_seed_metrics.csv), [all 6,600 per-record metric rows](per_record_all_6600.csv), [training stage summary](training_stage_summary.csv).
- [Prediction hashes](prediction_sha256_manifest.csv), [archive index](prediction_archive_index.csv), [checkpoint hashes](checkpoint_sha256_manifest.csv), [migration verification](final_test_migration.json).
- main_training/ and supplementary/: training histories and supplementary per-record/groupwise metrics and runtime markers.
- [Exploratory paired bootstrap](exploratory_paired_bootstrap.csv): 2,000 resamples per seed/metric/comparator; visual groups are not patient identifiers or independent patients.
- [Figures](../../figures/release_20261202/): vector summaries and fixed-ID prediction-only panels. FIVES source: Jin et al. (2022), CC BY 4.0, as attributed in the existing repository.

All 11 archives of complete model predictions and the checkpoint binaries are retained locally under the research archive; the public repository intentionally excludes bulk masks, source RGB/ground-truth data, credentials, private dataset bundles, and checkpoint binaries. Full prediction archives can be independently checked using the SHA-256 manifest. The existing manuscript V5 predates this supplementary release and has not been revised here. Publication-quality scientific audit remains outstanding.

- [Supplementary code snapshots](../../scripts/supplementary_20261202/) and [script checksums](script_sha256_manifest.json). The two U-Net seed123 source snapshots are from the earlier local stable-FP32 package; their hashes are recorded, but not matched to the later migration manifest.

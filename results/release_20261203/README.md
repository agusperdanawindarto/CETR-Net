# 3 December 2026: retrospective evidence

Evaluating Evidence-Constrained Topology Refinement for Retinal Vessel Segmentation: A Multi-Seed Empirical Study

600 matched record pairs; 591 group-seed differences; 45 fixed-index case-model masks across 3 seeds and 5 models. All 1,200 primary mask Dice/IoU scores reconciled to 1e-12. The 45 displayed masks were separately hash-verified and Dice/IoU reconciled; clDice is archived. No new inference or training. The primary suite remains frozen.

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

See [diagnostic summary](diagnostic_summary.json), [direction-specific summary](directional_edit_summary.json), [record counts](primary_pixel_edit_diagnostics_600.csv), [group differences](primary_group_deltas_591.csv), [fixed-index scores](qualitative_comparison_45_records.csv), [manuscript alignment](manuscript_alignment.json), [figure audit](FIGURE_EVIDENCE_AUDIT.json), [original release](../release_20261202/), [figures](../../figures/springer_20261203/), [scripts](../../scripts/diagnostics_20261203/).

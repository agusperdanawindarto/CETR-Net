# Manuscript-aligned figures

Evaluating Evidence-Constrained Topology Refinement for Retinal Vessel Segmentation: A Multi-Seed Empirical Study

Figures 2, 4 and 5: native vector PDF/SVG and 600 dpi PNG. Figure 11: archived raster predictions with vector labels. Supplementary PDFs for seeds 123 and 2025.

Selected FIVES RGB and annotation panels: Jin et al. (2022), Scientific Data 9, 475, [paper](https://doi.org/10.1038/s41597-022-01564-3), [dataset](https://doi.org/10.6084/m9.figshare.19688169), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Resized and arranged; full raw data, individual source mask archives and weights are excluded.

1. [Fig01.png](Fig01.png) — Fig. 1 Representative color fundus photographs and corresponding binary vessel masks derived from the FIVES dataset [2]. Top row: RGB fundus images; bottom row: binary reference masks. Fixed records 001, 080 and 160 are selected by index, not model score. These are source-data examples, not CETR-Net predictions (Jin et al., FIVES, 2022; CC BY 4.0, https://creativecommons.org/licenses/by/4.0/; resized for analysis and presentation)

2. [Fig02_Research_Framework.png](Fig02_Research_Framework.png) — Fig. 2 Executed research framework separating the locked primary suite from the later exploratory supplementary suite. Training-derived targets never enter official-test inference. The FIVES [2] source, MaskVSC [7] predecessor, and U-Net [3]/Attention U-Net [4] comparators are explicitly identified. Blue identifies the primary and later existing methods; green identifies CETR-Net, amber the evaluated mechanisms, and purple the held-out evaluation. Dashed arrows distinguish context and held-out input from the training flow. The original FIVES partition and the 508/90 development split are explicitly separated

3. [Fig03.png](Fig03.png) — Fig. 3 Schematic training-only counterfactual labels: (a) removed reference vessel pixels form a positive restoration target (dashed segment); (b) inserted reference-background pixels form a positive rejection target (solid red segment). These are conceptual diagrams, not measured outputs

4. [Fig04_Baseline_Proposed_Architecture.png](Fig04_Baseline_Proposed_Architecture.png) — Fig. 4 Executed baseline and proposed architecture. Panel A shows the independently fitted encoder–decoder and baseline output; panel B adopts the frozen seed-matched checkpoint and adds CDES (N1), IECTR (N2), and ATCO (N3), corresponding to the evaluated mechanisms in RQ1/C1. Training-only operations are dashed; solid arrows depict the prediction-dependent route and spatial integration. Equations (1)–(10) are located next to the relevant operations. The locked output comparison addresses RQ2/C2

5. [Fig05_Training_Test_Evaluation_Integrity.png](Fig05_Training_Test_Evaluation_Integrity.png) — Fig. 5 Audited evaluation protocol for 24 locked primary and nine later exploratory configuration-seed evaluations. The same 200 official annotations are scored using the 197 visual groups; the primary contrast and threshold were fixed before official scoring. The paired visual-group bootstrap and retrospective pixel-edit audit address RQ2/C2; the matched ablations address RQ1/C1

6. [Fig06.png](Fig06.png) — Fig. 6 Difference in official-test Dice between the predeclared dual/full/asymmetric CETR-Net and its seed-matched frozen backbone. Horizontal segments denote per-seed paired 95% cluster-bootstrap intervals (2,000 resamples over 197 visual groups). All three are on the negative side; this is a within-test estimate, not patient-level or cross-dataset inference

7. [Fig07.png](Fig07.png) — Fig. 7 Difference in mean grouped Dice for each refinement configuration relative to its same-seed independent backbone on official FIVES V2 held-out evaluation (mean of three seeds). Every observed contrast is negative. These descriptive contrasts are not used for selecting a replacement primary model after the held-out test

8. [Fig08.png](Fig08.png) — Fig. 8 Grouped mean Dice across three seeds with sample SD. The two locked methods and three later supplementary comparators are shown; MaskVSC is the adapted implementation, not a reproduction of its original reported score

9. [Fig09.png](Fig09.png) — Fig. 9 Best validation soft Dice of the adapted MaskVSC segmentation and ViG stages, by seed. The stage-wise degradation is observed on development validation and is not proof of the root cause of the failed adaptation

10. [Fig10.png](Fig10.png) — Fig. 10 Fixed-ID FIVES V2 test case 001 (seed 42): (a) reference mask, (b) unchanged backbone, (c) CETR-Net, and (d) binary pixel-edit map. Gray denotes unchanged foreground; colors distinguish correct and false additions and deletions. The edit map is computed from frozen predictions and reference pixels, not generated masks. Reference source: Jin et al., FIVES, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/); resized [2]

11. [Fig11_Qualitative_Comparison_seed42.png](Fig11_Qualitative_Comparison_seed42.png) — Fig. 11 Fixed-index qualitative comparison of archived predictions on official FIVES V2, seed 42. Rows: test indices 001, 080 and 160. Columns: RGB fundus image, reference mask, independent backbone, CETR-Net, U-Net, Attention U-Net, adapted MaskVSC. White denotes the predicted vessel class, black the background; MaskVSC panels are not inverted for presentation. D = Dice, J = IoU, clD = clDice. Source images and reference annotations: FIVES (Jin et al.; source and CC BY 4.0 attribution in Fig. 1); resized for presentation

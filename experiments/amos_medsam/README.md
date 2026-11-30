# AMOS22 MedSAM deferral experiments

This archive records historical DeferredSeg runs with a MedSAM backbone and one or three synthetic experts on locally preprocessed AMOS22 slices. The organ numbers follow the saved run directories. [AMOS22 benchmark](https://era-ai-biomed.github.io/amos/)

## Recorded test results

Dice and IoU are percentages. Rows with multiple completed test seeds show mean ± sample standard deviation across the available seed means. A single-seed row shows its recorded mean. The [machine-readable results](results.json) include the available seed coverage and evaluated sample counts.

| Organ ID | Synthetic experts | Completed test seeds | Dice (%) | IoU (%) |
| --- | ---: | ---: | ---: | ---: |
| organ_01 | 3 | 2 | 94.27 ± 0.48 | 89.96 ± 0.70 |
| organ_10 | 1 | 1 | 90.59 | 84.04 |
| organ_13 | 1 | 1 | 87.75 | 79.60 |
| organ_13 | 3 | 2 | 84.82 ± 1.27 | 74.85 ± 1.82 |
| organ_14 | 1 | 1 | 92.30 | 87.03 |
| organ_14 | 3 | 3 | 86.54 ± 2.01 | 78.48 ± 2.62 |
| organ_15 | 1 | 3 | 93.83 ± 0.07 | 88.84 ± 0.09 |
| organ_15 | 3 | 3 | 83.91 ± 3.54 | 73.89 ± 5.20 |

- Each result was read from its saved run summary. A standalone test summary was cross-checked when available. Run coverage varies by organ and expert count. For `organ_13`, the three-expert seed 2027 has training results but no saved test result. `organ_03` and `organ_09` have no saved test summary in this archive. The locally discarded `organ_12` runs were excluded.
- The saved one-expert `organ_15` aggregate matches seeds 2025 and 2027. The table uses all three available runs. The saved three-expert `organ_13` aggregate does not match the means of the two available seed-level records. The table uses the verified seed-level records and the JSON preserves the saved aggregates for traceability.
- The historical runners derive MedSAM box prompts from reference masks and simulate expert masks from the reference. The table describes that prompted simulation protocol. It should only be used for comparisons with matching splits, prompting, and expert definitions.
- Historical sensitivity is retained in the JSON for traceability. The archived metric helper applies sigmoid to tensor inputs and the archived runner passes a thresholded tensor to it. These values therefore cannot be used as standard binary sensitivity without reevaluation.

## Preserved files

- [Historical runners](historical_runners) include the one- and three-expert AMOS entry points, MedSAM fine-tuning code, and their companion modules. They preserve the source workspace variants and their original defaults. The exact runner snapshot could vary by run. To run them, supply the repository's `segment_anything` module, prepared organ-specific training and test folders with paired `imgs/` and `gts/` arrays, and the appropriate MedSAM initialization and organ checkpoint. Check each runner's organ-specific checkpoint default before use.
- [Legacy tables](legacy_tables) preserve three earlier CSV exports. Their seed and split provenance was unavailable, so they are reported separately from the seed-level results above.

This GitHub supplement contains source code and aggregate results. Images, masks, case-level files, predictions, and model weights are excluded.

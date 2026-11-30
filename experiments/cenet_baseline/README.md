# CENet baseline results

This supplement records the automatic CENet segmentation baseline for the DeferredSeg comparison experiments on two QUBIQ tasks and three CURVAS organs. The run logs identify the CENet model with pretrained PVTv2-B2 weights. [CENet paper](https://papers.miccai.org/miccai-2025/0141-Paper2882.html) · [Upstream implementation](https://github.com/xmindflow/cenet)

## Held-out results

Values are per-sample macro percentages, reported as mean ± sample standard deviation across training seeds 2023, 2025, and 2027.

| Task | Held-out cases | Held-out samples | Dice (%) | IoU (%) | Sensitivity (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| QUBIQ Brain Growth | 5 | 5 | 90.76 ± 0.05 | 83.10 ± 0.08 | 92.04 ± 0.23 |
| QUBIQ Prostate Task 1 | 7 | 7 | 94.23 ± 0.40 | 89.36 ± 0.66 | 96.72 ± 0.46 |
| CURVAS Kidney | 4 | 658 | 93.17 ± 0.43 | 88.78 ± 0.60 | 94.45 ± 0.40 |
| CURVAS Liver | 4 | 1,072 | 94.84 ± 0.16 | 91.44 ± 0.28 | 95.65 ± 0.19 |
| CURVAS Pancreas | 4 | 537 | 48.00 ± 2.55 | 37.23 ± 2.18 | 41.54 ± 2.89 |

[Machine-readable results](results.json) include per-seed macro and pooled-pixel results, split counts, and the recorded training settings. The macro mean and standard deviation were recalculated from the three seed-level scores and checked against the saved aggregate summaries. Seed-level metrics were also checked against the evaluation logs at their displayed precision.

## Evaluation protocol

- Each task uses its preprocessed `training_slices` directory for a case-level train/internal-validation split with seed 3407 and an internal-validation ratio of 0.2. The preprocessed `validation_slices` directory is held out for final evaluation. The saved manifests have disjoint case IDs across the three partitions in each task.
- Each training seed selects its checkpoint by internal-validation macro Dice. The run uses 224 × 224 inputs and binary foreground masks, with positive stored mask values treated as foreground. Macro metrics give each evaluated sample equal weight. Pooled-pixel metrics pool true positives, false positives, and false negatives within a seed before computing scores.
- Dispersion across the three runs describes training-seed variation on the same held-out split. For a matched DeferredSeg comparison, use the same case partitions, foreground definition, and macro aggregation.
- The final settings recorded in the runner logs match across all three seeds for each task. The QUBIQ runs used learning rate 0.0005 with AMP enabled. The final CURVAS runs used 0.0001 with AMP disabled.

The original runner entry point was `python -m src.main_cenet_qubiq_baseline` in the CENet experiment checkout. The runner expects paired `imgs/` and `gts/` arrays under each preprocessed split. Public artifacts here contain aggregate statistics and training settings. The local adaptation, images, masks, case IDs, predictions, checkpoints, and raw logs are kept in the experiment workspace.

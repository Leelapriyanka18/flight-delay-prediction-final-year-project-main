# Final Model Selection

Five algorithms were compared for each feature system and a fixed majority baseline was included. Selection used validation F1, with validation Brier as a tie-break; the final test partition was held for reporting. Complete rows and all metrics are in `../results/real/final_model_comparison.csv`. XGBoost was selected for both systems.

## Final test values and paired 95% bootstrap intervals

| metric | flight-only value [95% CI] | flight + weather value [95% CI] | paired difference CI |
| --- | --- | --- | --- |
| accuracy | 0.4013 [0.3966, 0.4052] | 0.5212 [0.5165, 0.5254] | 0.1199 [0.1159, 0.1239] |
| precision | 0.2517 [0.2469, 0.2557] | 0.2870 [0.2814, 0.2915] | 0.0354 [0.0332, 0.0376] |
| recall | 0.8781 [0.8720, 0.8835] | 0.7989 [0.7920, 0.8060] | -0.0792 [-0.0859, -0.0735] |
| f1 | 0.3912 [0.3852, 0.3964] | 0.4223 [0.4155, 0.4278] | 0.0311 [0.0281, 0.0341] |
| roc_auc | 0.6434 [0.6382, 0.6489] | 0.6900 [0.6850, 0.6954] | 0.0466 [0.0427, 0.0501] |
| pr_auc | 0.3225 [0.3146, 0.3299] | 0.3770 [0.3675, 0.3857] | 0.0545 [0.0493, 0.0594] |
| specificity | 0.2675 [0.2632, 0.2719] | 0.4433 [0.4382, 0.4482] | 0.1758 [0.1710, 0.1803] |
| balanced_accuracy | 0.5728 [0.5694, 0.5765] | 0.6211 [0.6169, 0.6252] | 0.0483 [0.0444, 0.0519] |
| mcc | 0.1419 [0.1351, 0.1486] | 0.2054 [0.1975, 0.2122] | 0.0635 [0.0566, 0.0698] |
| brier_score | 0.1758 [0.1743, 0.1770] | 0.1612 [0.1594, 0.1627] | -0.0146 [-0.0153, -0.0140] |

The confidence intervals are descriptive summaries computed after the model and thresholds were frozen. They were not used for selection. On the March test partition, the weather system shows a mixed metric profile and the result applies to the common complete-weather cohort. See `model_difference_significance_report.md` for paired difference uncertainty.

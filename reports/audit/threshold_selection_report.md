# Threshold Selection Audit

Threshold diagnostics were computed from validation probabilities only over 0.10–0.90 in 0.01 steps. Test labels and probabilities were not used to select thresholds. For each candidate, precision, recall, F1, specificity, balanced accuracy, false-positive rate, false-negative rate, and confusion counts are in `../results/real/threshold_analysis.csv`.

| system | model | threshold | f1 | precision | recall | specificity | balanced_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| flight_only | XGBoost | 0.23 | 0.4255354892902142 | 0.3127804074912533 | 0.6654115586690017 | 0.5724674792584247 | 0.6189395189637132 |
| flight_plus_weather | XGBoost | 0.21 | 0.4362721021611002 | 0.3358858007184723 | 0.6222416812609457 | 0.6402232920208952 | 0.6312324866409205 |

The research objective selects XGBoost per feature system using validation F1 (with deterministic tie resolution near 0.50 in the training pipeline). The selected thresholds are flight-only 0.23 and flight-plus-weather 0.21. No airline cost function was provided, so these are research thresholds and require operational review before alerts are used in practice.

# Paired Statistical Comparison of Flight-only and Weather Systems

Both systems were evaluated on the same 51,468 test flights. Paired nonparametric bootstrap resampling (500 replicates, identical sampled flight indices per replicate, seed 42) estimates uncertainty for metric differences (weather minus flight-only). Two-sided bootstrap tail proportions are descriptive and are not used for model selection. These intervals do not establish a causal weather effect.

| metric | weather_minus_flight_only | paired_bootstrap_ci_lower | paired_bootstrap_ci_upper | two_sided_bootstrap_tail_probability |
| --- | --- | --- | --- | --- |
| accuracy | 0.1199386026268749 | 0.1159249436543094 | 0.123922631538043 | 0.0 |
| precision | 0.0353667450790267 | 0.0332232092342823 | 0.0375643969921465 | 0.0 |
| recall | -0.0792017738359202 | -0.0858654415983123 | -0.0734691091136647 | 0.0 |
| f1 | 0.031121176895731 | 0.0280636431992878 | 0.03408349428025 | 0.0 |
| roc_auc | 0.0465831354843699 | 0.0426729965810098 | 0.050069103095142 | 0.0 |
| pr_auc | 0.0544588762780179 | 0.0493117852096746 | 0.0594420708980245 | 0.0 |
| specificity | 0.1758017565247679 | 0.1709805622588949 | 0.1803378454990622 | 0.0 |
| balanced_accuracy | 0.0482999913444239 | 0.0444170040642203 | 0.0519110783354761 | 0.0 |
| mcc | 0.0634507632959771 | 0.0565879398684905 | 0.0697904213922851 | 0.0 |
| brier_score | -0.0145792514085769 | -0.0152681499719619 | -0.0139709003269672 | 0.0 |

Differences whose 95% interval includes zero are not clearly resolved by this test sample. Interpret all intervals in light of the single March test month and matched-cohort selection. Full per-model confidence intervals are in `../results/real/test_metric_confidence_intervals.csv`; paired bootstrap output is in `../results/real/paired_model_difference_bootstrap.csv`.

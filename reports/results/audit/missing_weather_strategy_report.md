# Missing Weather Strategy Comparison

All strategies are scored on the same complete-weather validation flights at the fixed threshold from the frozen artifact. Test data are untouched. Imputers and model weighting are fit using training data only.

| strategy | train_rows | validation_rows | threshold | accuracy | precision | recall | f1 | specificity | balanced_accuracy | roc_auc | pr_auc | mcc | brier_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| complete_case | 211644 | 50472 | 0.20999999999999996 | 0.5749920748137581 | 0.3133628549101328 | 0.7373905429071804 | 0.4398192881205442 | 0.5275017924818192 | 0.6324461676944998 | 0.6808429626724294 | 0.36856640856664186 | 0.22213613352568115 | 0.16368837654590607 |
| median_imputation_plus_missing_indicator | 211644 | 50472 | 0.20999999999999996 | 0.5930020605484229 | 0.32116530740276034 | 0.7172504378283713 | 0.44366807496479255 | 0.5566680323671003 | 0.6369592350977358 | 0.6870195514158408 | 0.37765645005027126 | 0.2292345011491993 | 0.1622140258550644 |
| xgboost_native_nan_plus_training_class_weight | 211644 | 50472 | 0.20999999999999996 | 0.29321207798383264 | 0.23969088762477192 | 0.9777583187390543 | 0.38500129299198343 | 0.09302980641196354 | 0.5353940625755089 | 0.6915131019792551 | 0.37981081843447245 | 0.11109251072819838 | 0.20817281305789948 |

The complete-case strategy is retained for the primary paired experiment so both flight-only and weather systems use the exact same complete-weather records. It is not a universal winner: the imputation and native-NaN sensitivity analyses provide distinct metric and population tradeoffs. Native XGBoost handles numeric NaNs directly and uses training-only class weighting instead of SMOTENC. Any strategy change needs later-period external validation.

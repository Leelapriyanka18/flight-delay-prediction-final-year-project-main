# Model improvement plan

No retraining or threshold change was performed. Keep March and the inspected Q2 evaluation out of selection.

1. Collect additional seasonal BTS periods, station availability times and archived forecasts issued before each cutoff. Reserve a new untouched future period. Record cancellation exclusions, weather coverage and unseen categories.
2. Test origin congestion, inbound aircraft status and route history using only records available by the one-hour cutoff. Compare schedule-only, observation and forecast variants. Exclude future outcomes and retrospectively updated features.
3. Use rolling chronological validation with a gap for delayed label availability. Compare no resampling, class weights and training-fold SMOTENC. Track average precision, false alarms per 100 flights, recall, Brier score and calibration by airport and month.
4. After approval, tune LightGBM leaves, depth, minimum leaf size, learning rate, iterations and regularization within a fixed budget. Use early stopping inside training folds and separate calibration data. Compare sigmoid and isotonic calibration against the frozen baseline.
5. Agree on costs of missed delays and false alarms before selecting a threshold using validation only. Freeze preprocessing, model, calibration and decision rule before evaluating the new holdout once. Preserve the current artifact and require explicit approval for deployment.

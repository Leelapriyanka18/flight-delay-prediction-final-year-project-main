# 11. Testing and validation

## 11.1 Objectives and evidence

The checks distinguish software correctness from predictive success. A replay passes when it reproduces a stored decision even when the decision is wrong. The focused run used pytest without its cache provider and a fresh temporary directory. tests/test_prediction.py covers class outputs, nonfinite weather, normalization and summary behaviour. tests/test_input_validation.py and tests/test_comparison.py cover the input contract and result loading. The run completed in 48.76 seconds.

Table 11.1. Validation record

|Test case ID|Module|Test scenario|Input|Expected output|Actual output|Status|
|---|---|---|---|---|---|---|
|01|Integrity|Compare SHA-256|Q1 join|Manifest hash|Matched|Pass|
|02|Weather|Check age range|Both joins|0 to 360 min|Q1 0–360, Q2 0–359|Pass|
|03|Data|Find duplicate IDs|Both joins|Zero|Zero each|Pass|
|04|ML|Recompute seven metrics|Ten March score files|CSV agreement|All ten agree|Pass|
|05|Inference|Replay known case|BTS-000211446|Stored class zero|ON TIME, 0.1404|Pass|
|06|HTTP|GET health|Local Streamlit|ok|ok|Pass|
|07|UI|Submit defaults|Form button|Result summary|Summary visible|Pass|
|08|UI|Open other pages|Sidebar|Four views|Four captured|Pass|
|09|Unit and integration|Prediction, validation and comparison suites|Three test files|No failures|133 passed|Pass|
|10|Regression|Prior host run|Full suite|No failures|274 passed|Prior pass|
|11|Deployment|Build and serve|Dockerfile|Healthy container|Not Verified|Proposed|
|12|Acquisition|Interrupt file stream|Test fixture|No partial final file|Not Verified here|Proposed|
|13|Performance|Concurrent scoring|Multiple sessions|Measure latency and memory|Not Available|Proposed|

## 11.2 Test boundaries

The earlier full result comes from verification/final-github-20261113/REPORT.md and pytest.xml. It overlaps the focused run. Do not add the counts. The project also contains protocol, activation, integrity, sampling, later-period and deployment tests. Streamlit AppTest [7] simulates user interactions. Current browser evidence was captured separately using Chrome and a loopback server. This verifies selected paths on one host. There is no custom prediction endpoint to test. The remote data services were not exercised by the local scoring tests.

The metric check read each test CSV, compared is_delayed against prediction for accuracy, precision, recall and F1, and used delay_probability for ROC-AUC, average precision and Brier loss. NumPy allclose compared those results with model_comparison.csv. The naive baseline has no individual candidate prediction CSV and is reported from its saved row.

# 12. Results and discussion

## 12.1 Candidate performance

The authoritative directory is reports/results/experiments/full-training-frozen-v2-20261106-run02. W denotes the addition of weather. Val F1 uses March 4–15. Accuracy through Brier use March 18–31. AP is the average precision stored as pr_auc. Training-set scores are Not Verified. Comparing validation and test results cannot quantify the training gap.

Table 12.1. March results rounded to four decimals

|Model|Cutoff|Val F1|Accuracy|Precision|Recall|F1|ROC-AUC|AP|Brier|
|---|---|---|---|---|---|---|---|---|---|
|Logistic Regression|0.4900|0.4098|0.6634|0.3323|0.5314|0.4089|0.6608|0.3482|0.2129|
|Random Forest|0.4200|0.4149|0.6297|0.3153|0.5893|0.4108|0.6598|0.3491|0.1975|
|XGBoost|0.1700|0.4168|0.5506|0.2893|0.7218|0.4130|0.6667|0.3585|0.1610|
|LightGBM|0.2000|0.4232|0.6283|0.3222|0.6313|0.4267|0.6784|0.3710|0.1588|
|Stacking Ensemble|0.2400|0.4136|0.6853|0.3495|0.5065|0.4136|0.6693|0.3611|0.1607|
|Logistic Regression + W|0.3600|0.4094|0.5745|0.2983|0.6967|0.4177|0.6678|0.3600|0.1887|
|Random Forest + W|0.3900|0.4222|0.5920|0.3088|0.6967|0.4279|0.6793|0.3623|0.1897|
|XGBoost + W|0.2800|0.4191|0.6512|0.3275|0.5620|0.4138|0.6639|0.3471|0.1630|
|LightGBM + W|0.2300|0.4355|0.6550|0.3390|0.6057|0.4347|0.6853|0.3782|0.1581|
|Stacking Ensemble + W|0.2000|0.4206|0.6409|0.3275|0.6072|0.4255|0.6777|0.3684|0.1594|
|Majority|0.5000|0.0000|0.7809|0.0000|0.0000|0.0000|0.5000|0.2191|0.1714|

Accuracy counts all correct decisions. Precision divides true alerts by all alerts. Recall divides true alerts by actual delays. F1 is twice precision times recall divided by their sum. Specificity measures the fraction of other flights correctly left unflagged. The majority rule reaches 78.09% accuracy while catching zero delays. This illustrates why the study selects on validation F1.

Table 12.2. Selected LightGBM decisions

|Period and inputs|True negatives|False positives|False negatives|True positives|Specificity|
|---|---|---|---|---|---|
|March flight|25,220|14,973|4,157|7,118|0.6275|
|March weather|26,880|13,313|4,446|6,829|0.6688|
|Q2 flight|158,551|98,786|37,325|52,374|0.6161|
|Q2 weather|173,129|84,208|39,695|50,004|0.6728|

## 12.2 Interpreting the operating point

The weather model issued 20,142 March alerts. Of these, 13,313 were false, about 66.1%. Compared with the control, it avoided 1,660 false alerts and missed 289 additional delays. If one missed delay costs more than about 5.74 false alerts, the control has lower total error cost on this sample under a simple two-cost model. This calculation divides 1,660 by 289. It does not estimate airline costs or prescribe a threshold.

The two systems have different tuned thresholds. ROC plots recall against the false positive rate across thresholds. ROC-AUC estimates how often a delayed flight ranks above a randomly chosen negative, with ties receiving half credit. AP summarizes precision by recall increments [5]. Both improve slightly in March. Precision remains well below one half at the chosen cutoff.

![March ranking curves](graphs/march.png)

Figure 12.1. ROC and precision–recall curves reconstructed from the two March score files. The closeness of the curves puts the small ranking gains in context.

## 12.3 Transfer to the next quarter

Table 12.3. Frozen April–June results from external-q2-2024-frozen-v2-final

|Inputs|Accuracy|Precision|Recall|F1|ROC-AUC|AP|Brier|
|---|---|---|---|---|---|---|---|
|flight_only|0.6078|0.3465|0.5839|0.4349|0.6375|0.3653|0.1862|
|flight_plus_weather|0.6430|0.3726|0.5575|0.4466|0.6552|0.3764|0.1829|

The Q2 figures are saved evaluation results. Q2 delay prevalence is approximately 25.85% compared with 21.91% in the March test. Higher prevalence can lift precision even with weaker ranking. Weather F1 increases over time while ROC-AUC declines to 0.6552. Brier loss, the mean squared difference between the score and binary outcome, worsens from 0.1581 to 0.1829. These changes caution against judging transfer by one measure.

![Time comparison](graphs/march_vs_external.png)

Figure 12.2. Archived March and Q2 performance from the final external evaluation.

![Q2 decisions](graphs/external_confusion_matrices.png)

Figure 12.3. Archived Q2 confusion matrices. The weather model misses 39,695 delays.

## 12.4 Feature use and calibration

The loaded weather LightGBM reports 354 temperature splits, 141 humidity splits, 529 wind splits and 196 visibility splits in its last four numeric positions. Counts measure how frequently the trees split on each field. They do not measure direction, magnitude or causal importance. A variable with many possible cut points may receive more splits. UI rule indicators are a separate calculation.

The saved threshold study in reports/research/corrected-v2-threshold-calibration-20261113-final found a validation F0.5 weather cutoff of 0.32. In March it produced 6,529 false alarms and 6,831 misses. A stricter 0.39 policy produced 3,577 false alarms and 8,453 misses. These are research alternatives. The application retains 0.23. Sigmoid and isotonic calibration did not improve the weather Brier score on the chronological check and test. Reuse of validation data limits the independence of this research.

![Reliability](graphs/flight_plus_weather_reliability.png)

Figure 12.4. Archived weather reliability comparison. The diagonal represents agreement between scores and observed rates within bins.

# 13. Application screenshots and outputs

## 13.1 Chrome session

These captures come from the local Streamlit interface. They show the visible viewport. Scroll within the application for additional plots and metadata. The manual page serves as the landing screen.

![View 1](screenshots/0.png)

Figure 13.1. Manual predictor — route, schedule and weather controls collect one case.

![View 2](screenshots/1.png)

Figure 13.2. Prediction result — submitting the defaults exposes the decision and input summary. This screen is separate from the Chapter 10 replay.

![View 3](screenshots/2.png)

Figure 13.3. Weather simulator — controls change a hypothetical scenario and show sensitivity.

![View 4](screenshots/3.png)

Figure 13.4. System comparison — historical test metrics and diagnostics compare the selected pipelines.

![View 5](screenshots/4.png)

Figure 13.5. Academic methodology — the page explains the learning and selection procedure.

![View 6](screenshots/5.png)

Figure 13.6. About project — scope and project information for reviewers.

## 13.2 Error view

Figure 13.7. Screenshot placeholder — missing artifact. In a disposable copy without the corrected files, start the app and capture the loader message and selected source together. Never rename the protected original. The message should identify the missing artifact or manifest. A browser capture of that failure is Not Available.

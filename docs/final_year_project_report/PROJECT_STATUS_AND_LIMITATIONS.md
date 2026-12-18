# 14. Advantages, limitations and challenges

## 14.1 Implementation status and readiness

Table 14.1. Project status

|Capability|Status|Evidence or remaining work|
|---|---|---|
|Historical integration|Implemented|Two matched cohorts and manifests|
|Training and selection|Implemented|Ten frozen candidates|
|Prediction and comparison|Implemented|Browser views and focused tests|
|What-if analysis|Implemented|Fixed hypothetical schedule|
|Calibration|Research only|Raw scores remain active|
|Live feeds and flight lookup|Not Implemented|Manual entry required|
|Container|Partial|Recipe exists, runtime Not Verified|
|Public deployment|Not Verified|No confirmed service or LFS distribution|
|Operational monitoring|Not Implemented|No drift or service targets|

## 14.2 Benefits and residual risks

Paired evaluation makes the alert trade-off measurable. Frozen artifacts allow an examiner to reproduce a decision without retraining. The simulator helps students distinguish model sensitivity from handwritten conditions. Complete-date purging addresses a timing problem that a random split would overlook.

The evidence covers only two quarters and six origins. Correlated flights share weather and infrastructure. Treating each row as independent could understate uncertainty. The exclusion of incomplete weather may favour well-observed periods. Missing flight outcomes also limit the population. Observations at the origin cannot account for aircraft rotation or earlier network disruption.

## 14.3 Known issues, security and performance

No new failing assertion was observed in the focused suite. Known review risks include older root documents and a direct Python constructor default that differs from the UI. The handwritten evening warning covers 16–20, while the learned peak field covers 7–9 and 16–19. Presenting them as identical would mislead users. The manual form accepts independently entered schedule fields and does not establish that a flight actually exists.

Only load trusted joblib files. Checksums detect changes relative to trusted manifests but cannot establish the publisher's identity. Restrict write access to artifacts and avoid placing credentials or personal data in summaries and logs. Review authentication, network exposure, input escaping and logging before public hosting. Inference reuses a fitted model. Batch evaluation, repeated scenario sweeps and forest loading can cost more memory and CPU than one prediction. Concurrent capacity is Not Verified.

The project is suitable for an academic demonstration with explicit caveats. It has insufficient evidence for operational passenger alerts.

# 15. Future enhancements

## 15.1 Evidence priorities

First capture actual publication times for weather, schedule changes and labels. Replay each decision using only records available at the cutoff. Extend evaluation to other seasons, smaller airports and disruption periods. Measure recall and false alarms by origin and month, and estimate uncertainty using time blocks. Compare a fallback model on unmatched flights against the complete-case policy.

## 15.2 Models and operations

Reserve separate time windows for calibration and final assessment. Ask stakeholders to quantify alert and miss costs before choosing a cutoff. Evaluate aircraft rotations, congestion and timestamped forecasts as additional features. Compare sequence models only after collecting sufficient histories. Assess explanation stability using held-out permutation tests.

A future service could integrate airline schedules, obtain weather automatically and display data age on a mobile client. Validate container builds, secure access and measure response times first. Versioned retraining should require drift checks, a fresh temporal holdout and rollback capability before replacing the active model.

# 16. Conclusion

## 16.1 Outcome

The project delivers a reproducible comparison of schedule information and schedule plus weather for a defined departure decision. It connects official historical files to fitted pipelines and a working browser demonstration. LightGBM won both validation comparisons. The March weather model raised F1 by about 0.0081 and reduced false alerts, with a measurable loss of recall. The later cohort shows the same change in alert behaviour and weaker ranking than March.

The practical result is a choice between error patterns. The added measurements have predictive value in these comparisons, but many alerts remain incorrect. The replay at exactly 15 minutes illustrates why a predicted status must be interpreted as a model decision. Verified publication times, wider evaluation and an explicit cost policy remain necessary before operational use.

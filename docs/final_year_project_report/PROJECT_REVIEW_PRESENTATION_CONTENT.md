# Project review presentation

## Slide 1 — Flight Delay Prediction Using Machine Learning with Weather Data Integration

[Student] • [Roll number] • [Guide] • [Institution]

**Speaker notes**

Open with a flight scheduled for 09:00 and a decision at 08:00.

## Slide 2 — The decision

Departure at least 15 minutes late • One-hour horizon

**Speaker notes**

Explain why actual departure cannot be a feature.

## Slide 3 — Research context

Network state in Rebollo and Balakrishnan • Weather in Belcastro et al.

**Speaker notes**

Distinguish departure status from arrival delay. Cite report references 3 and 4.

## Slide 4 — Data

BTS and NOAA • Six origins • 313,584 Q1 matches

**Speaker notes**

Show Table 6.3 and explain the 13 unmatched flights.

## Slide 5 — System design

Offline acquisition and fitting • Local Streamlit inference

**Speaker notes**

Show Figure 5.1 and trace the two paths.

## Slide 6 — Weather matching

Station key • UTC cutoff • Six-hour limit

**Speaker notes**

Show Figure 5.10. Reject the 08:10 report for the opening example.

## Slide 7 — Experiment

13 versus 17 inputs • Five families • Same test flights

**Speaker notes**

Explain how the control keeps population differences out of the comparison.

## Slide 8 — Validation

Purged dates • Training-only SMOTENC • Frozen thresholds

**Speaker notes**

Discuss the assumed 24-hour reporting delay.

## Slide 9 — Winners

LightGBM • 0.20 and 0.23 cutoffs

**Speaker notes**

Show Table 12.1 and distinguish validation from test.

## Slide 10 — March decisions

1,660 fewer false alerts • 289 more missed delays

**Speaker notes**

Show Table 12.2. Ask which error matters more.

## Slide 11 — Later quarter

347,036 flights • Weather F1 0.4466 • ROC-AUC 0.6552

**Speaker notes**

Show Figure 12.2 and explain why the two metrics can move differently.

## Slide 12 — Demonstration

Predict a flight • Vary visibility • Change precipitation alone

**Speaker notes**

Use Figures 13.1 to 13.3 if offline. Explain rules separately.

## Slide 13 — Verification

133 focused tests • Replay score 0.1404 • Actual delay 15 minutes

**Speaker notes**

Explain why a correct software replay can be a classification error.

## Slide 14 — Limitations and next steps

Manual weather • Limited seasons • Calibration and alert costs

**Speaker notes**

Close with the need for measured publication times and wider tests.

## Slide 15 — References and discussion

BTS • NOAA • Rebollo and Balakrishnan (2014) • Belcastro et al. (2016)

**Speaker notes**

Use REFERENCES.md for full citations. Invite questions about missed delays.
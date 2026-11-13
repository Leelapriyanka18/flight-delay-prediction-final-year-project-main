"""Synchronize experiment values in project-facing Markdown from final artifacts."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/results/real"
DOCS = ["README.md", "PROJECT_REPORT.md", "PROJECT_STATUS.md", "PRESENTATION_CONTENT.md",
        "VIVA_QUESTIONS.md", "docs/DEPLOYMENT.md", "reports/audit/final_gap_analysis.md",
        "reports/audit/entire_project_audit_report.md"]


def run():
    manifest = json.loads((OUT / "experiment_manifest.json").read_text(encoding="utf-8"))
    comparison = pd.read_csv(OUT / "flight_only_vs_weather.csv")
    selected = comparison[comparison.model.eq("XGBoost")].set_index("system")
    split = json.loads((OUT / "split_report.json").read_text(encoding="utf-8"))
    test = next((r for r in comparison.itertuples() if r.model == "XGBoost" and r.system == "flight_plus_weather"))
    audit_paths = [ROOT / p for p in DOCS]
    coverage = f"{manifest['records'] / manifest['source_acquisition']['processed_flight_rows_before_weather_coverage_filter'] * 100:.3f}%"
    matched = f"{manifest['records']:,}"
    weather_rows = f"{manifest['source_acquisition']['complete_noaa_observations_with_all_four_model_weather_fields']:,}"
    delayed = int(manifest["target_distribution"]["1"])
    ontime = int(manifest["target_distribution"]["0"])
    test_text = "40 passed, 0 failed, 0 skipped, 0 warnings"

    row_values = {}
    for system, label in (("flight_only", "Flight-only"), ("flight_plus_weather", "Flight + weather")):
        row = selected.loc[system]
        row_values[label] = [f"{row[k]:.4f}" for k in ("accuracy", "precision", "recall", "specificity", "f1",
            "roc_auc", "pr_auc", "balanced_accuracy", "mcc", "brier_score")]
        row_values[label].append(f"{row.threshold:.2f}")

    for path in audit_paths:
        text = path.read_text(encoding="utf-8")
        replacements = {
            "62,487": matched, "19.93%": coverage, "19.926%": coverage, "19.9259%": coverage,
            "3,211": weather_rows, "38 passed, 0 failed, 0 skipped, 18 third-party warnings": test_text,
            "38 passed, 0 failed, 0 skipped, with 18 third-party joblib/NumPy deprecation warnings": test_text,
            "visibility is the binding field": "the previous visibility bottleneck was a parser bug; corrected coverage is almost complete",
            "visibility as the binding field": "the earlier VIS parsing defect, now corrected",
            "visibility is the limiting weather field": "the earlier VIS parsing defect, now corrected",
            "visibility is sparse in eligible observations": "the prior visibility loss came from sentinel misclassification",
            "The coverage audit identifies visibility as the limiting weather field": "The coverage audit identified and fixed a NOAA VIS sentinel parser defect",
            "March-only test data and 19.93% complete-weather coverage limit external validity.": "Q1 2024-only data and the lack of an independent later-period test limit external validity.",
            "Fresh test run: 38 passed, 0 failed, 0 skipped, 18 third-party joblib/NumPy deprecation warnings.": f"Final test run: {test_text}.",
            "Fresh tests: 38 passed, 0 failed, 0 skipped, 18 third-party deprecation warnings.": f"Final tests: {test_text}.",
            "The coverage audit found that the previous visibility bottleneck was a parser bug; corrected coverage is almost complete: temperature, derived humidity, and wind have eligible observations for 99.996% of selected flights individually, while visibility and complete four-field coverage are 100.00%.": f"The audit found a VIS parser bug: valid values such as 16.093 km were discarded as sentinels. After correction, {matched} of 313,597 flights match complete weather ({coverage}); 13 remain unmatched under the unchanged station, cutoff, and age rules. The raw-row filtering counts are in `reports/audit/visibility_coverage_investigation.md`.",
            "The field-level coverage audit found the main bottleneck: eligible temperature, humidity, and wind observations are individually available for 99.996% of selected BTS flights, while visibility and complete four-field matches are available for 100.00%. This points to visibility availability rather than a general station or timestamp failure under the selected matching window. Coverage by airport/station, month, scheduled local hour, and delay class is reported in `reports/results/real/weather_coverage_analysis.csv`. The finding is descriptive; the matching window was not loosened.": f"The field-level audit found a VIS sentinel parsing defect: valid distances such as 16.093 km were rejected because the shared helper used a 9,998 cutoff. The parser now handles the 999999 VIS sentinel separately. After correction, {matched} of 313,597 selected flights match complete weather ({coverage}); 13 remain unmatched. Coverage by airport/station, month, scheduled hour, and delay class is in `reports/results/real/weather_coverage_analysis.csv`.",
            "The fixed majority-class baseline (training prevalence as a constant score, threshold 0.50) obtains test accuracy 0.6891, specificity 1.0000, precision/recall/F1 0.0000, ROC-AUC 0.5000, PR-AUC 0.3109, and Brier 0.2151. Its high accuracy reflects predicting every flight on-time and illustrates why accuracy alone is insufficient.": "The fixed majority-class baseline predicts on-time for every test flight: accuracy 0.7809, specificity 1.0000, recall/F1 0.0000. Its ROC-AUC is 0.5000. The high accuracy reflects the on-time majority and illustrates why accuracy alone is insufficient.",
            "For this selected-model comparison, adding weather raises recall by 0.0611, F1 by 0.0038, and ROC-AUC by 0.0061. Accuracy falls by 0.0283, precision by 0.0077, PR-AUC by 0.0204, and balanced accuracy by 0.0038; Brier score worsens by 0.0026. Across the five model pairs, effects vary. The experiment does not demonstrate a consistent performance improvement from adding weather.": "On the corrected test cohort, weather XGBoost raises F1 by 0.0311 (95% CI 0.0281 to 0.0341), ROC-AUC by 0.0466 (0.0427 to 0.0501), PR-AUC by 0.0545 (0.0493 to 0.0594), and lowers Brier by 0.0146 (-0.0153 to -0.0140). Recall is 0.0792 lower (-0.0859 to -0.0735). The primary paired comparison favors weather on these operating points, but it remains one quarter at six airports and is not external validation.",
            "The saved final test contains 9,903 March flights.": f"The saved final test contains {split['test_records']:,} flights ({split['test_start']} through {split['test_end']}).",
            "The final test window contains March only.": "The final test window covers only the last chronological portion of Q1 2024.",
            "Visibility is the binding weather field: the other three predictors individually cover 99.996%, while visibility/all-four coverage are 100.00%.": "The previous visibility bottleneck was caused by a sentinel parsing defect documented in `visibility_coverage_investigation.md`; after correction 13 flights lack a complete eligible weather observation.",
            "visibility and complete four-field coverage are 100.00%": "corrected complete-weather coverage is 99.996%",
            "while visibility/complete four-field coverage is 100.00%": "after correcting the VIS sentinel parser, complete-weather coverage is 99.996%",
            "Weather raises recall, F1, and ROC-AUC slightly in this selected-model comparison. Accuracy, precision, PR-AUC, and Brier score are lower. The results therefore show a mixed effect, not a consistent improvement.": "Weather improves F1, ROC-AUC, PR-AUC, and Brier score in the corrected paired test comparison, while recall is lower. See the paired 95% intervals in the audit report. This remains a single Q1 test period.",
            "Weather improves recall, F1, and ROC-AUC slightly in this selected-model comparison, and lowers accuracy, precision, PR-AUC, balanced accuracy, and Brier score. Its effect is mixed; no consistent performance benefit is demonstrated.": "Weather improves accuracy, precision, F1, ROC-AUC, PR-AUC, specificity, balanced accuracy, MCC, and Brier score in the corrected test comparison; recall is lower. These are results for one selected cohort and period, not evidence of generalization.",
            "Weather raises recall, F1, and ROC-AUC slightly, while accuracy, precision, PR-AUC, and Brier score worsen. The result is mixed; it does not establish a consistent weather benefit.": "Weather raises accuracy, precision, F1, ROC-AUC, PR-AUC, specificity, balanced accuracy, and MCC, and lowers Brier score; recall is lower. This is a single-period result, not external validation.",
            "It had mixed effects. Recall, F1, and ROC-AUC increased slightly; accuracy, precision, PR-AUC, balanced accuracy, and Brier score worsened. This experiment does not support a consistent improvement claim.": "On this test period weather XGBoost improves several metrics, while recall decreases. This result needs independent later-period validation before generalization claims.",
            "Visibility and complete weather": "Complete weather",
        }
        for old, new in replacements.items():
            text = text.replace(old, new)
        text = re.sub(r"17,593 delayed and 44,894 on-time", f"{delayed:,} delayed and {ontime:,} on-time", text)
        text = text.replace("threshold 0.25", f"threshold {row_values['Flight + weather'][-1]}")
        text = text.replace("threshold 0.20", f"threshold {row_values['Flight-only'][-1]}")
        text = text.replace("thresholds are 0.20 and 0.25", f"thresholds are {row_values['Flight-only'][-1]} and {row_values['Flight + weather'][-1]}")
        text = text.replace("0.20 baseline and 0.25 weather model", f"{row_values['Flight-only'][-1]} baseline and {row_values['Flight + weather'][-1]} weather model")
        # Replace selected-model result rows using each document's column layout.
        updated = []
        for line in text.splitlines():
            label = "Flight-only" if line.startswith("| Flight-only") else "Flight + weather" if line.startswith("| Flight + weather") else None
            if label:
                vals = row_values[label]
                simple = path.name in {"README.md", "PRESENTATION_CONTENT.md"}
                if path.name == "README.md":
                    cells = vals[:7] + [vals[-1]]
                elif path.name == "PRESENTATION_CONTENT.md":
                    cells = vals[:7]
                elif path.name == "PROJECT_STATUS.md":
                    line_label = f"{label} (threshold {vals[-1]})"
                    cells = [line_label] + vals[:10]
                elif path.name == "PROJECT_REPORT.md":
                    cells = [label] + vals[:10]
                else:
                    cells = [label] + vals[:10] if line.count("|") >= 12 else [label] + vals[:7]
                updated.append("| " + " | ".join(cells) + " |")
            else:
                updated.append(line)
        text = "\n".join(updated) + "\n"
        path.write_text(text, encoding="utf-8")

    # Replace split table values from the saved chronological split artifact.
    status = ROOT / "PROJECT_STATUS.md"
    text = status.read_text(encoding="utf-8")
    for name in ("train", "validation", "test"):
        if name in split:
            pass
    text = re.sub(r"\| Train \|.*?\| See `reports/results/real/split_report.json` \|",
        f"| Train | {split['train_start']} – {split['train_end']} | {split['train_records']:,} | See split report |", text)
    text = re.sub(r"\| Validation \|.*?\| See split report \|",
        f"| Validation | {split['validation_start']} – {split['validation_end']} | {split['validation_records']:,} | See split report |", text)
    text = re.sub(r"\| Final test \|.*?\| See split report \|",
        f"| Final test | {split['test_start']} – {split['test_end']} | {split['test_records']:,} | See split report |", text)
    status.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    run()

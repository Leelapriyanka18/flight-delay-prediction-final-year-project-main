"""Reproduce McNemar's paired correctness test from saved test predictions."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from scipy.stats import binomtest, chi2


def run(prediction_path="reports/results/real/paired_test_predictions.csv",
        comparison_path="reports/results/real/flight_only_vs_weather.csv",
        output_path="reports/results/real/mcnemar_test.csv"):
    predictions = pd.read_csv(prediction_path)
    comparison = pd.read_csv(comparison_path)
    selected = comparison[(comparison.model == "XGBoost") &
                          comparison.system.isin(["flight_only", "flight_plus_weather"])]
    thresholds = selected.set_index("system").threshold.to_dict()
    if set(thresholds) != {"flight_only", "flight_plus_weather"}:
        raise ValueError("Expected both frozen XGBoost systems and their thresholds")

    truth = predictions.is_delayed.astype(int).to_numpy()
    flight_correct = (predictions.flight_only_probability.to_numpy() >= thresholds["flight_only"]) == truth
    weather_correct = (predictions.flight_weather_probability.to_numpy() >= thresholds["flight_plus_weather"]) == truth
    flight_only_correct_weather_wrong = int((flight_correct & ~weather_correct).sum())
    weather_correct_flight_only_wrong = int((~flight_correct & weather_correct).sum())
    same_correctness = int((flight_correct == weather_correct).sum())
    discordant = flight_only_correct_weather_wrong + weather_correct_flight_only_wrong
    exact_p = (float(binomtest(min(flight_only_correct_weather_wrong, weather_correct_flight_only_wrong),
                               discordant, .5, alternative="two-sided").pvalue)
               if discordant else 1.0)
    corrected_chi2 = ((abs(flight_only_correct_weather_wrong - weather_correct_flight_only_wrong) - 1) ** 2 / discordant
                      if discordant else 0.0)
    asymptotic_p = float(chi2.sf(corrected_chi2, 1))
    result = pd.DataFrame([{
        "test": "McNemar continuity-corrected; paired correctness",
        "test_rows": len(predictions),
        "flight_only_correct_weather_wrong": flight_only_correct_weather_wrong,
        "weather_correct_flight_only_wrong": weather_correct_flight_only_wrong,
        "same_correctness": same_correctness,
        "discordant_pairs": discordant,
        "continuity_corrected_chi2": corrected_chi2,
        "asymptotic_p_value": asymptotic_p,
        "exact_binomial_p_value": exact_p,
        "flight_only_threshold": thresholds["flight_only"],
        "flight_plus_weather_threshold": thresholds["flight_plus_weather"],
        "test_used_for_selection": False,
    }])
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(destination, index=False)
    return result


if __name__ == "__main__":
    print(run().to_string(index=False))

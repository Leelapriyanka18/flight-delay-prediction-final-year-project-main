"""Refresh the fixed majority-class baseline row from current train/val/test splits."""
import json
from pathlib import Path

import pandas as pd
from src.real_data.train import _majority_baseline_metrics, _prepare, _split


def refresh(data_path="data/real/processed/flights_with_weather.csv", output="reports/results/real"):
    data = _prepare(pd.read_csv(data_path))
    train, val, test, _ = _split(data)
    y_train = train.is_delayed.astype(int).to_numpy()
    y_val = val.is_delayed.astype(int).to_numpy()
    y_test = test.is_delayed.astype(int).to_numpy()
    row = _majority_baseline_metrics(y_train, y_val, y_test)
    out=Path(output); csv_path=out/"flight_only_vs_weather.csv"
    frame=pd.read_csv(csv_path)
    frame=frame[frame.model.ne("Majority-Class Baseline")]
    frame=pd.concat([frame,pd.DataFrame([row])],ignore_index=True)
    split_report=json.loads((out/"split_report.json").read_text(encoding="utf-8"))
    positive=int(split_report["test_target_distribution"]["1"])
    negative=int(split_report["test_target_distribution"]["0"])
    total=positive+negative
    for index, result in frame.iterrows():
        tp=round(float(result.recall)*positive)
        correct=round(float(result.accuracy)*total)
        tn=correct-tp; fp=negative-tn; fn=positive-tp
        if min(tp,tn,fp,fn)<0:
            raise ValueError(f"Cannot reconstruct integer confusion matrix for {result.model}")
        implied_precision=tp/(tp+fp) if tp+fp else 0.0
        if abs(implied_precision-float(result.precision))>1e-8:
            raise ValueError(f"Saved metrics do not imply a consistent confusion matrix for {result.model}")
        frame.loc[index,"specificity"]=tn/negative
        frame.loc[index,"true_negatives"]=tn
        frame.loc[index,"false_positives"]=fp
        frame.loc[index,"false_negatives"]=fn
        frame.loc[index,"true_positives"]=tp
    frame.to_csv(csv_path,index=False)
    (out/"evaluation_metrics.json").write_text(frame.to_json(orient="records",indent=2),encoding="utf-8")
    return row


if __name__ == "__main__":
    print(json.dumps(refresh(),indent=2))

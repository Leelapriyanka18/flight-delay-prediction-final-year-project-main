"""Compare actual Streamlit submissions to the matching single-flight replays."""
from datetime import date
from pathlib import Path
from unittest.mock import patch
import argparse
import pandas as pd
import numpy as np
from streamlit.testing.v1 import AppTest
from src.prediction.predict import FlightDelayPredictor
from scripts.diagnose_predictions import check


def run(folder):
    table = pd.read_csv(folder/"replay.csv",float_precision="round_trip")
    app = AppTest.from_file(Path("app/app.py").resolve(),default_timeout=90).run()
    calls = []
    original = FlightDelayPredictor.predict_single

    def record(p,query):
        res = original(p,query)
        calls.append((query.copy(),res,p.experiment_id))
        return res

    def select(label):
        return next(x for x in app.selectbox if x.label==label)

    comparison=[]
    with patch.object(FlightDelayPredictor,"predict_single",record):
        app.toggle[0].set_value(True).run()
        for r in table.itertuples():
            select("Airline Carrier").set_value(r.carrier)
            app.date_input[0].set_value(date.fromisoformat(r.flight_date))
            app.text_input[0].set_value(str(r.number)).run()
            check(not app.exception and not app.error, [x.value for x in app.error])
            check(not any("Predicted class:" in x.value for x in app.caption),"stale output")
            leg=f"{r.carrier}{r.number} {r.origin_airport} {r.dep} to {r.destination_airport} {r.arr}"
            select("Scheduled leg (local times)").set_value(leg)
            select("Weather source").set_value("Automatic Weather Prediction").run()
            calls.clear()
            app.button[0].click().run()
            check(len(calls)==1 and not app.exception and not app.error,r.flight_id)
            q,result,version=calls[0]
            for k in ("carrier","origin_airport","destination_airport","flight_date"):
                check(str(q[k])==getattr(r,k),k)
            for k in ("scheduled_dep_hour","scheduled_arr_hour","distance_km","scheduled_elapsed_time_min",
                      "temperature_c","humidity_pct","wind_speed_kmh","visibility_km"):
                check(np.isclose(q[k],getattr(r,k),atol=1e-10,rtol=0),k)
            check(q["departure_minute"]==int(r.dep[-2:]) and q["arrival_minute"]==int(r.arr[-2:]),"minutes")
            check(q["weather_source"].split(" | retrieved")[0]==r.source.split(" | retrieved")[0],"weather source")
            raw=result["raw_delay_probability"]
            caption=next(x.value for x in app.caption if "Predicted class:" in x.value)
            check(abs(raw-r.raw)<1e-12 and result["prediction"]==r.predicted and r.predicted in caption,"UI mismatch")
            check(abs(float(caption.split("Delay probability: ")[1].rstrip("%"))-100*raw)<.005001,"display mismatch")
            comparison.append(dict(flight_id=r.flight_id,experiment=version,ui_raw=raw,caption=caption))
            print(r.flight_id,caption,flush=True)
    pd.DataFrame(comparison).to_csv(folder/"ui.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    run(parser.parse_args().folder)


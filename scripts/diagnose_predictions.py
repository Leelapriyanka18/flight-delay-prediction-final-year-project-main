"""Read-only replay. Run python -m scripts.diagnose_predictions --out NEW_DIRECTORY."""
import argparse
from datetime import UTC, datetime, timedelta
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo
from zipfile import ZipFile
import numpy as np
import pandas as pd
from src.prediction.model_sources import CORRECTED_EXPERIMENT as EXP, CORRECTED_MODEL
from src.prediction.predict import FlightDelayPredictor, WEATHER_FEATURES
from src.prediction.schedules import COLUMNS, ROOT
from src.feature_engineering.pipeline import add_temporal_features
from src.real_data.train import _prepare, _metrics
from src.weather.automatic import AIRPORTS, weather, cutoff, observations


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def full(out, model):
    data = pd.read_csv(ROOT/"processed/flights_with_weather.csv",float_precision="round_trip")
    saved = pd.read_csv(EXP/"flight_plus_weather_lightgbm_test_predictions.csv",float_precision="round_trip")
    rows = data.set_index("flight_id").loc[saved.flight_id].reset_index()
    check(len(rows)==51468 and rows.flight_id.is_unique, "test population")
    check(np.array_equal(saved.is_delayed, rows.dep_delay_min.ge(15).astype(int)), "target mismatch")
    check(np.array_equal(saved.is_delayed, rows.is_delayed), "joined target mismatch")
    inputs = model.num_cols + model.cat_cols
    inference = add_temporal_features(rows)[inputs]
    train = _prepare(rows).set_index("flight_id").loc[rows.flight_id,inputs].reset_index(drop=True)
    pd.testing.assert_frame_equal(inference, train)
    from src.real_data.protocol_v2 import META, with_availability
    fitted=list(model.model.feature_names_in_)
    print("Fit columns",fitted,flush=True)
    check(fitted==inputs+META, "pipeline order")
    original=with_availability(_prepare(rows)).set_index("flight_id",drop=False).loc[rows.flight_id,fitted]
    left=model.model[:-1].transform(original)
    right=model.model[:-1].transform(inference)
    check((left!=right).sum()==0, "encoded matrices differ")
    raw = model.model.predict_proba(inference)[:,1]
    diff = np.abs(raw - saved.delay_probability)
    check(diff.max()<1e-7, "probabilities differ")
    pred = raw >= model.threshold
    check(np.array_equal(pred,saved.prediction),"threshold mismatch")
    rows["raw"] = raw
    rows["saved"] = saved.delay_probability
    rows["predicted"] = np.where(pred,"DELAYED","ON TIME")
    rows["actual"] = np.where(rows.is_delayed,"DELAYED","ON TIME")
    rows["correct"] = rows.actual == rows.predicted
    rows["error_type"] = np.select([pred & rows.correct, (~pred) & rows.correct, pred],["TP","TN","FP"],"FN")
    rows["display_ambiguity"] = (np.round(raw,4)>=model.threshold)!=pred
    rows.to_csv(out/"full-test.csv",index=False)
    metrics = _metrics(rows.is_delayed,raw,model.threshold)
    expected = pd.read_csv(EXP/"model_comparison.csv").query("model=='LightGBM' and system=='flight_plus_weather'").iloc[0]
    for key,value in metrics.items():
        check(np.isclose(value,expected[key],atol=1e-10,rtol=0),key)
    stats = dict(model=model.model_name,experiment=model.experiment_id,system=model.model_configuration,
                 file=CORRECTED_MODEL.name,sha256=hashlib.sha256(CORRECTED_MODEL.read_bytes()).hexdigest(),
                 threshold=model.threshold,features=inputs,encoded=len(model.model[:-1].get_feature_names_out()),
                 unknown={k:int((~rows[k].isin(model.category_options[k])).sum()) for k in model.cat_cols},
                 count=len(rows),max_error=float(diff.max()),threshold_rounding=int(rows.display_ambiguity.sum()),
                 incorrect_status=int((pred!=saved.prediction).sum()),metrics=metrics)
    obs=observations()
    for origin, g in rows.groupby("origin_airport"):
        w=obs[obs.airport_code==origin].set_index("utc")
        target=pd.to_datetime(g.prediction_timestamp_utc,utc=True)
        idx=w.index.get_indexer(target,method="pad",tolerance=pd.Timedelta(hours=6))
        check((idx>=0).all(),origin)
        chosen=w.iloc[idx]
        check(np.array_equal(chosen.index,pd.to_datetime(g.weather_timestamp_utc,utc=True)),origin)
        check(np.array_equal(chosen.station_id,g.station_id),origin)
        check(np.allclose(chosen[list(WEATHER_FEATURES)],g[list(WEATHER_FEATURES)],atol=1e-9,rtol=0),origin)
    stats["weather_matches"]=len(rows)
    stats["small_misses_15_to_29"]=int(((rows.error_type=="FN") & (rows.dep_delay_min<30)).sum())
    stats["false_alerts_under_0_3"]=int(((rows.error_type=="FP") & (raw<.3)).sum())
    print(json.dumps(stats,indent=2),flush=True)
    (out/"metrics.json").write_text(json.dumps(stats,indent=2))
    return rows


def match_schedules(rows):
    days=["2024-03-"+str(d) for d in (18,22,26,31)]
    with ZipFile(ROOT/"raw/bts/bts_2024_03.zip") as z:
        name, = [n for n in z.namelist() if n.endswith(".csv")]
        with z.open(name) as f:
            chunks = [a[a.FlightDate.isin(days) & a.Origin.isin(AIRPORTS)].copy()
                      for a in pd.read_csv(f,usecols=COLUMNS+["DepDelay"],chunksize=50000,
                                           encoding="latin1",dtype=str)]
    raw=pd.concat(chunks).dropna()
    raw["key"]=list(zip(raw.FlightDate,raw.Reporting_Airline,raw.Origin,raw.Dest,
                        raw.CRSDepTime.astype(int),raw.CRSArrTime.astype(int)//100,
                        raw.CRSElapsedTime.astype(float),raw.Distance.astype(float)))
    valid=raw.drop_duplicates("key",keep=False).set_index("key").to_dict("index")
    sample=rows[rows.flight_date.isin(days)].groupby(["flight_date","is_delayed"]).sample(n=15,random_state=421)
    for row in sample.sort_values(["flight_date","flight_id"]).itertuples():
        local=(datetime.fromisoformat(row.prediction_timestamp_utc).replace(tzinfo=UTC)+timedelta(hours=1)).astimezone(
            ZoneInfo("America/"+AIRPORTS[row.origin_airport][2])).replace(tzinfo=None)
        k=(row.flight_date,row.carrier,row.origin_airport,row.destination_airport,local.hour*100+local.minute,
           row.scheduled_arr_hour,row.scheduled_elapsed_time_min,round(row.distance_km/1.609344))
        record=valid[k]
        check(float(record["DepDelay"])==row.dep_delay_min and local.hour==row.scheduled_dep_hour,"BTS mismatch")
        check(cutoff(row.origin_airport,local).isoformat()[:19]==row.prediction_timestamp_utc.replace(" ","T"),"cutoff")
        yield row,local,record


def replay(rows,out,p):
    report=[]
    for row,local,bts in match_schedules(rows):
        w,source=weather(row.origin_airport,local)
        check(all(np.isclose(w[k],getattr(row,k)) for k in WEATHER_FEATURES),"weather")
        query=dict(flight_date=local.date(),carrier=row.carrier,origin_airport=row.origin_airport,
                   destination_airport=row.destination_airport,scheduled_dep_hour=local.hour,
                   scheduled_arr_hour=int(bts["CRSArrTime"])//100,scheduled_elapsed_time_min=float(bts["CRSElapsedTime"]),
                   distance_km=float(bts["Distance"])*1.609344,**w)
        res=p.predict_single(query)
        x=add_temporal_features(pd.DataFrame([p.validate_input(query)]))[p.num_cols+p.cat_cols]
        raw=float(p.model.predict_proba(x)[0,1])
        check(abs(raw-res["raw_delay_probability"])<1e-12 and abs(raw-row.saved)<1e-7 and res["prediction"]==row.predicted and
              res["delay_probability"]==round(raw,4),"single replay failed")
        report.append(dict(flight_id=row.flight_id,number=bts["Flight_Number_Reporting_Airline"],
                           dep=local.strftime("%H:%M"),arr=bts["CRSArrTime"].zfill(4)[:2]+":"+bts["CRSArrTime"][-2:],
                           **query,source=source,delay_minutes=row.dep_delay_min,raw=raw,saved=row.saved,
                           predicted=res["prediction"],actual=row.actual,correct=row.correct,classification=row.error_type))
    table=pd.DataFrame(report)
    table.to_csv(out/"replay.csv",index=False)
    print(table.classification.value_counts(),flush=True)
    scenarios=[]
    for field,value in [("baseline",None),("temperature_c",2.),("humidity_pct",95.),("wind_speed_kmh",55.),("visibility_km",1.),("adverse",None)]:
        conditions=dict(temperature_c=22.,humidity_pct=65.,wind_speed_kmh=15.,visibility_km=10.)
        if field=="adverse":
            conditions.update(temperature_c=2.,humidity_pct=95.,wind_speed_kmh=55.,visibility_km=1.)
        elif value is not None:
            conditions[field]=value
        r=p.predict_single(dict(carrier="AA",origin_airport="ORD",destination_airport="LAX",flight_date="2024-03-20",
                                scheduled_dep_hour=17,scheduled_arr_hour=20,distance_km=1500,scheduled_elapsed_time_min=180,**conditions))
        scenarios.append(dict(change=field,**conditions,score=r["delay_probability"],status=r["prediction"]))
    pd.DataFrame(scenarios).to_csv(out/"scenarios.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    dest=parser.parse_args().out
    dest.mkdir(parents=True,exist_ok=False)
    predictor=FlightDelayPredictor()
    replay(full(dest,predictor),dest,predictor)



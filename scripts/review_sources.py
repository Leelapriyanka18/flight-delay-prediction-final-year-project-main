from pathlib import Path
import json, hashlib, tempfile
import pandas as pd
from src.real_data import acquire as a
from src.weather.automatic import AIRPORTS
from src.prediction.predict import FlightDelayPredictor
p=FlightDelayPredictor()
print('classes',p.model.classes_)
assert list(p.model.classes_)==[0,1]
base=Path('data/real')
m=json.loads((base/'processed/source_manifest.json').read_text())
stations={k:v['noaa_station'] for k,v in m['airport_timezones'].items()}
history=pd.read_csv(base/'raw/noaa/isd-history.csv',dtype=str)
for k,s in stations.items():
 r=history[history.USAF+history.WBAN==s].iloc[0]
 print(k,r.ICAO,r.LAT,r.LON,AIRPORTS[k])
 assert r.ICAO=='K'+k and all(abs(float(x)-y)<.1 for x,y in zip((r.LAT,r.LON),AIRPORTS[k][:2]))
for q in [False,True]:
 root=base/'q2_2024' if q else base
 src=root/'processed'
 files=json.loads((src/'source_manifest.json').read_text())['sources'] if q else m['bts_archives']+m['noaa_station_files']+[m['noaa_station_history']]
 for item in files:
  path=root/'raw'/Path(item['path']).parent.name/Path(item['path']).name
  assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256'],path
 print(root,len(files),'hashes match')
 with tempfile.TemporaryDirectory(dir='..') as tmp:
  f=a.acquire_flights(root/'raw',processed_dir=tmp,**(dict(periods=[(2024,i) for i in (4,5,6)],date_start='2024-04-01',date_end='2024-07-01',id_prefix='BTS-Q2-2024') if q else {}))
  w=a.acquire_weather(stations,output_dir=root/'raw',processed_dir=tmp,**(dict(date_start='2024-03-31',date_end='2024-07-02') if q else {}))
  j=a.match_weather(f,w,stations)
  j.to_csv(Path(tmp)/'flights_with_weather.csv',index=False,lineterminator='\n')
  for file in Path(tmp).glob('*.csv'):
   d=pd.read_csv(file)
   print(file.name,len(d),d.isna().sum().loc[lambda x:x>0].to_dict(),'duplicate keys',d.duplicated(['flight_id'] if 'flight_id' in d else ['station_id','weather_timestamp_utc']).sum())
   pd.testing.assert_frame_equal(d,pd.read_csv(src/file.name))
  assert (j.dep_delay_min.ge(15)==j.is_delayed).all() and (j.origin_airport==j.airport_code).all()
  print('ranges',j.select_dtypes('number').agg(['min','max']).T)

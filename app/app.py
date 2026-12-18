"""
Streamlit Web Application for Flight Delay Prediction with Weather Integration.
Features historical schedules, manual or automatic weather inference, rule-based risk indicators, a weather simulator, and audit certificate export.
"""

import os
import sys
import logging
from datetime import datetime, time, UTC
from zipfile import BadZipFile

# Ensure project root directory is in sys.path for robust importing
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import json
import pandas as pd
import numpy as np
import streamlit as st

from src.prediction.predict import FlightDelayPredictor, ModelCompatibilityError, WEATHER_RANGES
from src.prediction.model_sources import (
    MODEL_SOURCES, DEFAULT_SOURCE, CORRECTED_MANIFEST,
)

from src.prediction.schedules import lookup
from src.weather.automatic import weather, KEYS

# Recheck the cutoff on submission even if the same itinerary was previewed.
# The immutable NOAA observations are cached in the weather module.

LOGGER = logging.getLogger(__name__)

# Page Configuration
st.set_page_config(
    page_title="Flight Delay AI Analytics Dashboard",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Aviation analytics presentation layer
st.markdown("""
<style>
:root{--navy:#10233f;--blue:#2463a8;--ink:#172b43;--muted:#66778b;--line:#dce5ee}
.stApp{background:linear-gradient(180deg,#f4f7fb 0,#f8fafc 340px);color:var(--ink);font-family:Inter,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}
[data-testid="stHeader"]{background:transparent}.block-container{max-width:1440px;padding-top:2rem;padding-bottom:2rem}
[data-testid="stMain"] [data-testid="stWidgetLabel"] p{color:#172b43;overflow-wrap:anywhere}
[data-testid="stMain"] [data-testid="stCaptionContainer"] p{color:#43566d;overflow-wrap:anywhere}
[data-testid="stMain"] [data-testid="stTooltipIcon"]{color:#43566d}
[data-testid="stSidebar"]{background:#10233f;border-right:1px solid #233c5c}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] :is(p,h3,h4),[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,[data-testid="stSidebar"] [role="radiogroup"] label p{color:#e8f0f8}
[data-testid="stSidebar"] hr{border-color:#38506e}
[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"]{background:#fff;border-radius:15px}
.hero-container{position:relative;overflow:hidden;background:linear-gradient(115deg,#10233f,#173d67 72%,#1e5276);padding:2.2rem 2.5rem;border:1px solid #284c70;border-radius:18px;color:white;box-shadow:0 16px 38px #10233f24;margin:.3rem 0 1.35rem}
.hero-container:after{content:'';position:absolute;right:4%;top:48%;width:190px;height:1px;background:#83d4df55;transform:rotate(-20deg);box-shadow:0 12px 0 #83d4df24,0 -12px 0 #83d4df24}
.hero-kicker{color:#83d4df;font-size:.74rem;text-transform:uppercase;letter-spacing:.16em;font-weight:700}.hero-title{font-size:clamp(1.8rem,3vw,2.65rem);line-height:1.1;font-weight:760;margin:.55rem 0 .45rem;letter-spacing:-.035em;color:#fff}
.hero-subtitle{font-size:1.08rem;color:#d5e4f1;margin:.25rem 0;font-weight:500}.hero-copy{color:#b6c9da;font-size:.94rem;max-width:760px;line-height:1.6;margin-top:.65rem}
.hero-badge{display:inline-block;background:#6fc7d61f;color:#b3edf0;border:1px solid #8fdce147;padding:.38rem .75rem;border-radius:99px;font-size:.78rem;font-weight:600;margin-top:.95rem}
.section-kicker{color:#66809a;text-transform:uppercase;font-size:.72rem;letter-spacing:.13em;font-weight:750;margin:1.5rem 0 .35rem}.section-heading{color:var(--navy);font-size:1.35rem;font-weight:750;letter-spacing:-.02em;margin:0 0 .2rem}.section-copy{color:var(--muted);font-size:.9rem;margin:0 0 1rem}
.status-card{min-height:94px;background:white;border:1px solid var(--line);border-radius:13px;padding:1rem 1.15rem;box-shadow:0 4px 14px #18314d0b}.status-label{color:#718196;font-size:.68rem;font-weight:750;letter-spacing:.1em;text-transform:uppercase}.status-value{color:var(--navy);font-size:1.2rem;font-weight:750;margin-top:.35rem}
.custom-card{background:#fff;padding:1.35rem 1.45rem;border-radius:15px;border:1px solid var(--line);box-shadow:0 7px 22px #18314d0b;margin-bottom:1.2rem}.card-title{font-size:1.08rem;font-weight:750;color:var(--navy);margin-bottom:.9rem;border-bottom:1px solid #e9eff5;padding-bottom:.7rem}
.status-pill{display:inline-flex;align-items:center;gap:6px;background:#e8f7f1;color:#17664e;border:1px solid #bfe6d6;padding:.4rem .8rem;border-radius:20px;font-size:.82rem;font-weight:650}.status-dot{width:8px;height:8px;background:#23a47a;border-radius:50%}
.result-banner-ontime,.result-banner-delayed{padding:1.6rem;border-radius:15px;text-align:center;margin:.5rem 0 1rem}.result-banner-ontime{background:linear-gradient(120deg,#eff9f5,#e5f4ed);border:1px solid #abd9c6;color:#155b45}.result-banner-delayed{background:linear-gradient(120deg,#fff4f0,#fde9e4);border:1px solid #efb9aa;color:#8f3022}
.result-status-title{font-size:1.55rem;font-weight:800;margin:0;letter-spacing:.01em}.result-status-sub{font-size:.94rem;margin-top:.35rem;opacity:.88}.metric-box{background:#fff;border:1px solid var(--line);border-radius:13px;padding:1.05rem;text-align:center;box-shadow:0 4px 14px #18314d0a;height:100%}.metric-box-title{font-size:.72rem;font-weight:700;color:#708095;text-transform:uppercase;letter-spacing:.07em;margin-bottom:.45rem}.metric-box-value{font-size:1.65rem;font-weight:800;color:var(--navy)}
.probability-track{height:12px;position:relative;border-radius:99px;background:#e8eef4;margin:1rem 0 .45rem}.probability-fill{height:12px;border-radius:99px;background:linear-gradient(90deg,#3c9d90,#2679b7)}.probability-threshold{position:absolute;top:-5px;height:22px;border-left:2px dashed #d18b38}.probability-legend{display:flex;justify-content:space-between;color:#728197;font-size:.78rem}
.risk-card{background:#fff8e9;border-left:4px solid #d99a38;padding:.8rem 1.1rem;border-radius:8px;margin-bottom:.6rem;color:#76521c;font-size:.9rem;font-weight:600}.arch-card-base,.arch-card-proposed{background:#fff;border:1px solid var(--line);border-top:4px solid #8796a7;border-radius:13px;padding:1.3rem}.arch-card-proposed{border-color:#bdd4e9;border-top-color:#347eb4;box-shadow:0 6px 18px #2563a812}
.footer-text{text-align:center;color:#8290a0;font-size:.8rem;margin-top:2.8rem;padding:1.25rem .5rem .3rem;border-top:1px solid var(--line)}div.stButton>button[kind="primary"]{min-height:3.15rem;border-radius:10px;font-weight:750;letter-spacing:.035em;background:#1d5e96;border:1px solid #1d5e96;box-shadow:0 6px 16px #1d5e9633}div.stButton>button[kind="primary"]:hover{background:#174c7b;border-color:#174c7b}
.status-label,.metric-box-title,.probability-legend{color:#43566d}.status-value,.metric-box-value,.card-title{overflow-wrap:anywhere}.probability-legend{gap:.6rem;flex-wrap:wrap}
@media(max-width:760px){.block-container{padding:1rem 1rem 2rem}.hero-container{padding:1.5rem}.hero-container:after{right:2%;width:90px}.custom-card{padding:1rem}.status-card{min-height:78px}.metric-box{padding:.8rem}.metric-box-title{letter-spacing:0}}
@media(max-width:640px){.metric-box-value,.hero-copy,[data-testid="stCaptionContainer"]{overflow-wrap:anywhere}.hero-container:after{display:none}.metric-box{height:auto}}
</style>
""", unsafe_allow_html=True)

MODEL_PATH = str(MODEL_SOURCES[DEFAULT_SOURCE])

@st.cache_resource
def load_predictor(model_path, manifest_path):
    try:
        loaded = FlightDelayPredictor(model_path, manifest_path=manifest_path)
        if not loaded.is_real_model or loaded.model_name != "LightGBM" or abs(loaded.threshold - 0.23) > 1e-9:
            raise ModelCompatibilityError("Selected model source does not match the artifact")
        return loaded, None
    except FileNotFoundError:
        return None, f"Missing model artifact or verification manifest. Restore the selected files: {model_path}"
    except ModuleNotFoundError as err:
        return None, f"Missing model dependency: {err.name}. Install the pinned requirements.txt in the active environment."
    except ModelCompatibilityError as err:
        LOGGER.exception("Incompatible flight delay model artifact")
        return None, f"Incompatible model artifact or integrity verification failed: {err}. Restore the matching artifact and manifest."
    except ValueError:
        LOGGER.exception("Unreadable flight delay model artifact")
        return None, "Corrupt or unreadable model artifact. Restore the original selected artifact."
    except Exception:
        LOGGER.exception("Failed to load the configured flight delay model artifact")
        return None, "Model loading failed unexpectedly. Check the application log."

predictor, model_error = load_predictor(MODEL_PATH, str(CORRECTED_MANIFEST))

# ==========================================
# SIDEBAR NAVIGATION & STATUS
# ==========================================
with st.sidebar:
    st.markdown("### ✈️ Flight Delay AI")
    st.markdown("---")
    
    nav_option = st.radio(
        "Navigation",
        ["Flight Delay Predictor", "What-If Weather Simulator", "\U0001f4ca Existing vs Proposed Results", "Academic Methodology", "About Project"],
        index=0
    )
    
    st.markdown("---")
    st.markdown("#### Model Status")
    if predictor is not None:
        st.markdown('''
        <div class="status-pill">
            <div class="status-dot"></div>
            Model Artifact Loaded
        </div>
        ''', unsafe_allow_html=True)
        st.caption(f"**Model**: {predictor.model_name}")
        st.caption(f"**Threshold**: {predictor.threshold:.2f} | **Version**: {predictor.model_version}")
        with st.expander("Loaded model configuration"):
            st.caption(f"{predictor.model_configuration} | {predictor.experiment_id}")
            st.json(predictor.model_parameters)
            st.write({"numeric_features": predictor.num_cols, "categorical_features": predictor.cat_cols})
        st.caption("Real BTS/NOAA model" if predictor.is_real_model else "Synthetic demonstration model")
    else:
        st.error(model_error)
        st.caption(f"Selected artifact: {MODEL_PATH}. No model fallback is automatic.")
        
    st.markdown("---")
    st.caption("B.Tech Major Project Submission")

# ==========================================
# HERO HEADER SECTION
# ==========================================
st.markdown(f'''
<div class="hero-container">
    <div class="hero-kicker">Aviation intelligence &bull; Weather-aware analysis</div>
    <div class="hero-title">FLIGHT DELAY<br>PREDICTION SYSTEM</div>
    <div class="hero-subtitle">AI-Powered Aviation Delay Risk Analysis</div>
    <div class="hero-copy">Predict whether a flight may depart 15 minutes or more behind schedule using its route, schedule and manual or automatic airport weather. The trained model returns a delay probability and applies its configured decision threshold.</div>
    <div class="hero-badge">{"Model unavailable" if predictor is None else "Real BTS + NOAA trained model" if predictor.is_real_model else "Synthetic demonstration model"} &nbsp;&bull;&nbsp; Manual weather or automatic archive and forecast lookup</div>
</div>
''', unsafe_allow_html=True)

if predictor is not None:
    status_cols = st.columns(4)
    status_items = [("MODEL", predictor.model_name), ("MODEL VERSION", predictor.model_version),
                    ("PREDICTION TARGET", "Departure delay &ge; 15 min"),
                    ("DECISION THRESHOLD", f"{predictor.threshold * 100:.0f}%")]
    for col, (label, value) in zip(status_cols, status_items):
        with col:
            st.markdown(f'<div class="status-card"><div class="status-label">{label}</div><div class="status-value">{value}</div></div>', unsafe_allow_html=True)
    st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)

# ==========================================
# TAB 1: MANUAL-INPUT DELAY PREDICTOR
# ==========================================
if nav_option == "Flight Delay Predictor":
    if predictor is None:
        st.error(model_error)
    else:
        st.markdown('<div class="section-kicker">Prediction workspace</div><div class="section-heading">Flight information &amp; weather conditions</div><div class="section-copy">Enter the scheduled route and manual or automatic origin weather for this prediction.</div>', unsafe_allow_html=True)
        col_left, col_right = st.columns(2)
        
        # Flight Details Card
        with col_left, st.container(border=True):
            st.subheader("Flight schedule details")
            
            st.markdown('<div class="section-kicker">Flight details</div>', unsafe_allow_html=True)
            carriers = list(predictor.category_options["carrier"]) if predictor.is_real_model else ["AA", "DL", "UA", "WN", "B6", "AS"]
            carrier = st.selectbox("Airline Carrier", carriers, index=carriers.index("UA"), help="Select commercial airline carrier code")
            
            flight_date = st.date_input("Flight Date", pd.to_datetime("2024-03-20"))
            search = st.toggle("Search historical BTS schedules", help="Reporting airline, January to June 2024. Manual entry remains available for other dates.")
            flight_id = "Manual entry"
            if search:
                number = st.text_input("Flight number", max_chars=5, placeholder="555")
                if not number:
                    st.info("Try DL 555 on 20 March 2024. Enter digits only.")
                    st.stop()
                try:
                    with st.spinner("Searching local BTS schedules..."):
                        legs = lookup(flight_date, carrier, number.strip(), predictor)
                except (OSError, BadZipFile, ValueError, KeyError) as err:
                    st.error(str(err) if type(err) is ValueError else "BTS archive unavailable. Use manual entry.")
                    st.stop()
                flight_id = st.selectbox("Scheduled leg (local times)", list(legs))
                origin, dest, dep, arr, elapsed_time, distance_km = legs[flight_id]
                dep_hour, arr_hour = int(dep[:2]), int(arr[:2])
                dep_min, arr_min = int(dep[2:]), int(arr[2:])
                st.caption(f"BTS reporting carrier | {distance_km:.2f} km | {elapsed_time} minutes. Scheduled times only.")
            else:
                airports = ["ATL", "ORD", "DFW", "JFK", "LAX", "SFO", "MIA", "SEA", "DEN", "CLT"]
                origins = list(predictor.supported_origins) if predictor.is_real_model else airports
                origin = st.selectbox("Origin Airport", origins, index=origins.index("SFO"), help="Real models support ATL, DFW, JFK, LAX, ORD and SFO only.")
                if predictor.is_real_model:
                    st.caption("Supported origins: ATL, DFW, JFK, LAX, ORD, SFO. Other origins are outside the evaluated coverage and are rejected by the prediction backend.")
            
                # Destination options filtered to prevent identical origin & destination
                destinations = predictor.category_options["destination_airport"] if predictor.is_real_model else airports
                dest_options = [a for a in destinations if a != origin]
                dest = st.selectbox("Destination Airport", dest_options, index=dest_options.index("ORD") if "ORD" in dest_options else 0, help="Select arrival destination airport code")
            
                st.markdown('<div class="section-kicker">Date & schedule</div>', unsafe_allow_html=True)
            
                # Departure hour selector formatted as readable 24h & 12h time (e.g. "17:00 (5:00 PM)")
                hours_map = {h: f"{h:02d} ({h % 12 or 12} {'AM' if h < 12 else 'PM'})" for h in range(24)}
                dep_hour = st.selectbox("Scheduled Departure Time", list(hours_map.keys()), format_func=lambda x: hours_map[x], index=6, help="Scheduled hour in the origin airport's local time; this model uses whole hours.")
            
                dep_min = st.number_input("Departure minute", 0, 59, 32, help="Used for weather alignment. The classifier uses the scheduled hour.")
                distance_km = st.number_input("Flight Distance (km)", min_value=100.0, max_value=6000.0, value=2970.849024, step=50.0, format="%.6f", help="Enter scheduled route distance in kilometers, not miles.")
                elapsed_time = st.number_input("Scheduled Duration (min)", min_value=30, max_value=600, value=257, step=1, help="Enter scheduled elapsed time in minutes, not actual flight duration.")
            
                arr_hour = st.selectbox("Scheduled Arrival Hour (destination local time)", list(hours_map.keys()), format_func=lambda x: hours_map[x], index=12)
                arr_min = st.number_input("Arrival minute", 0, 59, 49)
                st.caption("Departure is origin-local. Enter the timetable's destination-local arrival hour, including for next-day arrivals; it is not calculated from duration. Initial schedule: BTS UA2226, 20 March 2024. When changing routes manually, update times, duration and distance too.")
            

        # Weather Details Card
        with col_right, st.container(border=True):
            st.subheader("Origin airport weather")
            
            st.markdown('<div class="section-kicker">Sky & precipitation</div>', unsafe_allow_html=True)
            if predictor.is_real_model:
                st.caption("The real model uses temperature, humidity, wind speed and visibility. Precipitation and weather condition affect only rule-based warnings/indicators; pressure is recorded for context. These three fields are excluded from real-model inference.")
            mode = st.selectbox("Weather source", ["Manual Weather Prediction", "Automatic Weather Prediction"])
            weather_source = "Manual entry"
            if mode.startswith("Automatic"):
                st.caption("Forecasts may behave differently from training observations. One hour before departure. NOAA archive for Jan-Jun 2024 or [Open-Meteo](https://open-meteo.com/) forecasts for upcoming cutoffs. Forecasts are hourly estimates.")
                local = datetime.combine(flight_date, time(dep_hour, dep_min))
                try:
                    with st.spinner("Looking up origin weather..."):
                        values, weather_source = weather(origin, local)
                except (ValueError, OSError, KeyError, TypeError) as err:
                    st.error(str(err) if type(err) is ValueError else "Weather archive unavailable. Choose manual weather.")
                    st.stop()
                temp, humidity, wind_speed, visibility, precipitation, pressure = [values.get(k) for k in KEYS]
                weather_cond = values.get("weather_condition", "Unavailable")
                st.write(f"{temp:g} C | {humidity:.1f}% humidity | {wind_speed:g} km/h wind | {visibility:g} km visibility")
                if precipitation is None:
                    st.caption("Precipitation, pressure and condition are unavailable in this archive. Related warnings are omitted.")
                else:
                    st.caption(f"{weather_cond} | {precipitation:g} mm precipitation | {pressure:g} hPa")
                st.caption(weather_source)
            else:
                weather_conditions = ["Clear", "Partly Cloudy", "Overcast", "Foggy", "Rain", "Heavy Rain", "Thunderstorm", "Snow", "Windy"]
                st.caption("Manual values are examples. Choose automatic weather for the archived observation or a supported forecast.")
                weather_cond = st.selectbox("Weather Condition", weather_conditions, index=0)
            
                st.markdown('<div class="section-kicker">Surface conditions</div>', unsafe_allow_html=True)
                temp = st.slider("Temperature (°C)", min_value=WEATHER_RANGES["temperature_c"][0], max_value=WEATHER_RANGES["temperature_c"][1], value=10.0, step=0.5, help="Surface ambient temperature in Celsius")
                humidity = st.slider("Relative Humidity (%)", min_value=WEATHER_RANGES["humidity_pct"][0], max_value=WEATHER_RANGES["humidity_pct"][1], value=40.0, step=1.0)
                wind_speed = st.slider("Wind Speed (km/h)", min_value=WEATHER_RANGES["wind_speed_kmh"][0], max_value=WEATHER_RANGES["wind_speed_kmh"][1], value=3.0, step=1.0)
                visibility = st.slider("Visibility (km)", min_value=WEATHER_RANGES["visibility_km"][0], max_value=WEATHER_RANGES["visibility_km"][1], value=10.0, step=0.5)
            
                col_w1, col_w2 = st.columns(2)
                with col_w1:
                    precipitation = st.number_input("Precipitation (mm)", min_value=0.0, max_value=50.0, value=0.0, step=0.5)
                with col_w2:
                    pressure = st.number_input("Pressure (hPa)", min_value=950.0, max_value=1050.0, value=1013.2, step=1.0)


        st.caption("Schedule, route, carrier and derived calendar fields affect ML predictions. Calendar fields are calculated from the submitted local flight date and departure hour.")
        st.markdown("<br>", unsafe_allow_html=True)
        btn_col1, btn_col2, btn_col3 = st.columns([1, 2, 1])
        with btn_col2:
            predict_btn = st.button("PREDICT FLIGHT DELAY RISK", type="primary", width="stretch")

        if predict_btn:
            input_query = {
                "flight_id": flight_id,
                "weather_source": weather_source,
                "departure_minute": dep_min, "arrival_minute": arr_min,
                "carrier": carrier,
                "origin_airport": origin,
                "destination_airport": dest,
                "flight_date": flight_date,
                "scheduled_dep_hour": dep_hour,
                "scheduled_arr_hour": arr_hour,
                "distance_km": distance_km,
                "scheduled_elapsed_time_min": elapsed_time,
                "temperature_c": temp,
                "humidity_pct": humidity,
                "wind_speed_kmh": wind_speed,
                "visibility_km": visibility,
                "precipitation_mm": precipitation,
                "pressure_hpa": pressure,
                "weather_condition": weather_cond
            }
            
            input_query = {k: v for k, v in input_query.items() if v is not None}
            with st.spinner("Calculating departure risk..."):
                try:
                    res = predictor.predict_single(input_query)
                    res["predicted_at"] = datetime.now(UTC).isoformat(timespec="seconds")
                    if precipitation is None:
                        res["feature_impacts"].pop("Precipitation Impact", None)
                except ValueError as err:
                    st.error(f"Prediction input error: {err}")
                    res = None
                except Exception:
                    LOGGER.exception("Unexpected flight-delay prediction failure")
                    st.error("Prediction failed unexpectedly. Check the application log and try again.")
                    res = None

            if res is not None:
                st.markdown("---")
                st.subheader("Flight Prediction Results")
                st.write(f"**{carrier} | {origin} to {dest}** | {flight_date} | Departure {dep_hour:02d}:{dep_min:02d} local")
                st.caption("This classifier estimates a delay of at least 15 minutes. It does not estimate delay duration.")

                # Result Banner Card
                if res["prediction"] == "DELAYED":
                    st.markdown(f'''
                    <div class="result-banner-delayed">
                        <div class="result-status-title">PREDICTION: DELAYED</div>
                        <div class="result-status-sub">Delay probability meets the configured decision threshold for departure delay ≥ 15 minutes.</div>
                    </div>
                    ''', unsafe_allow_html=True)
                else:
                    st.markdown(f'''
                    <div class="result-banner-ontime">
                        <div class="result-status-title">PREDICTION: NO DELAY &ge; 15 MIN</div>
                        <div class="result-status-sub">Delay probability is below the configured threshold for departure delay ≥ 15 minutes.</div>
                    </div>
                    ''', unsafe_allow_html=True)

                # Probability display is a visual scale of the existing model output.
                probability_pct = res["raw_delay_probability"] * 100
                digits = 6 if abs(probability_pct - res["decision_threshold"] * 100) < .005 else 2
                threshold_pct = res["decision_threshold"] * 100
                probability_width = min(100.0, max(0.0, probability_pct))
                threshold_position = min(100.0, max(0.0, threshold_pct))
                st.markdown(f'''
                <div class="custom-card">
                    <div class="card-title">Delay probability</div>
                    <div style="display:flex;align-items:baseline;gap:.55rem">
                        <span style="font-size:2.35rem;font-weight:800;color:#10233f">{probability_pct:.{digits}f}%</span>
                        <span style="color:#718196">Predicted probability</span>
                    </div>
                    <div class="probability-track">
                        <div class="probability-fill" style="width:{probability_width}%"></div>
                        <div class="probability-threshold" style="left:{threshold_position}%"></div>
                    </div>
                    <div class="probability-legend"><span>0%</span><span>Decision threshold: {threshold_pct:.1f}%</span><span>100%</span></div>
                </div>
                ''', unsafe_allow_html=True)

                # Metrics Grid
                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    st.markdown(f'''
                    <div class="metric-box">
                        <div class="metric-box-title">Predicted Class Probability (Uncalibrated)</div>
                        <div class="metric-box-value" style="color: #2563EB;">{res["confidence_pct"]}%</div>
                    </div>
                    ''', unsafe_allow_html=True)
                with m2:
                    st.markdown(f'''
                    <div class="metric-box">
                        <div class="metric-box-title">Delay Probability</div>
                        <div class="metric-box-value" style="color: {"#DC2626" if res["prediction"] == "DELAYED" else "#059669"};">{probability_pct:.{digits}f}%</div>
                    </div>
                    ''', unsafe_allow_html=True)
                with m3:
                    st.markdown(f'''
                    <div class="metric-box">
                        <div class="metric-box-title">Decision Threshold</div>
                        <div class="metric-box-value" style="color: #0F172A;">{res["decision_threshold"] * 100:.1f}%</div>
                    </div>
                    ''', unsafe_allow_html=True)
                with m4:
                    st.markdown(f'''
                    <div class="metric-box">
                        <div class="metric-box-title">Loaded Model</div>
                    <div class="metric-box-value" style="font-size: 1.1rem; line-height: 2.2rem; color: #1E3A8A;">{res["model_name"]} v{predictor.model_version}</div>
                    </div>
                    ''', unsafe_allow_html=True)

                # Rule-based operational indicators (not learned feature explanations)
                st.markdown("<br>", unsafe_allow_html=True)
                col_xai1, col_xai2 = st.columns(2)

                with col_xai1:
                    st.markdown("#### ⚡ Rule-Based Risk Flags")
                    if res["risk_factors"]:
                        for risk in res["risk_factors"]:
                            st.markdown(f'<div class="risk-card">⚠️ <span>{risk}</span></div>', unsafe_allow_html=True)
                    else:
                        st.success("✅ No rule-based warning flags were triggered for this input.")

                with col_xai2:
                    st.markdown("#### Rule-Based Risk Indicators (not model explanations)")
                    if "feature_impacts" in res:
                        df_xai = pd.DataFrame(list(res["feature_impacts"].items()), columns=["Indicator", "Rule Score"])
                        st.bar_chart(df_xai, x="Indicator", y="Rule Score", horizontal=True,
                                     x_label="Rule score (arbitrary units)", y_label="Indicator",
                                     color="#3B82F6", height=240)
                        st.dataframe(df_xai, hide_index=True, width="stretch")
                    st.caption("Scores use arbitrary rule units, not probabilities or calibrated risk scores. Zero means that indicator's formula assigns no score for the submitted input; it is not missing data. The departure-hour rule assigns 4 outside its evening window and 18 inside it.")
                    st.caption("These manually defined thresholds are descriptive warnings, not contributions computed by the trained model.")

                if digits > 2:
                    st.caption("Close to threshold. Extra digits are shown because the decision uses the unrounded score.")
                st.caption(f"Decision threshold used: {res['decision_threshold']:.2f}")
                st.caption(f"Decision rule: DELAYED when delay probability is greater than or equal to {res['decision_threshold'] * 100:g}%; otherwise ON TIME (departure delay below 15 minutes).")
                st.caption(f"Predicted class: {res['prediction']} | On-time probability: {100-probability_pct:.{digits}f}% | Delay probability: {probability_pct:.{digits}f}%")
                st.info("Probability is generated by the trained model and is not a calibrated operational probability.")
                st.markdown("#### Prediction input summary")
                summary_flight, summary_weather = st.columns(2)
                with summary_flight:
                    st.dataframe(pd.DataFrame([
                        ("Flight ID", input_query["flight_id"]), ("Carrier", carrier),
                        ("Origin", origin), ("Destination", dest), ("Flight date", str(flight_date)),
                        ("Scheduled departure (origin local)", f"{int(dep_hour):02d}:{dep_min:02d}"),
                        ("Scheduled arrival (destination local)", f"{int(arr_hour):02d}:{arr_min:02d}"),
                        ("Distance (km)", f"{distance_km:g}"),
                        ("Scheduled duration (min)", str(elapsed_time))
                    ], columns=["Flight input", "Submitted value"]), hide_index=True, width="stretch")
                with summary_weather:
                    st.dataframe(pd.DataFrame([
                        ("Temperature (°C)", f"{temp:g}"), ("Humidity (%)", f"{humidity:g}"),
                        ("Wind (km/h)", f"{wind_speed:g}"), ("Visibility (km)", f"{visibility:g}"),
                        ("Precipitation (mm)", "Unavailable" if precipitation is None else f"{precipitation:g}"),
                        ("Pressure (hPa)", "Unavailable" if pressure is None else f"{pressure:g}"), ("Weather condition", weather_cond)
                    ], columns=["Weather input", "Submitted value"]), hide_index=True, width="stretch")
                st.caption("This summary records submitted inputs; inclusion here does not mean every field is used by the selected trained model.")

                st.caption(f"Weather: {weather_source} | Predicted {res['predicted_at']}")
                with st.expander("Why this score? LightGBM feature contributions"):
                    try:
                        base, effects = predictor.explain(input_query)
                    except (ValueError, KeyError, TypeError, AttributeError):
                        st.warning("Feature contributions could not be verified for this input.")
                    else:
                        st.caption(f"TreeSHAP baseline {base:.3f} log-odds. Positive values raise the delay score and negative values lower it. Contributions describe this model, not causes or percentage points.")
                        ranked = sorted(effects.items(), key=lambda pair: abs(pair[1]), reverse=True)
                        st.write("Largest effects: " + ", ".join(f"{name.replace('_', ' ')} ({v:+.3f})" for name, v in ranked[:3]))
                        st.dataframe(pd.DataFrame(ranked, columns=["Model input", "Log-odds contribution"]), hide_index=True, width="stretch")

                # Export the prediction summary
                st.markdown("<br>", unsafe_allow_html=True)
                cert_txt = predictor.generate_audit_certificate(input_query, res)
                st.download_button(
                    label="📥 Download Flight Delay Prediction Summary (.txt)",
                    data=cert_txt,
                    file_name=f"Flight_Audit_{origin}_{carrier}_{dep_hour:02d}00.txt",
                    on_click="ignore", mime="text/plain"
                )

                # Compact Model Technical Metadata Box
                with st.expander("ℹ️ View Technical Inference Metadata"):
                    st.json({
                        "System Architecture": "Real BTS/NOAA weather-enhanced pipeline" if predictor.is_real_model else "Synthetic weather-enhanced demo pipeline",
                        "Preprocessing": "Fold-fitted imputation, SMOTENC and one-hot encoding" if predictor.is_real_model else "StandardScaler + OneHotEncoder",
                        "Sampling Technique": "SMOTENC inside training-fold pipeline only" if predictor.is_real_model else "Random oversampling on demo training data only",
                        "Loaded Model Architecture": res["model_name"],
                        "Input Airport": origin,
                        "Calculated Departure Hour": dep_hour,
                        "Raw Delay Probability": res["raw_delay_probability"]
                    })

# ==========================================
# TAB 2: WHAT-IF WEATHER SIMULATOR
# ==========================================
elif nav_option == "What-If Weather Simulator":
    st.subheader("What-if weather simulator")
    st.caption("Simulate weather changes to observe their effect on model predictions. These are simulated inputs, not forecasts.")
    
    if predictor is not None:
        if predictor.is_real_model:
            st.caption("Real-model weather features: temperature, humidity, wind speed and visibility. Precipitation is retained for rule-based indicators and does not change the real-model probability. Pressure and weather condition are also excluded from real-model inference.")
        else:
            st.caption("Synthetic demonstration model: precipitation, pressure and weather condition may affect its probability. Pressure and weather condition stay fixed in this scenario.")
        st.caption("Fixed hypothetical flight: AA; selected origin; destination LAX (ORD for LAX origin); 20 March 2024; departure 17:00, arrival 20:00; 1,500 km; 180 minutes. Baseline weather: 22 °C, humidity 65%, wind 15 km/h, visibility 10 km.")
        st.caption("Uncalibrated model outputs are not guaranteed real-world confidence. Rule-based warnings are separate from ML predictions and are not SHAP values or learned feature contributions.")
        sim_col1, sim_col2 = st.columns(2)
        with sim_col1:
            st.markdown("#### Weather simulation controls")
            sim_airport = st.selectbox("Simulated Origin Airport", list(predictor.supported_origins), index=list(predictor.supported_origins).index("ORD"))
            adverse = st.toggle("Adverse weather preset", help="Compare the fixed normal baseline with cold, humid, windy, low-visibility conditions.")
            sim_temp = st.slider("Simulated Temperature (°C)", *WEATHER_RANGES["temperature_c"], 2.0 if adverse else 22.0, step=0.5)
            sim_humidity = st.slider("Simulated Relative Humidity (%)", *WEATHER_RANGES["humidity_pct"], 95.0 if adverse else 65.0, step=1.0)
            sim_wind = st.slider("Simulated Wind Speed (km/h)", 0.0, 70.0, 55.0 if adverse else 15.0, step=1.0)
            sim_vis = st.slider("Simulated Visibility (km)", *WEATHER_RANGES["visibility_km"], 1.0 if adverse else 10.0, step=0.5)
            sim_prec = st.slider("Simulated Precipitation (mm)", 0.0, 20.0, 8.0 if adverse else 0.0, step=1.0,
                                 help="Rule-based warnings only for real models; not an ML predictor.")
        baseline = {
            "carrier": "AA", "origin_airport": sim_airport,
            "destination_airport": "LAX" if sim_airport != "LAX" else "ORD",
            "flight_date": "2024-03-20", "scheduled_dep_hour": 17, "scheduled_arr_hour": 20,
            "distance_km": 1500, "scheduled_elapsed_time_min": 180,
            "temperature_c": 22.0, "humidity_pct": 65.0, "wind_speed_kmh": 15.0,
            "visibility_km": 10.0, "precipitation_mm": 0.0,
            "pressure_hpa": 1013.2, "weather_condition": "Clear",
        }
        changes = {"temperature_c": sim_temp, "humidity_pct": sim_humidity,
                   "wind_speed_kmh": sim_wind, "visibility_km": sim_vis,
                   "precipitation_mm": sim_prec}
        try:
            comparison = predictor.simulate_weather(baseline, changes)
            with sim_col2:
                st.markdown("#### Simulated delay probability sensitivity curve")
                st.caption("Wind sweep: 0-70 km/h; all other inputs stay at their selected scenario values.")
                wind_range = np.linspace(0, 70, 15)
                probs = [predictor.predict_single({**baseline, **changes, "wind_speed_kmh": float(w)})["raw_delay_probability"] * 100 for w in wind_range]
                st.line_chart(pd.DataFrame({"Wind Speed (km/h)": wind_range, "Delay Probability (%)": probs}).set_index("Wind Speed (km/h)"), color="#EF4444")
            before, after = comparison["baseline"], comparison["scenario"]
            st.bar_chart(pd.DataFrame({"Scenario": ["Normal", "Modified"], "Delay score (%)": [100 * before["raw_delay_probability"], 100 * after["raw_delay_probability"]]}), x="Scenario", y="Delay score (%)", horizontal=True, height=155)
            st.caption("Only the weather changes. This comparison cannot establish causal effects.")
            st.metric("Baseline delay probability (uncalibrated)", f"{before['raw_delay_probability'] * 100:.6f}%")
            st.metric("Scenario delay probability (uncalibrated)", f"{after['raw_delay_probability'] * 100:.6f}%",
                      delta=(f"{comparison['delay_probability_change_pp']:+.4f} percentage points"
                             if comparison["delay_probability_change_pp"] else "+0.00 percentage points"), delta_color="inverse")
            st.success(f"Current Simulated Weather Delay Probability for {sim_airport}: **{after['raw_delay_probability'] * 100:.6f}%**")
            st.write(f"Classification: {before['prediction']} → {after['prediction']}. Decision threshold: {after['decision_threshold']:.2f}.")
            if comparison["classification_changed"]:
                st.info("The scenario crosses the model decision threshold and changes the classification.")
            st.markdown("#### Rule-based scenario warnings")
            for warning in after["risk_factors"] or ["No rule-based warning flags triggered."]:
                st.write(warning)
        except ValueError as err:
            st.error(f"Simulation input error: {err}")
    else:
        st.error("Saved model unavailable. Restore the supplied model artifacts and reload the application to use the simulator.")

# ==========================================
# TAB 3: EXISTING VS PROPOSED RESULTS
# ==========================================
elif nav_option == "\U0001f4ca Existing vs Proposed Results":
    from src.evaluation.comparison import load_comparison, comparison_figures, ResultsError, METRICS
    st.subheader("Corrected v2: flight-only versus weather-enhanced models")
    st.caption("Both LightGBM pipelines use the same flights from ATL, DFW, JFK, LAX, ORD and SFO. Thresholds differ. This comparison does not establish causation.")
    try:
        results = load_comparison()
    except ResultsError as err:
        st.error(f"Corrected results unavailable: {err}. Restore the matching saved experiment evidence. No historical or synthetic fallback is used.")
    else:
        manifest = results["manifest"]
        st.caption(f"Created {manifest['created_at_utc']} | 313,584 matched Q1 flights")
        st.caption(f"Experiment: {manifest['experiment_id']} | Protocol: {manifest['protocol_version']}")
        test = manifest["test"]
        st.caption(f"Test results: {test['start_date']} to {test['end_date']} | {test['rows']:,} flights shared by both models. Metrics and curves are verified against saved evidence.")
        st.markdown("#### Selected models: test metrics")
        st.dataframe(results["metrics"][["model", "system", "split"] + METRICS + ["threshold"]], hide_index=True, width="stretch")
        st.markdown("#### Validation selection diagnostics")
        st.caption("Model families and thresholds were chosen using validation F1, with validation Brier score as a family tie-break. Test results did not select the models; no refitting followed threshold selection.")
        st.dataframe(results["metrics"][["model", "system", "validation_f1", "validation_brier_score", "threshold"]], hide_index=True, width="stretch")
        st.caption(f"Validation period: {manifest['validation']['start_date']} to {manifest['validation']['end_date']} ({manifest['validation']['rows']:,} rows). Training period: {manifest['training']['start_date']} to {manifest['training']['end_date']} ({manifest['training']['rows']:,} eligible rows); no training metrics are shown.")
        baseline, weather = results["metrics"].set_index("system").loc[["flight_only", "flight_plus_weather"]].to_dict("records")
        improved = [name for name in ["accuracy", "precision", "f1", "roc_auc", "pr_auc", "specificity"] if weather[name] > baseline[name]]
        st.info("On this saved test cohort, adding weather improves " + ", ".join(improved) + f". Recall changes from {baseline['recall']:.4f} to {weather['recall']:.4f}; fewer actual delays are detected at these thresholds.")
        st.caption("These are descriptive results from a previously inspected historical test period, not independent external validation or a statistical-significance claim. Probabilities remain uncalibrated. Temporal separation depends on the declared label-availability assumption.")
        matrix, roc, pr = comparison_figures(results)
        st.markdown("#### Test confusion matrices at validation-selected thresholds")
        st.pyplot(matrix)
        st.caption(f"Each matrix totals {test['rows']:,} test flights. Rows are actual classes; columns are predicted classes.")
        left, right = st.columns(2)
        with left:
            st.pyplot(roc)
        with right:
            st.pyplot(pr)
        st.caption("ROC and precision-recall curves use continuous saved test probabilities from the two selected models in this experiment. PR-AUC in the table uses average precision.")
        with st.expander("Independent evaluation | April - June 2024"):
            from pathlib import Path
            from hashlib import sha256
            later = Path(ROOT_DIR) / "reports/results/external-q2-2024-frozen-v2-final/external_metrics.csv"
            if later.is_file() and sha256(later.read_bytes()).hexdigest() == "e12f7b1c508f84c62a7b6e3438bc9bc72320636932395c8dee648ec2583eb97d":
                st.caption("347,036 later flights. Frozen LightGBM thresholds, no refitting. Fewer false alarms with weather, but more missed delays.")
                st.dataframe(pd.read_csv(later), hide_index=True, width="stretch")
            else:
                st.warning("Later-period metrics missing or checksum changed.")

    with st.expander("Historical XGBoost study (separate archived experiment)"):
        st.caption("Archived study evidence only. Its metrics, thresholds and statistical conclusions are not combined with corrected v2 results.")
        if st.checkbox("Show archived XGBoost comparison"):
            historical_path = os.path.join(ROOT_DIR, "reports/results/real/flight_only_vs_weather.csv")
            try:
                historical = pd.read_csv(historical_path)
                selected = historical[(historical.model == "XGBoost") & historical.system.isin(["flight_only", "flight_plus_weather"])]
                st.dataframe(selected[["model", "system"] + METRICS + ["threshold"]], hide_index=True, width="stretch")
                st.caption("Historical test metrics; thresholds were selected on historical validation data. This section does not describe the active corrected LightGBM artifacts.")
            except (OSError, ValueError, KeyError):
                st.warning("Archived XGBoost comparison unavailable. Restore the historical report to view it.")

# ==========================================
# TAB 4: ACADEMIC METHODOLOGY
# ==========================================
elif nav_option == "Academic Methodology":
    st.subheader("Project methodology")
    st.markdown("""
    **Corrected LightGBM workflow**

    BTS schedules + NOAA observations -> time-aligned records -> chronological splits with label embargo -> training-only fitting -> validation selection -> frozen test and later evaluation.

    #### Key Methodological Controls:
    1. **Sources**: BTS January–March 2024 on-time flights and NOAA NCEI Global Hourly airport observations.
    2. **Point-in-time integration**: Match the latest complete same-station observation no later than scheduled departure minus 60 minutes; automated audit found zero future matches.
    3. **Shared cohort**: Both systems use the same 313,584 complete-weather matched flights and the same date-based train, validation, and final test dates.
    4. **Target leakage control**: `DepDelay >= 15` creates the target; actual departure delay and post-departure fields are excluded from predictors.
    5. **Leakage prevention**: Imputation, encoding, scaling and SMOTENC are fitted within training pipelines, independently inside chronological tuning folds. Validation and final test partitions are not resampled for evaluation.
    6. **Model selection**: Randomized search, threshold selection, and model selection use training/validation only; the final test is used once for reporting.
    7. **Application weather**: Manual, historical NOAA or hourly Open-Meteo forecast. Forecast inputs differ from the observations used for training.
    8. **Final fitting**: No refitting after validation selection. Scores are uncalibrated. No delay duration is predicted.
    """)

# ==========================================
# TAB 5: ABOUT PROJECT
# ==========================================
elif nav_option == "About Project":
    st.subheader("About the project")
    st.markdown("""
    - **Project Title**: Flight Delay Prediction Using Machine Learning & Weather Integration
    - **Academic Level**: B.Tech Major Project Thesis
    - **Core ML Stack**: Python 3.13, Scikit-Learn, XGBoost, LightGBM, Imbalanced-Learn, Streamlit
    - **Target Output**: Binary Flight Delay Classification (Operational delay >= 15 mins)
    - **Data status**: Public BTS flight records joined to NOAA historical observations for the saved real experiment. Use manual schedules or archived BTS schedules. Weather can be entered manually, matched to NOAA observations or forecast by Open-Meteo.
    - **Documentation**: See README.md, PROJECT_REPORT.md, PRESENTATION_CONTENT.md, and VIVA_QUESTIONS.md in the project folder.
    """)

# Footer
st.markdown('''
<div class="footer-text">
    Flight Delay Prediction System &nbsp;|&nbsp; Weather-aware machine learning &nbsp;|&nbsp; Academic project
</div>
''', unsafe_allow_html=True)

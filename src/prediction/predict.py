"""
Inference & Prediction Pipeline Module.
Loads the serialized model and matching preprocessing artifacts for manual-input predictions and audit reports.
"""

from datetime import datetime, UTC
import os
import io
import hashlib
import math
import json
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from src.feature_engineering.pipeline import add_temporal_features

SUPPORTED_ORIGINS = ('ATL', 'DFW', 'JFK', 'LAX', 'ORD', 'SFO')
WEATHER_RANGES = {
    'temperature_c': (-90.0, 60.0), 'humidity_pct': (0.0, 100.0),
    'wind_speed_kmh': (0.0, 400.0), 'visibility_km': (0.0, 100.0),
    'precipitation_mm': (0.0, math.inf), 'pressure_hpa': (0.0, math.inf),
}
WEATHER_FEATURES = ('temperature_c', 'humidity_pct', 'wind_speed_kmh', 'visibility_km')

class ModelCompatibilityError(ValueError):
    """The saved artifact does not support this prediction interface."""


class FlightDelayPredictor:
    def __init__(self, model_path=None, manifest_path=None):
        if model_path is None:
            from src.prediction.model_sources import CORRECTED_MODEL, CORRECTED_MANIFEST
            model_path, manifest_path = str(CORRECTED_MODEL), CORRECTED_MANIFEST
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Saved model artifact not found at {model_path}. Restore the selected saved artifact.")

        manifest = None
        if manifest_path is not None:
            try:
                manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
                expected_hash = manifest['artifact_sha256'][Path(model_path).name]
            except FileNotFoundError:
                raise FileNotFoundError(f"Model verification manifest not found: {manifest_path}") from None
            except (ValueError, KeyError, TypeError) as exc:
                raise ModelCompatibilityError('Invalid model verification manifest') from exc
            if hashlib.sha256(Path(model_path).read_bytes()).hexdigest() != expected_hash:
                raise ModelCompatibilityError('Model artifact integrity mismatch against experiment manifest')
            
        try:
            self.artifact = joblib.load(model_path)
        except (FileNotFoundError, ModuleNotFoundError):
            raise
        except (ImportError, AttributeError) as exc:
            raise ModelCompatibilityError("Saved model is incompatible with the installed runtime") from exc
        except Exception as exc:
            raise ValueError("Saved model artifact is unreadable or corrupt") from exc
        if not isinstance(self.artifact, dict):
            raise ModelCompatibilityError("Saved model artifact has an invalid format")
        if 'pipeline_payload' in self.artifact:
            payload = self.artifact['pipeline_payload']
            if (not isinstance(payload, bytes) or hashlib.sha256(payload).hexdigest()
                    != self.artifact.get('fitted_model_identity')):
                raise ModelCompatibilityError('Frozen model payload integrity mismatch')
            if 'threshold' not in self.artifact or not self.artifact.get('protocol_version'):
                raise ModelCompatibilityError('Frozen model lacks threshold/protocol provenance')
            try:
                self.artifact['pipeline'] = joblib.load(io.BytesIO(payload))
            except ModuleNotFoundError:
                raise
            except (ImportError, AttributeError) as exc:
                raise ModelCompatibilityError('Frozen model payload is incompatible with the installed runtime') from exc
            except Exception as exc:
                raise ValueError('Saved frozen model payload is unreadable or corrupt') from exc
        self.is_real_model = "pipeline" in self.artifact and "features_numeric" in self.artifact
        expected = (['pipeline', 'features_numeric', 'features_categorical', 'model_name']
                    if self.is_real_model else ['model', 'preprocessor', 'num_cols', 'cat_cols',
                        'airport_rates', 'carrier_rates', 'overall_mean_delay', 'best_model_name'])
        if any(key not in self.artifact for key in expected):
            raise ModelCompatibilityError("Saved model artifact has an incompatible schema")
        if manifest is not None:
            try:
                selected = manifest['selected_models']['flight_plus_weather']
                for key in ['model_family', 'threshold', 'fitted_model_identity']:
                    selected[key]
                manifest['experiment_id'], manifest['protocol_version']
            except (KeyError, TypeError) as exc:
                raise ModelCompatibilityError('Invalid model verification manifest selection metadata') from exc
            if (self.artifact.get('experiment_id') != manifest['experiment_id']
                    or self.artifact.get('protocol_version') != manifest['protocol_version']
                    or self.artifact.get('system') != 'flight_plus_weather'
                    or self.artifact.get('model_name') != selected['model_family']
                    or self.artifact.get('threshold') != selected['threshold']
                    or self.artifact.get('fitted_model_identity') != selected['fitted_model_identity']):
                raise ModelCompatibilityError('Artifact does not match the selected weather model metadata')
        self.threshold = float(self.artifact.get("threshold", self.artifact.get("decision_threshold", 0.5)))
        if not math.isfinite(self.threshold) or not 0 <= self.threshold <= 1:
            raise ValueError("Model artifact contains an invalid decision threshold")
        self.all_feature_names = self.artifact.get("all_feature_names", [])
        self.model_configuration = self.artifact.get('system', 'synthetic_demo')
        self.model_parameters = self.artifact.get('best_params', self.artifact.get('best_model_params', {}))
        self.experiment_id = self.artifact.get('experiment_id', 'historical')
        if self.is_real_model:
            self.model = self.artifact["pipeline"]
            self.num_cols = self.artifact["features_numeric"]
            self.cat_cols = self.artifact["features_categorical"]
            if (not hasattr(self.model, "predict_proba") or not self.num_cols or not self.cat_cols
                    or len(set(self.num_cols + self.cat_cols)) != len(self.num_cols + self.cat_cols)):
                raise ValueError("Model artifact has an invalid prediction feature schema")
            self.model_name = self.artifact["model_name"]
            self.model_version = self.artifact.get("version", "unknown")
            encoder = self.model.named_steps['encode_for_smote'].named_transformers_['cat'].named_steps['ordinal']
            self.category_options = {name: tuple(values) for name, values in zip(self.cat_cols, encoder.categories_)}
            self.supported_origins = SUPPORTED_ORIGINS
            self.airport_rates, self.carrier_rates, self.overall_mean = {}, {}, 0.0
            return
        self.model = self.artifact['model']
        self.preprocessor = self.artifact['preprocessor']
        self.num_cols = self.artifact['num_cols']
        self.cat_cols = self.artifact['cat_cols']
        self.airport_rates = self.artifact['airport_rates']
        self.carrier_rates = self.artifact['carrier_rates']
        self.overall_mean = self.artifact['overall_mean_delay']
        self.model_name = self.artifact['best_model_name']
        self.model_version = self.artifact.get('model_version', 'unknown')
        self.category_options = {}
        self.supported_origins = tuple(self.airport_rates)
        
    def validate_input(self, input_dict: dict) -> dict:
        """Return normalized input without changing the caller's data."""
        if not isinstance(input_dict, dict):
            raise ValueError("Prediction input must be a mapping of field names to values")
        input_dict = input_dict.copy()
        required = ['carrier', 'origin_airport', 'destination_airport', 'flight_date',
                    'scheduled_dep_hour', 'scheduled_arr_hour', 'distance_km',
                    'scheduled_elapsed_time_min']
        missing = [name for name in required if name not in input_dict]
        if missing:
            raise ValueError(f"Missing required prediction fields: {', '.join(missing)}")
        for field in ("carrier", "origin_airport", "destination_airport", "flight_date"):
            if not pd.api.types.is_scalar(input_dict[field]) or pd.isna(input_dict[field]) or not str(input_dict[field]).strip():
                raise ValueError(f"{field} must not be empty")
        for field in ('carrier', 'origin_airport', 'destination_airport'):
            if not isinstance(input_dict[field], str):
                raise ValueError(f'{field} must be a nonempty airport or carrier code')
            input_dict[field] = input_dict[field].strip().upper()
        if self.is_real_model:
            if input_dict['origin_airport'] not in SUPPORTED_ORIGINS:
                raise ValueError('Unsupported origin_airport: real models were evaluated only for ' + ', '.join(SUPPORTED_ORIGINS))
            for field in ('carrier', 'destination_airport'):
                if input_dict[field] not in self.category_options[field]:
                    raise ValueError(f'Unsupported {field}: choose a value represented in the loaded model training categories')
        if input_dict["origin_airport"] == input_dict["destination_airport"]:
            raise ValueError("Origin and destination airports must differ")
        if isinstance(input_dict['flight_date'], (bool, int, float, np.number)):
            raise ValueError('flight_date must be a valid calendar date')
        parsed_date = pd.to_datetime(input_dict["flight_date"], errors="coerce")
        if pd.isna(parsed_date):
            raise ValueError("flight_date must be a valid date")
        if parsed_date.tzinfo is not None or parsed_date != parsed_date.normalize():
            raise ValueError('flight_date must be a local calendar date without a time or timezone')
        input_dict['flight_date'] = parsed_date.date().isoformat()
        for field in ('scheduled_dep_hour', 'scheduled_arr_hour'):
            try:
                if isinstance(input_dict[field], (bool, np.bool_)):
                    raise ValueError()
                value = float(input_dict[field])
            except (TypeError, ValueError):
                raise ValueError(f"{field} must be an integer from 0 to 23") from None
            if not math.isfinite(value) or not value.is_integer() or not 0 <= int(value) <= 23:
                raise ValueError(f"{field} must be between 0 and 23")
            input_dict[field] = int(value)
        for field in ("departure_minute", "arrival_minute"):
            if field in input_dict:
                minute = input_dict[field]
                if isinstance(minute, bool) or not isinstance(minute, (int, np.integer)) or not 0 <= minute < 60:
                    raise ValueError(f"{field} must be an integer from 0 to 59")
                input_dict[field] = int(minute)
        try:
            if any(isinstance(input_dict[field], (bool, np.bool_)) for field in ('distance_km', 'scheduled_elapsed_time_min')):
                raise ValueError()
            distance, duration = float(input_dict['distance_km']), float(input_dict['scheduled_elapsed_time_min'])
        except (TypeError, ValueError):
            raise ValueError("Distance and scheduled duration must be finite positive numbers") from None
        if not math.isfinite(distance) or not math.isfinite(duration) or distance <= 0 or duration <= 0:
            raise ValueError("Distance and scheduled duration must be positive")
        input_dict['distance_km'] = distance
        input_dict['scheduled_elapsed_time_min'] = duration
        for field, (minimum, maximum) in WEATHER_RANGES.items():
            if field not in input_dict:
                continue
            try:
                if isinstance(input_dict[field], (bool, np.bool_)):
                    raise ValueError()
                value = float(input_dict[field])
            except (TypeError, ValueError):
                raise ValueError(f"{field} must be a finite number in [{minimum}, {maximum}]") from None
            if not math.isfinite(value) or not minimum <= value <= maximum:
                raise ValueError(f"{field} must be a finite number in [{minimum}, {maximum}]")
            input_dict[field] = value
        if self.is_real_model:
            absent = [field for field in WEATHER_FEATURES if field in self.num_cols and field not in input_dict]
            if absent:
                raise ValueError('Real model requires manually supplied weather fields: ' + ', '.join(absent))
        return input_dict

    def predict_single(self, input_dict: dict) -> dict:
        """Predict with validated inputs; warnings are independent handwritten rules."""
        input_dict = self.validate_input(input_dict)
        df_input = pd.DataFrame([input_dict])
        
        # Add temporal features
        df_proc = add_temporal_features(df_input)
        
        if self.is_real_model:
            X_raw = df_proc[self.num_cols + self.cat_cols]
            probabilities = self.model.predict_proba(X_raw)[0]
        else:
            # Map historical delay rates safely for the archived demo model.
            df_proc['origin_delay_rate'] = df_proc['origin_airport'].map(self.airport_rates).fillna(self.overall_mean)
            df_proc['carrier_delay_rate'] = df_proc['carrier'].map(self.carrier_rates).fillna(self.overall_mean)
            X_raw = df_proc[self.num_cols + self.cat_cols]
            X_trans = self.preprocessor.transform(X_raw)
            probabilities = self.model.predict_proba(X_trans)[0]
        
        delay_prob = float(probabilities[1])
        ontime_prob = float(probabilities[0])
        if (not np.isfinite([delay_prob, ontime_prob]).all()
                or not 0 <= delay_prob <= 1 or not 0 <= ontime_prob <= 1
                or not math.isclose(delay_prob + ontime_prob, 1.0, abs_tol=1e-6)):
            raise ValueError("Model returned invalid class probabilities")
        pred_class = int(delay_prob >= self.threshold)
        
        status = "DELAYED" if pred_class == 1 else "ON TIME"
        confidence = delay_prob if pred_class == 1 else ontime_prob
        
        # High-risk weather warning flags
        risk_factors = []
        if input_dict.get('visibility_km', 10) < 3.0:
            risk_factors.append("Low Visibility (<3km)")
        if input_dict.get('wind_speed_kmh', 0) > 30.0:
            risk_factors.append("High Wind Speed (>30km/h)")
        if input_dict.get('precipitation_mm', 0) > 2.0:
            risk_factors.append("Active Precipitation (>2mm)")
        if input_dict.get('weather_condition') in ["Thunderstorm", "Snow", "Heavy Rain", "Foggy"]:
            risk_factors.append(f"Severe Weather Condition ({input_dict.get('weather_condition', 'Unavailable')})")
        if input_dict.get('scheduled_dep_hour') in [16, 17, 18, 19, 20]:
            risk_factors.append("Peak Evening Congestion Window")
            
        # Hand-written indicators only; not model feature contributions.
        feature_impacts = {
            "Visibility Impact": round(max(0.0, (5.0 - input_dict.get('visibility_km', 9.0)) * 8.5), 1),
            "Wind Speed Impact": round(max(0.0, (input_dict.get('wind_speed_kmh', 15.0) - 15.0) * 1.2), 1),
            "Precipitation Impact": round(min(35.0, input_dict.get('precipitation_mm', 0.0) * 6.0), 1),
            "Departure Hour Congestion": round(18.0 if input_dict.get('scheduled_dep_hour') in [16, 17, 18, 19, 20] else 4.0, 1)
        }
        if not self.is_real_model:
            feature_impacts["Origin Airport Historical Rate"] = round(
                self.airport_rates.get(input_dict.get('origin_airport'), self.overall_mean) * 100, 1)
            
        return {
            "prediction": status,
            "pred_class": pred_class,
            "raw_delay_probability": delay_prob,
            "delay_probability": round(delay_prob, 4),
            "ontime_probability": round(ontime_prob, 4),
            "confidence_pct": round(confidence * 100, 2),
            "probability_interpretation": "uncalibrated class probability; not a calibrated confidence score",
            "model_name": self.model_name,
            "decision_threshold": self.threshold,
            "risk_factors": risk_factors,
            "feature_impacts": feature_impacts
        }

    def explain(self, inputs):
        """Group native LightGBM TreeSHAP values by original field in log-odds."""
        if self.model_name != "LightGBM":
            raise ValueError("Explanations require the frozen LightGBM pipeline.")
        row = add_temporal_features(pd.DataFrame([self.validate_input(inputs)]))
        x = row[self.num_cols + self.cat_cols]
        transform = self.model[:-1]
        matrix = transform.transform(x)
        values = self.model[-1].booster_.predict(matrix, pred_contrib=True)
        values = np.asarray(values.toarray() if hasattr(values, "toarray") else values)[0]
        scores = dict.fromkeys(self.num_cols + self.cat_cols, 0.0)
        for name, value in zip(transform.get_feature_names_out(), values[:-1], strict=True):
            raw = name.split("__", 1)[1]
            field = raw if raw in scores else raw.rsplit("_", 1)[0]
            scores[field] += float(value)
        base = float(values[-1])
        prob = 1 / (1 + np.exp(-base - sum(scores.values())))
        if not math.isclose(prob, self.model.predict_proba(x)[0, 1], abs_tol=1e-7):
            raise ValueError("Contribution check failed")
        return base, scores

    def simulate_weather(self, baseline: dict, changes: dict) -> dict:
        """Compare hypothetical weather using the same validation and inference path."""
        allowed = set(WEATHER_RANGES) | {'weather_condition'}
        if not isinstance(changes, dict) or set(changes) - allowed:
            raise ValueError('Weather simulation accepts only weather changes')
        before = self.predict_single(baseline)
        after = self.predict_single({**baseline, **changes})
        return {'baseline': before, 'scenario': after,
                'delay_probability_change_pp': round(100 * (after['raw_delay_probability'] - before['raw_delay_probability']), 4),
                'classification_changed': before['pred_class'] != after['pred_class']}

    def generate_audit_certificate(self, input_dict: dict, res: dict) -> str:
        """
        Generates a clean text audit report certificate for download.
        """
        raw = res.get("raw_delay_probability", res["delay_probability"])
        cert = f"""======================================================================
         FLIGHT DELAY PREDICTION SUMMARY
======================================================================
Flight ID         : {input_dict.get('flight_id', 'FL-QUERY')}
Carrier           : {input_dict.get('carrier')}
Origin Airport    : {input_dict.get('origin_airport')}
Destination       : {input_dict.get('destination_airport')}
Flight Date       : {input_dict.get('flight_date')}
Scheduled Dep Time: {input_dict.get('scheduled_dep_hour')}:{input_dict.get('departure_minute', 0):02d}
Scheduled arrival : {input_dict.get('scheduled_arr_hour')}:{input_dict.get('arrival_minute', 0):02d} destination local
Duration (min)    : {input_dict.get('scheduled_elapsed_time_min')}
Distance (km)     : {input_dict.get('distance_km')}
Weather source    : {input_dict.get('weather_source', 'Manual entry')}
Humidity (%)      : {input_dict.get('humidity_pct')}
Pressure (hPa)    : {input_dict.get('pressure_hpa', 'Unavailable')}

----------------------------------------------------------------------
SURFACE WEATHER CONDITIONS
----------------------------------------------------------------------
Condition         : {input_dict.get('weather_condition', 'Unavailable')}
Temperature       : {input_dict.get('temperature_c')} °C
Wind Speed        : {input_dict.get('wind_speed_kmh')} km/h
Visibility        : {input_dict.get('visibility_km')} km
Precipitation     : {input_dict.get('precipitation_mm', 'Unavailable')} mm

----------------------------------------------------------------------
MODEL INFERENCE RESULT
----------------------------------------------------------------------
PREDICTION STATUS : {res['prediction']}
PREDICTED CLASS PROBABILITY (UNCALIBRATED): {res['confidence_pct']}%
DELAY PROBABILITY : {raw * 100:.6f}%
ON-TIME PROBABILITY: {(1-raw) * 100:.6f}%
DECISION THRESHOLD: {res['decision_threshold'] * 100:.1f}%
LOADED MODEL      : {res['model_name']}
Version           : {self.model_version} / {self.experiment_id}
Prediction UTC    : {res.get('predicted_at', datetime.now(UTC).isoformat(timespec='seconds'))}
Uncalibrated scores. Threshold applies to departure delays of 15+ minutes.
No exact delay duration is estimated. Context-only weather for corrected model:
precipitation, pressure and condition.

RULE-BASED WARNING FLAGS:
{chr(10).join([' - ' + r for r in res['risk_factors']]) if res['risk_factors'] else ' - None triggered for available inputs'}
======================================================================
Generated by the academic flight-delay prediction demo | Not an operational airline record
"""
        return cert

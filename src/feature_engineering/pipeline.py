"""Pre-departure feature engineering and strictly prior-only target rates."""
import pandas as pd


def chronological_split(df: pd.DataFrame, train_fraction=.70, validation_fraction=.15):
    """Split on distinct calendar dates, keeping every date in one partition."""
    dates = pd.Index(pd.to_datetime(df["flight_date"]).dt.normalize().unique()).sort_values()
    if len(dates) < 3:
        raise ValueError("At least three distinct flight dates are required")
    train_end = max(1, int(len(dates) * train_fraction))
    validation_end = max(train_end + 1, int(len(dates) * (train_fraction + validation_fraction)))
    validation_end = min(validation_end, len(dates) - 1)
    cut1, cut2 = dates[train_end], dates[validation_end]
    day = pd.to_datetime(df["flight_date"]).dt.normalize()
    return (df.loc[day < cut1].copy(), df.loc[(day >= cut1) & (day < cut2)].copy(),
            df.loc[day >= cut2].copy(), {"train_end_exclusive": str(cut1.date()),
            "validation_end_exclusive": str(cut2.date()), "test_start": str(cut2.date())})


def chronological_train_test_split(df: pd.DataFrame, test_fraction=.2):
    dates = pd.Index(pd.to_datetime(df["flight_date"]).dt.normalize().unique()).sort_values()
    if len(dates) < 2:
        raise ValueError("At least two distinct flight dates are required")
    cut = max(1, min(len(dates) - 1, int(len(dates) * (1 - test_fraction))))
    boundary = dates[cut]
    day = pd.to_datetime(df["flight_date"]).dt.normalize()
    return (df.loc[day < boundary].copy(), df.loc[day >= boundary].copy(),
            {"train_end_inclusive": str(dates[cut - 1].date()), "test_start": str(boundary.date())})


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    date = pd.to_datetime(out["flight_date"])
    out["month"] = date.dt.month
    out["day"] = date.dt.day
    out["day_of_week"] = date.dt.dayofweek
    out["is_weekend"] = date.dt.dayofweek.isin([5, 6]).astype(int)
    out["season"] = ((date.dt.month % 12) // 3 + 1).astype(int)
    out["is_peak_hour"] = out["scheduled_dep_hour"].isin([7, 8, 9, 16, 17, 18, 19]).astype(int)
    return out


def compute_historical_rates(train_df: pd.DataFrame, eval_df: pd.DataFrame = None):
    """Build date-level expanding rates using outcomes from strictly earlier dates.

    All flights on a date receive rates from dates before that date. Evaluation
    dates can use outcomes in train_df plus earlier evaluation dates. A row's
    target, and same-day targets, can never affect its own features.
    """
    def attach(frame, history):
        frame = frame.copy()
        frame = frame.drop(columns=["origin_delay_rate", "carrier_delay_rate"], errors="ignore")
        frame["_date"] = pd.to_datetime(frame["flight_date"]).dt.normalize()
        history = history.copy()
        history = history.drop(columns=["origin_delay_rate", "carrier_delay_rate"], errors="ignore")
        history["_date"] = pd.to_datetime(history["flight_date"]).dt.normalize()
        contributors = pd.concat([history, frame], ignore_index=True, sort=False)
        global_daily = contributors.groupby("_date")["is_delayed"].agg(["sum", "count"]).sort_index()
        global_prior = (global_daily["sum"].cumsum().shift(fill_value=0) /
                        global_daily["count"].cumsum().shift(fill_value=0).replace(0, float("nan")))
        frame["_prior_global"] = frame["_date"].map(global_prior).fillna(0.0)
        for key, col in (("origin_airport", "origin_delay_rate"), ("carrier", "carrier_delay_rate")):
            grouped = contributors.groupby(["_date", key])["is_delayed"].agg(["sum", "count"]).sort_index()
            grouped["prior_sum"] = grouped.groupby(level=key)["sum"].cumsum() - grouped["sum"]
            grouped["prior_count"] = grouped.groupby(level=key)["count"].cumsum() - grouped["count"]
            rates = (grouped["prior_sum"] / grouped["prior_count"].replace(0, float("nan"))).rename(col).reset_index()
            frame = frame.merge(rates, on=["_date", key], how="left", sort=False)
            frame[col] = frame[col].fillna(frame["_prior_global"])
        return frame.sort_index().drop(columns=["_date", "_prior_global"], errors="ignore")

    train_out = attach(train_df, train_df.iloc[0:0])
    overall = float(train_df["is_delayed"].mean()) if len(train_df) else 0.0
    airport_rates = train_df.groupby("origin_airport")["is_delayed"].mean().to_dict()
    carrier_rates = train_df.groupby("carrier")["is_delayed"].mean().to_dict()
    if eval_df is None:
        return train_out, (airport_rates, carrier_rates, overall)
    eval_out = attach(eval_df, train_df)
    return train_out, eval_out, (airport_rates, carrier_rates, overall)


def get_feature_columns(include_weather=True):
    numeric = ["scheduled_dep_hour", "scheduled_arr_hour", "distance_km",
               "scheduled_elapsed_time_min", "month", "day", "day_of_week",
               "is_weekend", "season", "is_peak_hour", "origin_delay_rate", "carrier_delay_rate"]
    categorical = ["carrier", "origin_airport", "destination_airport"]
    if include_weather:
        numeric += ["temperature_c", "humidity_pct", "wind_speed_kmh", "visibility_km",
                    "precipitation_mm", "pressure_hpa"]
        categorical += ["weather_condition"]
    return numeric, categorical

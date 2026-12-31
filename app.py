import datetime
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Bike Count (cnt) Predictor", page_icon="🚲", layout="centered")

DEFAULT_FEATURES = [
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "day",
    "dayofyear",
    "cnt_lag_1",
    "cnt_lag_2",
    "cnt_lag_3",
    "cnt_lag_24",
    "cnt_lag_48",
    "cnt_lag_168",
    "cnt_roll_mean_24",
    "cnt_roll_mean_168",
]

DEFAULT_LAG_VALUES = {
    "cnt_lag_1": 90.0,
    "cnt_lag_2": 89.0,
    "cnt_lag_3": 119.0,
    "cnt_lag_24": 36.0,
    "cnt_lag_48": 54.0,
    "cnt_lag_168": 22.0,
}

SEASON_LABELS = {1: "1 — Winter", 2: "2 — Spring", 3: "3 — Summer", 4: "4 — Fall"}
WEATHER_LABELS = {
    1: "1 — Clear / Partly Cloudy",
    2: "2 — Mist / Cloudy",
    3: "3 — Light Rain / Snow",
    4: "4 — Heavy Rain / Snow / Fog",
}
WEEKDAY_NAMES = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]

DAY_TYPE_MAP = {
    "Working day": (0, 1),        # (holiday, workingday)
    "Holiday": (1, 0),
    "Weekend / Day off": (0, 0),
}

KNOWN_BASE_FIELDS = {
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "day",
    "dayofyear",
    "cnt_roll_mean_24",
    "cnt_roll_mean_168",
}


@st.cache_resource
def load_model_from_path(path_str: str, mtime: float):
    # mtime refreshes the cache automatically when model.pkl is overwritten
    with open(path_str, "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_model_from_bytes(model_bytes: bytes):
    return pickle.loads(model_bytes)


st.title("Bike Count (`cnt`) Predictor")
st.caption("Loads your saved pickle model and predicts hourly ridership from the values you enter.")

with st.sidebar:
    st.header("Model File")
    uploaded_pkl = st.file_uploader("Upload `.pkl` file (optional)", type=["pkl", "pickle"])
    model_path = st.text_input("Local model path", value="model.pkl")

try:
    if uploaded_pkl is not None:
        model = load_model_from_bytes(uploaded_pkl.getvalue())
        loaded_label = f"Uploaded: `{uploaded_pkl.name}`"
    else:
        pkl_path = Path(model_path)
        if not pkl_path.exists():
            st.error(
                f"Could not find `{model_path}`. Run `model.ipynb` to save it "
                "or upload the `.pkl` file in the sidebar."
            )
            st.stop()
        model = load_model_from_path(str(pkl_path), pkl_path.stat().st_mtime)
        loaded_label = f"Loaded: `{pkl_path}`"
except Exception as exc:
    st.error(f"Failed to load pickle model: {exc}")
    st.stop()

feature_cols = list(getattr(model, "feature_names_in_", DEFAULT_FEATURES))

if "cnt_lag_-1" in feature_cols:
    st.warning(
        "Your loaded `model.pkl` still expects `cnt_lag_-1`. Re-run `model.ipynb` "
        "with `lags = [1, 2, 3, 24, 48, 168]` and re-save `model.pkl`."
    )

lag_cols = [c for c in feature_cols if c.startswith("cnt_lag_") and c != "cnt_lag_-1"]
if "cnt_lag_1" not in lag_cols:
    lag_cols = ["cnt_lag_1"] + lag_cols

extra_cols = [
    c for c in feature_cols
    if c not in KNOWN_BASE_FIELDS and not c.startswith("cnt_lag_")
]

st.success(f"{loaded_label}  |  Type: `{type(model).__name__}`  |  Features: **{len(feature_cols)}**")

with st.form("prediction_form"):
    st.subheader("Date & Calendar")
    c1, c2, c3 = st.columns(3)
    sel_date = c1.date_input(
        "Date",
        value=datetime.date(2012, 12, 31),
        min_value=datetime.date(2011, 1, 1),
        max_value=datetime.date(2030, 12, 31),
    )
    hr = c2.slider("Hour (`hr`)", 0, 23, 22)
    season = c3.selectbox(
        "Season",
        options=[1, 2, 3, 4],
        index=0,
        format_func=lambda v: SEASON_LABELS[v],
    )

    # Derived automatically from date
    yr = 0 if sel_date.year <= 2011 else 1
    mnth = sel_date.month
    day = sel_date.day
    dayofyear = sel_date.timetuple().tm_yday
    weekday = (sel_date.weekday() + 1) % 7  # UCI dataset uses 0=Sunday .. 6=Saturday
    st.caption(
        f"Auto-calculated from date → `yr={yr}`, `mnth={mnth}`, `day={day}`, "
        f"`dayofyear={dayofyear}`, `weekday={weekday}` ({WEEKDAY_NAMES[weekday]})"
    )

    c4, c5 = st.columns(2)
    day_type = c4.selectbox(
        "Day type (Holiday / Working day)",
        options=list(DAY_TYPE_MAP.keys()),
        index=0,
    )
    holiday, workingday = DAY_TYPE_MAP[day_type]
    weathersit = c5.selectbox(
        "Weather situation",
        options=[1, 2, 3, 4],
        index=0,
        format_func=lambda v: WEATHER_LABELS[v],
    )

    st.subheader("Weather (Normalized 0–1)")
    w1, w2, w3, w4 = st.columns(4)
    temp = w1.slider("`temp`", 0.0, 1.0, 0.26, 0.01)
    atemp = w2.slider("`atemp`", 0.0, 1.0, 0.2727, 0.01)
    hum = w3.slider("`hum`", 0.0, 1.0, 0.56, 0.01)
    windspeed = w4.slider("`windspeed`", 0.0, 1.0, 0.1343, 0.01)

    lag_values = {}
    st.subheader("Lag Counts (`cnt`)")
    l_cols = st.columns(min(3, len(lag_cols)))
    for idx, col_name in enumerate(lag_cols):
        lag_values[col_name] = l_cols[idx % len(l_cols)].number_input(
            col_name,
            min_value=0.0,
            value=float(DEFAULT_LAG_VALUES.get(col_name, 0.0)),
            step=1.0,
        )

    roll_values = {}
    if "cnt_roll_mean_24" in feature_cols or "cnt_roll_mean_168" in feature_cols:
        st.subheader("Rolling Averages")
        r1, r2 = st.columns(2)
        if "cnt_roll_mean_24" in feature_cols:
            roll_values["cnt_roll_mean_24"] = r1.number_input(
                "`cnt_roll_mean_24`", min_value=0.0, value=112.67, step=1.0
            )
        if "cnt_roll_mean_168" in feature_cols:
            roll_values["cnt_roll_mean_168"] = r2.number_input(
                "`cnt_roll_mean_168`", min_value=0.0, value=74.19, step=1.0
            )

    extra_values = {}
    if extra_cols:
        st.subheader("Additional Model Features")
        e_cols = st.columns(min(3, len(extra_cols)))
        for idx, col_name in enumerate(extra_cols):
            extra_values[col_name] = e_cols[idx % len(e_cols)].number_input(
                col_name, value=0.0, step=1.0
            )

    submitted = st.form_submit_button("Predict cnt", type="primary", width="stretch")

if submitted:
    row = {
        "season": season,
        "yr": yr,
        "mnth": mnth,
        "hr": hr,
        "holiday": holiday,
        "weekday": weekday,
        "workingday": workingday,
        "weathersit": weathersit,
        "temp": temp,
        "atemp": atemp,
        "hum": hum,
        "windspeed": windspeed,
        "day": day,
        "dayofyear": dayofyear,
        **lag_values,
        **roll_values,
        **extra_values,
    }
    if "cnt_lag_-1" in feature_cols:
        st.error("Re-save `model.pkl` with `cnt_lag_1` instead of `cnt_lag_-1` before predicting.")
        st.stop()

    input_df = pd.DataFrame([[row[c] for c in feature_cols]], columns=feature_cols)
    pred = float(np.clip(model.predict(input_df)[0], 0, None))

    st.divider()
    m1, m2 = st.columns(2)
    m1.metric("Predicted `cnt` (rounded)", f"{pred:.0f}")
    m2.metric("Exact model output", f"{pred:.2f}")

    with st.expander("View feature row sent to model"):
        st.dataframe(input_df, width="stretch", hide_index=True)
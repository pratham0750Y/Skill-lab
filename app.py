import datetime
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Bike Count Predictor", layout="centered")

features=[
    "season", "holiday", "workingday", "weathersit",
    "temp", "atemp", "hum", "windspeed", "hum_was_missing",
    "year", "month", "day", "hour", "day_of_week",
    "is_weekend", "is_peak_hour", "day_period",
    "hour_sin", "hour_cos", "month_sin", "month_cos", "dow_sin", "dow_cos",
    "is_bad_weather", "lag_1", "lag_24", "lag_168",
    "roll_mean_3", "roll_mean_24", "roll_mean_168", "roll_std_24", "trend_1h"
]

seasons={1:"Winter", 2:"Spring", 3:"Summer", 4:"Fall"}
weather_map={
    1:"Clear / Partly Cloudy",
    2:"Mist / Cloudy",
    3:"Light Rain / Snow",
    4:"Heavy Rain / Snow / Fog"
}
day_types={"Working day":(0, 1), "Holiday":(1, 0), "Weekend / Day off":(0, 0)}

def get_day_period(hr):
    if 5<=hr<=11:
        return 1
    if 12<=hr<=16:
        return 2
    if 17<=hr<=20:
        return 3
    return 0

@st.cache_resource
def load_model(path,_):
    with open(path, "rb") as f:
        return pickle.load(f)

@st.cache_resource
def load_uploaded(data):
    return pickle.loads(data)

@st.cache_data
def load_csv(csv_path,_):
    return pd.read_csv(csv_path)

def get_hour_defaults(df, hr):
    sub=df[df["hour"]==hr]
    if sub.empty:
        sub=df
    num_means=sub.mean(numeric_only=True)
    d={k:float(v) for k, v in num_means.items()}
    for col in ["season", "weathersit", "holiday", "workingday"]:
        d[col]=int(sub[col].mode().iloc[0])
    return d

st.title("Bike Count Predictor")


with st.sidebar:
    st.header("Files")
    uploaded=st.file_uploader("Upload model.pkl (optional)", type=["pkl", "pickle"])
    model_path=st.text_input("Local model path", value="model.pkl")
    csv_path=st.text_input("Defaults CSV path", value="bike_features.csv")

try:
    if uploaded is not None:
        model=load_uploaded(uploaded.getvalue())
    else:
        p=Path(model_path)
        if not p.exists():
            st.error(f"Can't find {model_path}. Run model_2.ipynb first or upload it here.")
            st.stop()
        model=load_model(str(p), p.stat().st_mtime)
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

try:
    cp=Path(csv_path)
    if not cp.exists():
        st.error(f"Can't find {csv_path}. Place it next to app.py or update the path in the sidebar.")
        st.stop()
    df_csv=load_csv(str(cp), cp.stat().st_mtime)
except Exception as e:
    st.error(f"Error loading CSV: {e}")
    st.stop()

model_cols=list(getattr(model, "feature_names_in_", features))

st.subheader("Date & Time")
t1, t2=st.columns(2)
d=t1.date_input("Date", value=datetime.date(2012, 12, 31),
                min_value=datetime.date(2011, 1, 1),
                max_value=datetime.date(2030, 12, 31))
hour=t2.slider("Hour (updates defaults below)", 0, 23, 8)

defaults=get_hour_defaults(df_csv, hour)
pair=(defaults["holiday"], defaults["workingday"])
day_type_keys=list(day_types.keys())
default_day_idx=list(day_types.values()).index(pair) if pair in day_types.values() else 0

with st.form("predict_form"):
    st.subheader("Calendar & Weather")
    c1, c2, c3=st.columns(3)
    season=c1.selectbox("Season", [1, 2, 3, 4], index=defaults["season"]-1,
                        format_func=lambda x:seasons[x], key=f"season_{hour}")
    day_type=c2.selectbox("Day type", day_type_keys, index=default_day_idx, key=f"daytype_{hour}")
    holiday, workingday=day_types[day_type]
    weathersit=c3.selectbox("Weather", [1, 2, 3, 4], index=defaults["weathersit"]-1,
                            format_func=lambda x:weather_map[x], key=f"weathersit_{hour}")

    year=d.year
    month=d.month
    day=d.day
    dow=d.weekday()
    is_weekend=1 if dow>=5 else 0
    is_peak=1 if (hour in {7, 8, 9, 17, 18, 19} and workingday==1) else 0
    day_period=get_day_period(hour)
    bad_weather=1 if weathersit in {3, 4} else 0

    w1, w2, w3, w4=st.columns(4)
    temp=w1.slider("temp", 0.0, 1.0, round(defaults["temp"], 2), 0.01, key=f"temp_{hour}")
    atemp=w2.slider("atemp", 0.0, 1.0, round(defaults["atemp"], 2), 0.01, key=f"atemp_{hour}")
    hum=w3.slider("hum", 0.08, 1.0, round(defaults["hum"], 2), 0.01, key=f"hum_{hour}")
    windspeed=w4.slider("windspeed", 0.0, 1.0, round(defaults["windspeed"], 2), 0.01, key=f"wind_{hour}")

    st.subheader(f"Typical Counts for Hour {hour}:00")
    l1, l2, l3, l4=st.columns(4)
    lag_1=l1.number_input("lag_1 (1h ago)", min_value=0.0, value=round(defaults["lag_1"], 1), step=1.0, key=f"lag1_{hour}")
    lag_24=l2.number_input("lag_24 (1d ago)", min_value=0.0, value=round(defaults["lag_24"], 1), step=1.0, key=f"lag24_{hour}")
    lag_168=l3.number_input("lag_168 (1w ago)", min_value=0.0, value=round(defaults["lag_168"], 1), step=1.0, key=f"lag168_{hour}")
    trend_1h=l4.number_input("trend_1h", value=round(defaults["trend_1h"], 1), step=1.0, key=f"trend_{hour}")

    r1, r2, r3, r4=st.columns(4)
    roll_mean_3=r1.number_input("roll_mean_3", min_value=0.0, value=round(defaults["roll_mean_3"], 1), step=1.0, key=f"rm3_{hour}")
    roll_mean_24=r2.number_input("roll_mean_24", min_value=0.0, value=round(defaults["roll_mean_24"], 1), step=1.0, key=f"rm24_{hour}")
    roll_mean_168=r3.number_input("roll_mean_168", min_value=0.0, value=round(defaults["roll_mean_168"], 1), step=1.0, key=f"rm168_{hour}")
    roll_std_24=r4.number_input("roll_std_24", min_value=0.0, value=round(defaults["roll_std_24"], 1), step=1.0, key=f"rs24_{hour}")

    submitted=st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    row={
        "season":season,
        "holiday":holiday,
        "workingday":workingday,
        "weathersit":weathersit,
        "temp":temp,
        "atemp":atemp,
        "hum":hum,
        "windspeed":windspeed,
        "hum_was_missing":0,
        "year":year,
        "month":month,
        "day":day,
        "hour":hour,
        "day_of_week":dow,
        "is_weekend":is_weekend,
        "is_peak_hour":is_peak,
        "day_period":day_period,
        "hour_sin":float(np.sin(2*np.pi*hour/24)),
        "hour_cos":float(np.cos(2*np.pi*hour/24)),
        "month_sin":float(np.sin(2*np.pi*(month-1)/12)),
        "month_cos":float(np.cos(2*np.pi*(month-1)/12)),
        "dow_sin":float(np.sin(2*np.pi*dow/7)),
        "dow_cos":float(np.cos(2*np.pi*dow/7)),
        "is_bad_weather":bad_weather,
        "lag_1":lag_1,
        "lag_24":lag_24,
        "lag_168":lag_168,
        "roll_mean_3":roll_mean_3,
        "roll_mean_24":roll_mean_24,
        "roll_mean_168":roll_mean_168,
        "roll_std_24":roll_std_24,
        "trend_1h":trend_1h
    }

    missing=[c for c in model_cols if c not in row]
    if missing:
        st.error(f"Model is missing features: {', '.join(missing)}")
        st.stop()

    inp=pd.DataFrame([[row[c] for c in model_cols]], columns=model_cols)
    pred=float(np.clip(model.predict(inp)[0], 0, None))

    st.metric("Predicted cnt", f"{round(pred)}")
    st.caption(f"Exact: {pred:.2f}")

    with st.expander("Input row"):
        st.dataframe(inp, hide_index=True, use_container_width=True)
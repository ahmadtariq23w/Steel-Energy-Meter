"""Virtual Energy Meter: run with `streamlit run app.py` (keep Steel_industry_data.csv beside this file)."""
from pathlib import Path
import numpy as np, pandas as pd, plotly.graph_objects as go, plotly.express as px, streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

LAG_Q, LEAD_Q = "Lagging_Current_Reactive.Power_kVarh", "Leading_Current_Reactive_Power_kVarh"
LAG_PF, LEAD_PF = "Lagging_Current_Power_Factor", "Leading_Current_Power_Factor"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
COLS = [LAG_Q, LEAD_Q, LAG_PF, LEAD_PF, "NSM", "WeekStatus", "Day_of_week"]
AMBER, TEAL = "#F59E0B", "#14B8A6"

st.set_page_config(page_title="Virtual Energy Meter", page_icon="⚡", layout="wide")

def encode(df):
    X = df[COLS].copy()
    X["WeekStatus"] = (X["WeekStatus"] == "Weekend").astype(int)
    X["Day_of_week"] = X["Day_of_week"].map({d: i for i, d in enumerate(DAYS)})
    return X.astype(float)

@st.cache_resource(show_spinner="Training the model…")
def load():
    df = pd.read_csv(Path(__file__).parent / "Steel_industry_data.csv")
    tr, te = train_test_split(df, test_size=0.2, random_state=42, stratify=df["Load_Type"])
    model = XGBRegressor(n_estimators=500, max_depth=8, learning_rate=0.0879, subsample=0.78,
                         colsample_bytree=0.808, min_child_weight=1, reg_lambda=11.18, random_state=42)
    model.fit(encode(tr), tr["Usage_kWh"])
    return df, te, model, model.predict(encode(te))

try:
    df, test, model, pred = load()
except FileNotFoundError:
    st.error("Steel_industry_data.csv is missing. Put it in the same folder as app.py.")
    st.stop()

actual = test["Usage_kWh"]
rmse = float(np.sqrt(mean_squared_error(actual, pred)))

st.title("⚡ Virtual Energy Meter")
st.write("Estimates a steel plant’s energy use for a 15-minute interval from electrical readings "
         "taken in that same interval. It does not forecast future use.")
a, b, c = st.columns(3)
a.metric("R² on unseen data", f"{r2_score(actual, pred):.4f}")
b.metric("Typical error (MAE)", f"{mean_absolute_error(actual, pred):.2f} kWh")
c.metric("RMSE", f"{rmse:.2f} kWh")

live, batch, report = st.tabs(["Live meter", "Batch estimate", "Model report"])

with live:
    if st.button("Load a random unseen reading", type="primary") or "row" not in st.session_state:
        st.session_state.row = test.sample(1).iloc[0].to_dict()
        for k in COLS:
            st.session_state.pop(k, None)
    row = st.session_state.row
    left, right = st.columns([1, 1.3])
    with left:
        def num(label, key, hi):
            return st.number_input(label, 0.0, float(hi), float(row[key]), key=key)
        r = {LAG_Q: num("Lagging reactive energy (kVarh)", LAG_Q, df[LAG_Q].max()),
             LEAD_Q: num("Leading reactive energy (kVarh)", LEAD_Q, df[LEAD_Q].max()),
             LAG_PF: num("Lagging power factor (%)", LAG_PF, 100),
             LEAD_PF: num("Leading power factor (%)", LEAD_PF, 100)}
        mins = int(row["NSM"]) // 60
        t = st.time_input("Time of reading", pd.Timestamp(2018, 1, 1, mins // 60, mins % 60).time(), step=900, key="NSM")
        day = st.selectbox("Day", DAYS, DAYS.index(row["Day_of_week"]), key="Day_of_week")
        r.update(NSM=t.hour * 3600 + t.minute * 60, Day_of_week=day,
                 WeekStatus="Weekend" if day in DAYS[5:] else "Weekday")
    kwh = max(float(model.predict(encode(pd.DataFrame([r])))[0]), 0.0)
    with right:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=kwh, number={"suffix": " kWh", "valueformat": ".2f"},
            gauge={"axis": {"range": [0, float(df["Usage_kWh"].max())]}, "bar": {"color": AMBER, "thickness": 0.8}}))
        gauge.update_layout(height=320, margin=dict(t=30, b=10, l=30, r=30))
        st.plotly_chart(gauge)
        st.write(f"Average demand over this interval: **{kwh * 4:.0f} kW**")
        pf, q = r[LAG_PF] / 100, r[LAG_Q]
        if q > 0 and 0 < pf < 1:
            p = q * pf / np.sqrt(1 - pf ** 2)
            st.write(f"Physics cross-check, P = Q·PF / √(1 − PF²): **{p:.2f} kWh**")
            if abs(p - kwh) > max(3 * rmse, 0.15 * p):
                st.warning("Model and physics disagree. These inputs are probably an impossible combination.")
        else:
            st.caption("Physics cross-check needs lagging reactive energy above 0 and power factor below 100%.")

with batch:
    st.write("Upload a CSV with these columns: " + ", ".join(f"`{x}`" for x in COLS))
    up = st.file_uploader("CSV file", type="csv")
    if up:
        try:
            new = pd.read_csv(up)
            X = encode(new)
            if X.isna().any().any():
                raise ValueError("some cells are empty or a day name is not spelled like Monday")
            new["Estimated_kWh"] = model.predict(X).clip(0).round(2)
            st.metric("Total estimated energy", f"{new['Estimated_kWh'].sum():,.0f} kWh")
            st.dataframe(new.head(200))
            st.download_button("Download estimates", new.to_csv(index=False), "estimates.csv", "text/csv")
        except (KeyError, ValueError) as e:
            st.error(f"Could not read this file: {e}. Check the column names and values.")

with report:
    s = np.random.default_rng(42).choice(len(test), min(2000, len(test)), replace=False)
    fig = px.scatter(x=actual.iloc[s], y=pred[s], labels={"x": "Actual kWh", "y": "Estimated kWh"},
                     title="Actual vs estimated on unseen readings", color_discrete_sequence=[TEAL])
    fig.add_shape(type="line", x0=0, y0=0, x1=actual.max(), y1=actual.max(), line=dict(color=AMBER, dash="dash"))
    st.plotly_chart(fig)
    imp = pd.Series(model.feature_importances_, index=COLS).sort_values()
    st.plotly_chart(px.bar(x=imp.values, y=imp.index, orientation="h", title="Which inputs the model relies on",
                           labels={"x": "Importance", "y": ""}, color_discrete_sequence=[TEAL]))

"""Steel energy ML project. Run: streamlit run app.py (Steel_industry_data.csv beside this file)."""
from pathlib import Path
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from scipy import stats
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, PolynomialFeatures
from sklearn.svm import SVR
from xgboost import XGBRegressor

Y = "Usage_kWh"
NUM = ["Lagging_Current_Reactive.Power_kVarh", "Leading_Current_Reactive_Power_kVarh", "CO2(tCO2)",
       "Lagging_Current_Power_Factor", "Leading_Current_Power_Factor", "NSM"]
NOM, ORD = ["WeekStatus", "Day_of_week"], ["Load_Type"]
LOADS = ["Light_Load", "Medium_Load", "Maximum_Load"]
FEATURES = NUM + NOM + ORD

st.set_page_config(page_title="Steel Energy ML Project", page_icon="⚡", layout="wide")

def preprocessor():
    return ColumnTransformer([("num", StandardScaler(), NUM),
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), NOM),
        ("ordinal", OrdinalEncoder(categories=[LOADS]), ORD)])

@st.cache_resource(show_spinner="Training the stacking ensemble. The first load takes a few minutes…")
def load():
    df = pd.read_csv(Path(__file__).parent / "Steel_industry_data.csv")
    tr, te = train_test_split(df, test_size=0.2, random_state=42, stratify=df["Load_Type"])
    expand = ColumnTransformer([("poly", Pipeline([("pf", PolynomialFeatures(2, include_bias=False)),
        ("sc", StandardScaler())]), list(range(6)) + [13]), ("cat", "passthrough", list(range(6, 13)))])
    poly = Pipeline([("prep", preprocessor()), ("expand", expand), ("model", Ridge(alpha=10))])
    svr = Pipeline([("prep", preprocessor()), ("model", TransformedTargetRegressor(
        regressor=SVR(C=6.6396, epsilon=0.0197, gamma=0.1168), transformer=StandardScaler()))])
    xgb = Pipeline([("prep", preprocessor()), ("model", XGBRegressor(n_estimators=500, max_depth=8,
        learning_rate=0.0879, subsample=0.7799, colsample_bytree=0.808, min_child_weight=1,
        reg_lambda=11.1779, random_state=42))])
    model = StackingRegressor([("poly", poly), ("svr", svr), ("xgb", xgb)], final_estimator=Ridge(alpha=1.0), cv=3)
    model.fit(tr[FEATURES], tr[Y])
    return df, te, model, model.predict(te[FEATURES])

try:
    df, test, model, pred = load()
except FileNotFoundError:
    st.error("Steel_industry_data.csv is missing. Put it in the same folder as app.py.")
    st.stop()

def bar(data, x, y, title):
    st.plotly_chart(px.bar(data, x=x, y=y, orientation="h", title=title, text_auto=".3f")
                    .update_yaxes(autorange="reversed", title=""))

def table(rows, cols):
    return pd.DataFrame(rows, columns=cols)

actual, res = test[Y], test[Y] - pred
st.title("⚡ Estimating a steel plant’s energy use")
a, b, c, d = st.columns(4)
a.metric("Test R²", f"{r2_score(actual, pred):.4f}")
b.metric("Test RMSE", f"{np.sqrt(mean_squared_error(actual, pred)):.3f} kWh")
c.metric("Test MAE", f"{mean_absolute_error(actual, pred):.3f} kWh")
d.metric("Final model", "Stacking")

tabs = st.tabs(["Project", "Data", "Preprocessing", "Outliers", "Models", "Model choice", "Errors", "Limits", "Try it", "Why R² is high"])

with tabs[0]:
    st.header("Question")
    st.write("Can we estimate the energy used in each 15-minute interval from electrical and calendar readings? "
             f"Data: DAEWOO Steel, South Korea, 2018, {len(df):,} readings. This is a regression problem.")
    st.header("Pipeline")
    st.dataframe(table([
        ["Cleaning", "No missing values, no exact duplicates"],
        ["Encoding", "One-hot for week status and day; ordinal for load type"],
        ["Split", "80% train, 20% test, stratified on load type"],
        ["Scaling", "Standard scaling, fitted on training data only"],
        ["Selection", "5-fold cross-validation, then tuning on a validation split"],
        ["Final check", "Test set used for the final evaluation"]], ["Step", "What we did"]), hide_index=True)

with tabs[1]:
    st.dataframe(df.head())
    st.plotly_chart(px.histogram(df, x=Y, color="Load_Type", nbins=60, title="Energy use has two regimes: idle and production"))
    prof = df.assign(Hour=df["NSM"] // 3600).groupby(["Hour", "WeekStatus"], as_index=False)[Y].mean()
    st.plotly_chart(px.line(prof, x="Hour", y=Y, color="WeekStatus", title="Average daily profile"))
    st.plotly_chart(px.imshow(df[NUM + [Y]].corr().round(2), text_auto=True, color_continuous_scale="RdBu_r",
                              zmin=-1, zmax=1, title="Correlation matrix", height=600))

with tabs[3]:
    st.plotly_chart(px.box(df, x="Load_Type", y=Y, category_orders={"Load_Type": LOADS}, title="Energy use by load type"))
    st.write("**Decision: keep the outliers. They are real operating states, not noise.**")
    st.dataframe(table([
        ["Persistence", "62.2% of flagged readings come in consecutive runs (6.6% if random)"],
        ["Consistency", "Median error 1.39% on flagged rows, 1.53% on normal rows"],
        ["Impact", "Removing them raised XGBoost RMSE from 1.164 to 1.669 kWh"]], ["Test", "Evidence"]), hide_index=True)

with tabs[4]:
    st.header("Default models, 5-fold cross-validation")
    cv = table([["XGBoost", 1.162, 0.511, 0.9988], ["SVR (RBF)", 2.013, 1.479, 0.9964],
                ["Polynomial (degree 2)", 2.269, 1.181, 0.9953], ["Linear", 4.717, 2.538, 0.9802]],
               ["Model", "RMSE", "MAE", "R²"])
    st.dataframe(cv, hide_index=True)
    bar(cv, "RMSE", "Model", "CV RMSE in kWh (lower is better)")
    st.write("Predicting the average every time gives 33.51 kWh RMSE, so every model learned something real. "
             "Linear regression is weakest because one straight-line relationship cannot follow every load regime.")
    st.header("Polynomial degree: where overfitting starts")
    deg = table([[1, 4.649, 4.659], [2, 2.084, 2.296], [3, 1.337, 2.841], [4, 0.997, 10.797],
                 [5, 0.837, 17.574], [6, 0.727, 48.243]], ["Degree", "Training", "Cross-validation"])
    st.plotly_chart(px.line(deg, x="Degree", y=["Training", "Cross-validation"], markers=True, log_y=True,
                            labels={"value": "RMSE (kWh, log scale)"}))

with tabs[5]:
    st.header("Tuning, then ensembles (validation data)")
    val = table([["Stacking", 0.843], ["XGBoost tuned", 1.009], ["SVR tuned", 1.077], ["Voting", 1.113],
                 ["XGBoost default", 1.164], ["SVR default", 1.962], ["Polynomial default", 2.066],
                 ["Polynomial tuned", 2.088], ["Linear", 4.961]], ["Model", "RMSE"])
    bar(val, "RMSE", "Model", "Validation RMSE in kWh")
    st.write("**Why stacking:** its validation error is 16.5% below the best single model. A ridge model learns how much "
             "to trust each base model. Voting gives them equal weight, so the weaker polynomial model drags it down. "
             "The price is a slower, more complex model.")
    st.header("Final leaderboard (test data)")
    st.dataframe(table([["Stacking", 0.788, 0.391, 0.9994], ["XGBoost tuned", 0.934, 0.397, 0.9992],
        ["SVR tuned", 0.990, 0.510, 0.9991], ["Voting", 1.053, 0.508, 0.9990], ["Polynomial tuned", 2.013, 1.149, 0.9963],
        ["Linear", 4.603, 2.494, 0.9807]], ["Model", "RMSE", "MAE", "R²"]), hide_index=True)

with tabs[6]:
    s = np.random.default_rng(42).choice(len(test), min(3000, len(test)), replace=False)
    fig = px.scatter(x=actual.iloc[s], y=pred[s], title="Actual vs predicted", labels={"x": "Actual kWh", "y": "Predicted kWh"})
    fig.add_shape(type="line", x0=0, y0=0, x1=actual.max(), y1=actual.max(), line=dict(dash="dash", color="orange"))
    st.plotly_chart(fig)
    st.plotly_chart(px.scatter(x=pred[s], y=res.iloc[s], title="Residuals: centred on zero, with a few large misses",
                               labels={"x": "Predicted kWh", "y": "Actual minus predicted (kWh)"}))
    st.plotly_chart(px.histogram(x=res, nbins=200, log_y=True, title="Residual distribution (log count)", labels={"x": "kWh"}))
    err = res.abs().groupby(test["Load_Type"]).agg(["mean", "median", "max"]).reindex(LOADS)
    st.write("Absolute error by load type (kWh)")
    st.dataframe(err.round(3))

with tabs[7]:
    st.header("What the model can and cannot do")
    abl = table([["All 9 features", 0.934], ["Without CO2", 0.937], ["Without CO2 and load type", 0.879],
                 ["Electrical only", 0.992], ["Calendar only", 19.983]], ["Features (tuned XGBoost)", "RMSE"])
    bar(abl, "RMSE", "Features (tuned XGBoost)", "Which inputs carry the accuracy (test RMSE, kWh)")
    st.markdown("""
- It is an **estimator, not a forecaster**: the electrical readings come from the same interval.
- CO2 is calculated from energy use, so it leaks the answer. Removing it did not reduce accuracy here.
- Residuals of neighbouring intervals are correlated (0.723). A random split may therefore look optimistic.
- One plant and one year of data: do not assume it works elsewhere.

**Next step:** add past-value features and test on later months to build a true forecaster.""")

with tabs[8]:
    st.write("Pick a reading the model did not train on, then change any value to see the effect.")
    if st.button("Load a random reading", type="primary") or "row" not in st.session_state:
        st.session_state.row = test.sample(1)
    edited = st.data_editor(st.session_state.row[FEATURES], hide_index=True, column_config={
        "Day_of_week": st.column_config.SelectboxColumn(options=sorted(df["Day_of_week"].unique()), required=True),
        "WeekStatus": st.column_config.SelectboxColumn(options=["Weekday", "Weekend"], required=True),
        "Load_Type": st.column_config.SelectboxColumn(options=LOADS, required=True)})
    if edited.isna().any().any():
        st.info("Fill every cell to get an estimate.")
    else:
        st.metric("Estimated energy", f"{max(model.predict(edited)[0], 0):.2f} kWh")
    st.caption(f"Recorded value of the loaded reading: {st.session_state.row[Y].iloc[0]:.2f} kWh")

@st.cache_data(show_spinner="Running the time-based check…")
def time_check(data):
    cut = int(len(data) * 0.8)
    past, future = data.iloc[:cut], data.iloc[cut:]
    m = Pipeline([("prep", preprocessor()), ("model", XGBRegressor(n_estimators=500, max_depth=8, learning_rate=0.0879,
        subsample=0.7799, colsample_bytree=0.808, reg_lambda=11.1779, random_state=42))]).fit(past[FEATURES], past[Y])
    p = m.predict(future[FEATURES])
    return r2_score(future[Y], p), float(np.sqrt(mean_squared_error(future[Y], p)))

with tabs[2]:
    train = df.drop(index=test.index)
    st.header("Every decision, with its check")
    st.subheader("1. Is anything missing, duplicated or impossible?")
    pf = df[["Lagging_Current_Power_Factor", "Leading_Current_Power_Factor"]]
    st.dataframe(table([["Missing cells", int(df.isna().sum().sum())], ["Exact duplicate rows", int(df.duplicated().sum())],
        ["Negative energy readings", int((df[Y] < 0).sum())], ["Power factors outside 0–100%", int(((pf < 0) | (pf > 100)).sum().sum())]],
        ["Check", "Count"]), hide_index=True)
    st.subheader("2. Encoding")
    st.write("Day and week status have no useful numeric order here, so they are one-hot encoded, dropping one column to avoid redundancy. "
             "Load type has a real order (light, medium, maximum), so it is ordinal encoded.")
    st.subheader("3. Is the split fair?")
    st.write("80/20, stratified on load type, with a fixed seed so anyone can reproduce it.")
    st.dataframe(pd.DataFrame({"Train %": train["Load_Type"].value_counts(normalize=True) * 100,
                               "Test %": test["Load_Type"].value_counts(normalize=True) * 100}).reindex(LOADS).round(2))
    ks = stats.ks_2samp(train[Y], test[Y])
    st.write(f"Kolmogorov–Smirnov test on energy use: p = {ks.pvalue:.3f}. A p-value above 0.05 means no detectable difference.")
    st.subheader("4. Scaling without leakage")
    st.write("Features range from about 0.05 (CO2) to 85,500 (seconds from midnight). The scaler sits inside the model pipeline, "
             "so it learns the mean and spread from training data only, including inside each stacking fold.")
    scaled = StandardScaler().fit(train[NUM])
    st.dataframe(pd.DataFrame({"Train mean before": train[NUM].mean(), "Train std before": train[NUM].std(),
        "Test mean after scaling": scaled.transform(test[NUM]).mean(axis=0)}).round(3))
    st.subheader("5. Why no SMOTE or resampling?")
    st.write("The target is a continuous number, not a class, so class resampling does not apply.")
    st.subheader("6. Stricter test: train on the past, predict later readings")
    r2t, rmset = time_check(df)
    x, y = st.columns(2)
    x.metric("R², last 20% of the year", f"{r2t:.4f}")
    y.metric("RMSE, last 20% of the year", f"{rmset:.3f} kWh")
    st.write("This uses tuned XGBoost. Compare it with its random-split result (R² 0.9992, RMSE 0.934 kWh). "
             "It checks stability over time, but the inputs still come from the same interval, so it is not a forecast.")


with tabs[9]:
    st.header("The inputs are physically linked to the answer")
    st.latex(r"P = \frac{Q \times PF}{\sqrt{1 - PF^2}}")
    st.write("P is real energy, Q is reactive energy and PF is power factor (as a fraction). "
             "Below, this formula is applied to every test reading, with no machine learning. "
             "It uses lagging values, or leading values when lagging reactive energy is zero.")
    lag = test["Lagging_Current_Reactive.Power_kVarh"] > 0
    q = test["Lagging_Current_Reactive.Power_kVarh"].where(lag, test["Leading_Current_Reactive_Power_kVarh"])
    f = test["Lagging_Current_Power_Factor"].where(lag, test["Leading_Current_Power_Factor"]) / 100
    ok = (q > 0) & (f > 0) & (f < 1)
    est = q[ok] * f[ok] / np.sqrt(1 - f[ok] ** 2)
    st.write(f"The formula can be used on **{ok.mean():.1%}** of test readings. Both methods are scored on those same rows.")
    both = pd.DataFrame({"Method": ["Power formula", "Stacking model"],
        "R²": [r2_score(actual[ok], est), r2_score(actual[ok], pred[ok.to_numpy()])],
        "RMSE (kWh)": [np.sqrt(mean_squared_error(actual[ok], est)), np.sqrt(mean_squared_error(actual[ok], pred[ok.to_numpy()]))],
        "Median error (kWh)": [(actual[ok] - est).abs().median(), res[ok].abs().median()]})
    st.dataframe(both.round(4), hide_index=True)
    fig = px.scatter(x=actual[ok], y=est, title="Power formula alone: actual vs calculated",
                     labels={"x": "Actual kWh", "y": "Formula kWh"})
    fig.add_shape(type="line", x0=0, y0=0, x1=actual.max(), y1=actual.max(), line=dict(dash="dash", color="orange"))
    st.plotly_chart(fig)
    st.info("Points on the dashed line mean physics already gives the answer. A high R² is therefore expected "
            "for this estimation task. It is not evidence that we can forecast future energy use.")

with tabs[3]:
    st.header("Why we did not remove the outliers")
    bar(pd.DataFrame({"Training data": ["Outliers kept", "Outliers removed"], "RMSE": [1.164, 1.669]}),
        "RMSE", "Training data", "XGBoost error in kWh (lower is better)")
    st.write("Removing them made the error about 43% worse. A flagged value only means it is unusual, not wrong. "
             "These readings occur in consecutive runs, as real production periods do, and a model that never "
             "sees them cannot estimate them well.")

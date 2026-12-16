"""Steel energy ML project. Run: streamlit run app.py (Steel_industry_data.csv beside this file)."""
2
from pathlib import Path
3
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
4
from scipy import stats
5
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
6
from sklearn.ensemble import StackingRegressor
7
from sklearn.linear_model import Ridge
8
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
9
from sklearn.model_selection import train_test_split
10
from sklearn.pipeline import Pipeline
11
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, PolynomialFeatures
12
from sklearn.svm import SVR
13
from xgboost import XGBRegressor
14

15
Y = "Usage_kWh"
16
NUM = ["Lagging_Current_Reactive.Power_kVarh", "Leading_Current_Reactive_Power_kVarh", "CO2(tCO2)",
17
       "Lagging_Current_Power_Factor", "Leading_Current_Power_Factor", "NSM"]
18
NOM, ORD = ["WeekStatus", "Day_of_week"], ["Load_Type"]
19
LOADS = ["Light_Load", "Medium_Load", "Maximum_Load"]
20
FEATURES = NUM + NOM + ORD
21

22
st.set_page_config(page_title="Steel Energy ML Project", page_icon="⚡", layout="wide")
23

24
def preprocessor():
25
    return ColumnTransformer([("num", StandardScaler(), NUM),
26
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), NOM),
27
        ("ordinal", OrdinalEncoder(categories=[LOADS]), ORD)])
28

29
@st.cache_resource(show_spinner="Training the stacking ensemble. The first load takes a few minutes…")
30
def load():
31
    df = pd.read_csv(Path(__file__).parent / "Steel_industry_data.csv")
32
    tr, te = train_test_split(df, test_size=0.2, random_state=42, stratify=df["Load_Type"])
33
    expand = ColumnTransformer([("poly", Pipeline([("pf", PolynomialFeatures(2, include_bias=False)),
34
        ("sc", StandardScaler())]), list(range(6)) + [13]), ("cat", "passthrough", list(range(6, 13)))])
35
    poly = Pipeline([("prep", preprocessor()), ("expand", expand), ("model", Ridge(alpha=10))])
36
    svr = Pipeline([("prep", preprocessor()), ("model", TransformedTargetRegressor(
37
        regressor=SVR(C=6.6396, epsilon=0.0197, gamma=0.1168), transformer=StandardScaler()))])
38
    xgb = Pipeline([("prep", preprocessor()), ("model", XGBRegressor(n_estimators=500, max_depth=8,
39
        learning_rate=0.0879, subsample=0.7799, colsample_bytree=0.808, min_child_weight=1,
40
        reg_lambda=11.1779, random_state=42))])
41
    model = StackingRegressor([("poly", poly), ("svr", svr), ("xgb", xgb)], final_estimator=Ridge(alpha=1.0), cv=3)
42
    model.fit(tr[FEATURES], tr[Y])
43
    return df, te, model, model.predict(te[FEATURES])
44

45
try:
46
    df, test, model, pred = load()
47
except FileNotFoundError:
48
    st.error("Steel_industry_data.csv is missing. Put it in the same folder as app.py.")
49
    st.stop()
50

51
def bar(data, x, y, title):
52
    st.plotly_chart(px.bar(data, x=x, y=y, orientation="h", title=title, text_auto=".3f")
53
                    .update_yaxes(autorange="reversed", title=""))
54

55
def table(rows, cols):
56
    return pd.DataFrame(rows, columns=cols)
57

58
actual, res = test[Y], test[Y] - pred
59
st.title("⚡ Estimating a steel plant’s energy use")
60
a, b, c, d = st.columns(4)
61
a.metric("Test R²", f"{r2_score(actual, pred):.4f}")
62
b.metric("Test RMSE", f"{np.sqrt(mean_squared_error(actual, pred)):.3f} kWh")
63
c.metric("Test MAE", f"{mean_absolute_error(actual, pred):.3f} kWh")
64
d.metric("Final model", "Stacking")
65

66
tabs = st.tabs(["Project", "Data", "Preprocessing", "Outliers", "Models", "Model choice", "Errors", "Limits", "Try it", "Why R² is high"])
67

68
with tabs[0]:
69
    st.header("Question")
70
    st.write("Can we estimate the energy used in each 15-minute interval from electrical and calendar readings? "
71
             f"Data: DAEWOO Steel, South Korea, 2018, {len(df):,} readings. This is a regression problem.")
72
    st.header("Pipeline")
73
    st.dataframe(table([
74
        ["Cleaning", "No missing values, no exact duplicates"],
75
        ["Encoding", "One-hot for week status and day; ordinal for load type"],
76
        ["Split", "80% train, 20% test, stratified on load type"],
77
        ["Scaling", "Standard scaling, fitted on training data only"],
78
        ["Selection", "5-fold cross-validation, then tuning on a validation split"],
79
        ["Final check", "Test set used for the final evaluation"]], ["Step", "What we did"]), hide_index=True)
80

81
with tabs[1]:
82
    st.dataframe(df.head())
83
    st.plotly_chart(px.histogram(df, x=Y, color="Load_Type", nbins=60, title="Energy use has two regimes: idle and production"))
84
    prof = df.assign(Hour=df["NSM"] // 3600).groupby(["Hour", "WeekStatus"], as_index=False)[Y].mean()
85
    st.plotly_chart(px.line(prof, x="Hour", y=Y, color="WeekStatus", title="Average daily profile"))
86
    st.plotly_chart(px.imshow(df[NUM + [Y]].corr().round(2), text_auto=True, color_continuous_scale="RdBu_r",
87
                              zmin=-1, zmax=1, title="Correlation matrix", height=600))
88

89
with tabs[3]:
90
    st.plotly_chart(px.box(df, x="Load_Type", y=Y, category_orders={"Load_Type": LOADS}, title="Energy use by load type"))
91
    st.write("**Decision: keep the outliers. They are real operating states, not noise.**")
92
    st.dataframe(table([
93
        ["Persistence", "62.2% of flagged readings come in consecutive runs (6.6% if random)"],
94
        ["Consistency", "Median error 1.39% on flagged rows, 1.53% on normal rows"],
95
        ["Impact", "Removing them raised XGBoost RMSE from 1.164 to 1.669 kWh"]], ["Test", "Evidence"]), hide_index=True)
96

97
with tabs[4]:
98
    st.header("Default models, 5-fold cross-validation")
99
    cv = table([["XGBoost", 1.162, 0.511, 0.9988], ["SVR (RBF)", 2.013, 1.479, 0.9964],
100
                ["Polynomial (degree 2)", 2.269, 1.181, 0.9953], ["Linear", 4.717, 2.538, 0.9802]],
101
               ["Model", "RMSE", "MAE", "R²"])
102
    st.dataframe(cv, hide_index=True)
103
    bar(cv, "RMSE", "Model", "CV RMSE in kWh (lower is better)")
104
    st.write("Predicting the average every time gives 33.51 kWh RMSE, so every model learned something real. "
105
             "Linear regression is weakest because one straight-line relationship cannot follow every load regime.")
106
    st.header("Polynomial degree: where overfitting starts")
107
    deg = table([[1, 4.649, 4.659], [2, 2.084, 2.296], [3, 1.337, 2.841], [4, 0.997, 10.797],
108
                 [5, 0.837, 17.574], [6, 0.727, 48.243]], ["Degree", "Training", "Cross-validation"])
109
    st.plotly_chart(px.line(deg, x="Degree", y=["Training", "Cross-validation"], markers=True, log_y=True,
110
                            labels={"value": "RMSE (kWh, log scale)"}))
111

112
with tabs[5]:
113
    st.header("Tuning, then ensembles (validation data)")
114
    val = table([["Stacking", 0.843], ["XGBoost tuned", 1.009], ["SVR tuned", 1.077], ["Voting", 1.113],
115
                 ["XGBoost default", 1.164], ["SVR default", 1.962], ["Polynomial default", 2.066],
116
                 ["Polynomial tuned", 2.088], ["Linear", 4.961]], ["Model", "RMSE"])
117
    bar(val, "RMSE", "Model", "Validation RMSE in kWh")
118
    st.write("**Why stacking:** its validation error is 16.5% below the best single model. A ridge model learns how much "
119
             "to trust each base model. Voting gives them equal weight, so the weaker polynomial model drags it down. "
120
             "The price is a slower, more complex model.")
121
    st.header("Final leaderboard (test data)")
122
    st.dataframe(table([["Stacking", 0.788, 0.391, 0.9994], ["XGBoost tuned", 0.934, 0.397, 0.9992],
123
        ["SVR tuned", 0.990, 0.510, 0.9991], ["Voting", 1.053, 0.508, 0.9990], ["Polynomial tuned", 2.013, 1.149, 0.9963],
124
        ["Linear", 4.603, 2.494, 0.9807]], ["Model", "RMSE", "MAE", "R²"]), hide_index=True)
125

126
with tabs[6]:
127
    s = np.random.default_rng(42).choice(len(test), min(3000, len(test)), replace=False)
128
    fig = px.scatter(x=actual.iloc[s], y=pred[s], title="Actual vs predicted", labels={"x": "Actual kWh", "y": "Predicted kWh"})
129
    fig.add_shape(type="line", x0=0, y0=0, x1=actual.max(), y1=actual.max(), line=dict(dash="dash", color="orange"))
130
    st.plotly_chart(fig)
131
    st.plotly_chart(px.scatter(x=pred[s], y=res.iloc[s], title="Residuals: centred on zero, with a few large misses",
132
                               labels={"x": "Predicted kWh", "y": "Actual minus predicted (kWh)"}))
133
    st.plotly_chart(px.histogram(x=res, nbins=200, log_y=True, title="Residual distribution (log count)", labels={"x": "kWh"}))
134
    err = res.abs().groupby(test["Load_Type"]).agg(["mean", "median", "max"]).reindex(LOADS)
135
    st.write("Absolute error by load type (kWh)")
136
    st.dataframe(err.round(3))
137

138
with tabs[7]:
139
    st.header("What the model can and cannot do")
140
    abl = table([["All 9 features", 0.934], ["Without CO2", 0.937], ["Without CO2 and load type", 0.879],
141
                 ["Electrical only", 0.992], ["Calendar only", 19.983]], ["Features (tuned XGBoost)", "RMSE"])
142
    bar(abl, "RMSE", "Features (tuned XGBoost)", "Which inputs carry the accuracy (test RMSE, kWh)")
143
    st.markdown("""
144
- It is an **estimator, not a forecaster**: the electrical readings come from the same interval.
145
- CO2 is calculated from energy use, so it leaks the answer. Removing it did not reduce accuracy here.
146
- Residuals of neighbouring intervals are correlated (0.723). A random split may therefore look optimistic.
147
- One plant and one year of data: do not assume it works elsewhere.
148

149
**Next step:** add past-value features and test on later months to build a true forecaster.""")
150

151
with tabs[8]:
152
    st.write("Pick a reading the model did not train on, then change any value to see the effect.")
153
    if st.button("Load a random reading", type="primary") or "row" not in st.session_state:
154
        st.session_state.row = test.sample(1)
155
    edited = st.data_editor(st.session_state.row[FEATURES], hide_index=True, column_config={
156
        "Day_of_week": st.column_config.SelectboxColumn(options=sorted(df["Day_of_week"].unique()), required=True),
157
        "WeekStatus": st.column_config.SelectboxColumn(options=["Weekday", "Weekend"], required=True),
158
        "Load_Type": st.column_config.SelectboxColumn(options=LOADS, required=True)})
159
    if edited.isna().any().any():
160
        st.info("Fill every cell to get an estimate.")
161
    else:
162
        st.metric("Estimated energy", f"{max(model.predict(edited)[0], 0):.2f} kWh")
163
    st.caption(f"Recorded value of the loaded reading: {st.session_state.row[Y].iloc[0]:.2f} kWh")
164

165
@st.cache_data(show_spinner="Running the time-based check…")
166
def time_check(data):
167
    cut = int(len(data) * 0.8)
168
    past, future = data.iloc[:cut], data.iloc[cut:]
169
    m = Pipeline([("prep", preprocessor()), ("model", XGBRegressor(n_estimators=500, max_depth=8, learning_rate=0.0879,
170
        subsample=0.7799, colsample_bytree=0.808, reg_lambda=11.1779, random_state=42))]).fit(past[FEATURES], past[Y])
171
    p = m.predict(future[FEATURES])
172
    return r2_score(future[Y], p), float(np.sqrt(mean_squared_error(future[Y], p)))
173

174
with tabs[2]:
175
    train = df.drop(index=test.index)
176
    st.header("Every decision, with its check")
177
    st.subheader("1. Is anything missing, duplicated or impossible?")
178
    pf = df[["Lagging_Current_Power_Factor", "Leading_Current_Power_Factor"]]
179
    st.dataframe(table([["Missing cells", int(df.isna().sum().sum())], ["Exact duplicate rows", int(df.duplicated().sum())],
180
        ["Negative energy readings", int((df[Y] < 0).sum())], ["Power factors outside 0–100%", int(((pf < 0) | (pf > 100)).sum().sum())]],
181
        ["Check", "Count"]), hide_index=True)
182
    st.subheader("2. Encoding")
183
    st.write("Day and week status have no useful numeric order here, so they are one-hot encoded, dropping one column to avoid redundancy. "
184
             "Load type has a real order (light, medium, maximum), so it is ordinal encoded.")
185
    st.subheader("3. Is the split fair?")
186
    st.write("80/20, stratified on load type, with a fixed seed so anyone can reproduce it.")
187
    st.dataframe(pd.DataFrame({"Train %": train["Load_Type"].value_counts(normalize=True) * 100,
188
                               "Test %": test["Load_Type"].value_counts(normalize=True) * 100}).reindex(LOADS).round(2))
189
    ks = stats.ks_2samp(train[Y], test[Y])
190
    st.write(f"Kolmogorov–Smirnov test on energy use: p = {ks.pvalue:.3f}. A p-value above 0.05 means no detectable difference.")
191
    st.subheader("4. Scaling without leakage")
192
    st.write("Features range from about 0.05 (CO2) to 85,500 (seconds from midnight). The scaler sits inside the model pipeline, "
193
             "so it learns the mean and spread from training data only, including inside each stacking fold.")
194
    scaled = StandardScaler().fit(train[NUM])
195
    st.dataframe(pd.DataFrame({"Train mean before": train[NUM].mean(), "Train std before": train[NUM].std(),
196
        "Test mean after scaling": scaled.transform(test[NUM]).mean(axis=0)}).round(3))
197
    st.subheader("5. Why no SMOTE or resampling?")
198
    st.write("The target is a continuous number, not a class, so class resampling does not apply.")
199
    st.subheader("6. Stricter test: train on the past, predict later readings")
200
    r2t, rmset = time_check(df)
201
    x, y = st.columns(2)
202
    x.metric("R², last 20% of the year", f"{r2t:.4f}")
203
    y.metric("RMSE, last 20% of the year", f"{rmset:.3f} kWh")
204
    st.write("This uses tuned XGBoost. Compare it with its random-split result (R² 0.9992, RMSE 0.934 kWh). "
205
             "It checks stability over time, but the inputs still come from the same interval, so it is not a forecast.")
206

207

208
with tabs[9]:
209
    st.header("The inputs are physically linked to the answer")
210
    st.latex(r"P = \frac{Q \times PF}{\sqrt{1 - PF^2}}")
211
    st.write("P is real energy, Q is reactive energy and PF is power factor (as a fraction). "
212
             "Below, this formula is applied to every test reading, with no machine learning. "
213
             "It uses lagging values, or leading values when lagging reactive energy is zero.")
214
    lag = test["Lagging_Current_Reactive.Power_kVarh"] > 0
215
    q = test["Lagging_Current_Reactive.Power_kVarh"].where(lag, test["Leading_Current_Reactive_Power_kVarh"])
216
    f = test["Lagging_Current_Power_Factor"].where(lag, test["Leading_Current_Power_Factor"]) / 100
217
    ok = (q > 0) & (f > 0) & (f < 1)
218
    est = q[ok] * f[ok] / np.sqrt(1 - f[ok] ** 2)
219
    st.write(f"The formula can be used on **{ok.mean():.1%}** of test readings. Both methods are scored on those same rows.")
220
    both = pd.DataFrame({"Method": ["Power formula", "Stacking model"],
221
        "R²": [r2_score(actual[ok], est), r2_score(actual[ok], pred[ok.to_numpy()])],
222
        "RMSE (kWh)": [np.sqrt(mean_squared_error(actual[ok], est)), np.sqrt(mean_squared_error(actual[ok], pred[ok.to_numpy()]))],
223
        "Median error (kWh)": [(actual[ok] - est).abs().median(), res[ok].abs().median()]})
224
    st.dataframe(both.round(4), hide_index=True)
225
    fig = px.scatter(x=actual[ok], y=est, title="Power formula alone: actual vs calculated",
226
                     labels={"x": "Actual kWh", "y": "Formula kWh"})
227
    fig.add_shape(type="line", x0=0, y0=0, x1=actual.max(), y1=actual.max(), line=dict(dash="dash", color="orange"))
228
    st.plotly_chart(fig)
229


    st.info("Points on the dashed line mean physics already gives the answer. A high R² is therefore expected "
230
            "for this estimation task. It is not evidence that we can forecast future energy use.")
231

232
with tabs[3]:
233
    st.header("Why we did not remove the outliers")
234
    bar(pd.DataFrame({"Training data": ["Outliers kept", "Outliers removed"], "RMSE": [1.164, 1.669]}),
235
        "RMSE", "Training data", "XGBoost error in kWh (lower is better)")
236
    st.write("Removing them made the error about 43% worse. A flagged value only means it is unusual, not wrong. "
237
             "These readings occur in consecutive runs, as real production periods do, and a model that never "
238
             "sees them cannot estimate them well.")
239

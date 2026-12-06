"""
Assignment 2 - Pendency of court cases of crime against women and children
Full analytics pipeline: exploration, veracity audit, integration, preprocessing,
leakage-free model, reduction/transformation, OLAP, ANOVA and the dashboard.

Run from the repository root:  python src/analysis.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROLL_NO = 12413007
np.random.seed(ROLL_NO)
os.makedirs("outputs", exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=0.9)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 12)
ZONE_ORDER = ["Northern", "Central", "Eastern", "Western", "Southern", "North-Eastern"]


def heading(text):
    print("\n" + "-" * 72 + "\n" + text + "\n" + "-" * 72)


# ------------------------------------------------------------------ load
panel_all = pd.read_csv("data/court_disposal_panel.csv")
with open("data/ftsc_status.json") as fh:
    ftsc = pd.json_normalize(json.load(fh))
njdg = pd.read_csv("data/njdg_snapshot.csv")

totals = panel_all[panel_all.kind == "total"].copy()          # All India / totals rows
df = panel_all[panel_all.kind != "total"].copy()             # one row per state/UT-year

# ======================================================================
heading("1. DATA EXPLORATION")
print("Panel shape (state/UT x year):", df.shape)
print("Years:", sorted(int(y) for y in df.year.unique()))
print("States/UTs per year:", df.groupby("year").size().to_dict())
print(df.dtypes.value_counts().to_dict())
num_cols = ["crime_rate", "chargesheeting_rate", "police_pendency", "total_for_trial",
            "pending_trial_end", "trials_completed", "conviction_rate", "court_pendency"]
print(df[num_cols].describe().T.round(1))
print("\nMissing values:\n", df.isna().sum()[df.isna().sum() > 0])
print("Duplicate (state, year) rows:", df.duplicated(["state", "year"]).sum())
print("Skewness:\n", df[num_cols].skew().round(2))
print("\nFTSC JSON flattened to columns:", list(ftsc.columns)[:8], "...")

# ======================================================================
heading("2. VERACITY AUDIT")
recalc = 100 * df.pending_trial_end / df.total_for_trial
bad_pend = (recalc - df.court_pendency).abs() > 0.1
print("Pendency % that does not match pending / total-for-trial:", int(bad_pend.sum()))
parts = df.convicted + df.acquitted + df.discharged
print("Rows where convicted + acquitted + discharged != trials completed:",
      int((parts - df.trials_completed).abs().gt(0).sum()))
print("Rates outside 0-100:",
      int((df[["court_pendency", "conviction_rate", "chargesheeting_rate"]] > 100).sum().sum()))
s_sum = df.groupby("year").total_for_trial.sum()
india = totals[totals.state == "All India"].set_index("year").total_for_trial
print("Sum of states/UTs vs All India total-for-trial (difference by year):")
print((s_sum - india).astype(int).to_dict())

# ======================================================================
heading("3. INTEGRATION: CSV panel + FTSC JSON + NJDG CSV")


def norm(name):
    """entity resolution: one spelling per state before joining"""
    name = str(name).strip().lower().replace("&", "and").replace(".", "")
    return {"andaman and nicobar islands": "aandn islands"}.get(name, name)


latest = df[df.year == 2024].copy()
for t in (latest, ftsc, njdg):
    t["key"] = t["state"].map(norm)
print("States in FTSC file not in NCRB panel:", sorted(set(ftsc.key) - set(latest.key)))
print("States in NJDG file not in NCRB panel:", sorted(set(njdg.key) - set(latest.key)))
ftsc_cols = {"courts.functional_ftsc": "ftsc_courts", "pending.total": "ftsc_pending",
             "pending.pocso_exclusive": "ftsc_pocso_pending",
             "conviction_rate.2024": "ftsc_conviction_2024"}
latest = (latest.merge(ftsc[["key"] + list(ftsc_cols)].rename(columns=ftsc_cols), on="key", how="left")
                .merge(njdg[["key", "njdg_pending_criminal", "njdg_women_filed_criminal"]],
                       on="key", how="left"))
latest["ftsc_pending_per_court"] = latest.ftsc_pending / latest.ftsc_courts
latest["njdg_women_share"] = 100 * latest.njdg_women_filed_criminal / latest.njdg_pending_criminal
print(latest[["state", "court_pendency", "ftsc_courts", "ftsc_pending",
              "ftsc_pending_per_court", "njdg_women_share"]]
      .sort_values("ftsc_pending", ascending=False).head(8).round(1).to_string(index=False))
print("States with no FTSC record (not in the scheme):",
      latest.loc[latest.ftsc_courts.isna(), "state"].tolist())

# ======================================================================
heading("4. MISSING VALUES: which imputer recovers hidden values best?")
cols_imp = ["crime_rate", "chargesheeting_rate", "police_pendency", "conviction_rate",
            "court_pendency"]
known = df.dropna(subset=cols_imp)[cols_imp].reset_index(drop=True)
rng = np.random.default_rng(ROLL_NO)
hide = rng.choice(len(known), size=int(0.1 * len(known)), replace=False)
masked = known.copy()
masked.loc[hide, "conviction_rate"] = np.nan
imputers = {
    "Mean": SimpleImputer(strategy="mean"),
    "Median": SimpleImputer(strategy="median"),
    "k-NN (k=5)": Pipeline([("s", StandardScaler()), ("i", KNNImputer(n_neighbors=5))]),
    "Regression": IterativeImputer(estimator=LinearRegression(), random_state=ROLL_NO),
}
true_vals = known.loc[hide, "conviction_rate"].to_numpy()
for name, imp in imputers.items():
    filled = imp.fit_transform(masked)
    if name.startswith("k-NN"):                     # undo the scaling for k-NN
        filled = imp.named_steps["s"].inverse_transform(filled)
    est = filled[hide, cols_imp.index("conviction_rate")]
    print(f"{name:<11} MAE on {len(hide)} hidden conviction rates: "
          f"{mean_absolute_error(true_vals, est):.2f} points")
print("Real missing cells:", df[cols_imp].isna().sum().to_dict())

# ======================================================================
heading("5. OUTLIER DETECTION (2024 crime rate per lakh women)")
r = latest.set_index("state")["crime_rate"].dropna()
z = (r - r.mean()) / r.std()
q1, q3 = r.quantile([0.25, 0.75])
iqr = q3 - q1
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
print(f"Z-score |z| > 3: {list(z[z.abs() > 3].index)}")
print(f"Tukey fences [{lo:.1f}, {hi:.1f}] -> outliers: "
      f"{r[(r < lo) | (r > hi)].round(1).to_dict()}")
pend = latest.set_index("state")["court_pendency"].dropna()
pq1, pq3 = pend.quantile([0.25, 0.75])
print("Court pendency below the lower Tukey fence:",
      pend[pend < pq1 - 1.5 * (pq3 - pq1)].to_dict())

# ======================================================================
heading("6. NOISE SMOOTHING BY BINNING (2024 conviction rate, 4 equal-frequency bins)")
cr = latest[["state", "conviction_rate"]].dropna().sort_values("conviction_rate")
cr["bin"] = pd.qcut(cr.conviction_rate, 4, labels=["B1", "B2", "B3", "B4"])
cr["by_mean"] = cr.groupby("bin", observed=True).conviction_rate.transform("mean")
lo_b = cr.groupby("bin", observed=True).conviction_rate.transform("min")
hi_b = cr.groupby("bin", observed=True).conviction_rate.transform("max")
cr["by_boundary"] = np.where(cr.conviction_rate - lo_b < hi_b - cr.conviction_rate, lo_b, hi_b)
print(cr.iloc[::4].round(1).to_string(index=False))

# ======================================================================
heading("7. REDUNDANCY: PEARSON r AND CHI-SQUARE")
corr_cols = ["crime_rate", "chargesheeting_rate", "police_pendency", "total_for_trial",
             "pending_trial_end", "conviction_rate", "court_pendency"]
corr = df[corr_cols].corr()
print(corr.round(2))
pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(corr_cols)
         for b in corr_cols[i + 1:] if abs(corr.loc[a, b]) > 0.9]
print("Pairs with |r| > 0.9 (redundant):", [(a, b, round(float(c), 3)) for a, b, c in pairs])
df["pend_level"] = pd.qcut(df.court_pendency, 3, labels=["Low", "Medium", "High"])
ct = pd.crosstab(df.zone, df.pend_level).reindex(ZONE_ORDER)
chi2, p_chi, dof, expected = stats.chi2_contingency(ct)
print(ct)
print(f"Chi-square = {chi2:.2f}, dof = {dof}, p = {p_chi:.3g}; "
      f"smallest expected count = {expected.min():.1f}")

# ======================================================================
heading("8. LEAKAGE-FREE PIPELINE: predict next year's pendency (train 2018-22, test 2023-24)")
df = df.sort_values(["state", "year"])
df["lag_pendency"] = df.groupby("state").court_pendency.shift(1)
df["lag_conviction"] = df.groupby("state").conviction_rate.shift(1)
model_df = df[(df.year >= 2018) & df.court_pendency.notna()].copy()
# Pending cases, trials completed and the year's verdicts make up the target itself,
# so they are left out. Only last year's court figures and this year's police figures go in.
num_feat = ["lag_pendency", "lag_conviction", "crime_rate", "chargesheeting_rate",
            "police_pendency"]
cat_feat = ["zone", "kind"]
train, test = model_df[model_df.year <= 2022], model_df[model_df.year >= 2023]
pre = ColumnTransformer([
    ("num", Pipeline([("impute", KNNImputer(n_neighbors=5)),
                      ("scale", StandardScaler())]), num_feat),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_feat),
])
model = Pipeline([("pre", pre), ("ridge", Ridge(alpha=1.0))])
model.fit(train[num_feat + cat_feat], train.court_pendency)
pred = model.predict(test[num_feat + cat_feat])
naive = test.lag_pendency.fillna(train.court_pendency.median())
print(f"Train rows {len(train)}, test rows {len(test)}")
print(f"Ridge pipeline : MAE = {mean_absolute_error(test.court_pendency, pred):.2f} points, "
      f"R2 = {r2_score(test.court_pendency, pred):.3f}")
print(f"Naive (last year): MAE = {mean_absolute_error(test.court_pendency, naive):.2f} points, "
      f"R2 = {r2_score(test.court_pendency, naive):.3f}")

# ======================================================================
heading("9. PCA ON 2024 STATE PROFILES")
prof_cols = ["crime_rate", "chargesheeting_rate", "police_pendency", "conviction_rate",
             "court_pendency"]
prof = latest.set_index("state")[prof_cols]
Z = Pipeline([("i", KNNImputer(n_neighbors=5)), ("s", StandardScaler())]).fit_transform(prof)
pca = PCA().fit(Z)
cum = np.cumsum(pca.explained_variance_ratio_)
print("Cumulative explained variance:", cum.round(3))
print("Components for 90%:", int(np.argmax(cum >= 0.90) + 1))
print("PC1 loadings:", {c: round(float(v), 2) for c, v in zip(prof_cols, pca.components_[0])})

heading("10. k-MEANS STATE GROUPS (2024)")
for k in range(2, 6):
    lab = KMeans(k, n_init=10, random_state=ROLL_NO).fit_predict(Z)
    print(f"k={k}: silhouette = {silhouette_score(Z, lab):.3f}")
km = KMeans(3, n_init=10, random_state=ROLL_NO).fit(Z)
prof = prof.assign(cluster=km.labels_)
print(prof.groupby("cluster")[prof_cols].mean().round(1))
for c in sorted(prof.cluster.unique()):
    print(f"cluster {c}: {', '.join(prof.index[prof.cluster == c])}")

heading("11. PARAMETRIC REGRESSION (numerosity reduction) AND STRATIFIED SAMPLING")
fit = stats.linregress(latest.total_for_trial, latest.pending_trial_end)
print(f"pending = {fit.intercept:.0f} + {fit.slope:.3f} x cases_for_trial   "
      f"(r = {fit.rvalue:.3f}); 36 states summarised by 2 numbers")
strat = df.groupby("zone", group_keys=False).sample(frac=0.25, random_state=ROLL_NO)
print("Stratified 25% sample by zone:", strat.zone.value_counts().reindex(ZONE_ORDER).to_dict())

heading("12. NORMALISATION AND DISCRETISATION")
t = latest.total_for_trial
print("Min-max range:", MinMaxScaler().fit_transform(t.to_frame()).min(),
      MinMaxScaler().fit_transform(t.to_frame()).max())
j = int(np.ceil(np.log10(t.abs().max())))
print(f"Decimal scaling (divide by 10^{j}): max = {(t / 10 ** j).max():.4f}")
print("Equal-width conviction-rate bins:",
      pd.cut(latest.conviction_rate, 3).value_counts().sort_index().to_dict())
sup = latest.dropna(subset=["conviction_rate"])
target = (sup.court_pendency >= 90).astype(int)            # high-pendency state
tree = DecisionTreeClassifier(max_leaf_nodes=3, random_state=ROLL_NO)
tree.fit(sup[["conviction_rate"]], target)
cuts = sorted(x for x in tree.tree_.threshold if x != -2)
print("Supervised cut points (decision tree) on conviction rate, target = pendency >= 90%:",
      [round(float(c), 1) for c in cuts])

# ======================================================================
heading("13. OLAP CUBE (zone > state, year; measure = pending / for-trial)")
cube = df.groupby(["zone", "state", "year"])[["pending_trial_end", "total_for_trial"]].sum()


def ratio(g):
    return (100 * g.pending_trial_end.sum() / g.total_for_trial.sum()).round(1)


roll = cube.groupby(["zone", "year"]).apply(ratio).unstack("year")
print("ROLL-UP state -> zone, weighted pendency % by year:\n", roll.reindex(ZONE_ORDER))
print("\nDRILL-DOWN Central zone, 2024:\n",
      cube.xs(("Central"), level="zone").xs(2024, level="year")
      .assign(pendency=lambda g: (100 * g.pending_trial_end / g.total_for_trial).round(1)))
sl = df[df.year == 2024]
print(f"\nSLICE year = 2024: pending cases = {int(sl.pending_trial_end.sum()):,}")
dc = df[df.zone.isin(["Central", "Eastern"]) & (df.year >= 2022)]
print(f"DICE Central+Eastern, 2022-24: {len(dc)} rows, pending = {int(dc.pending_trial_end.sum()):,}")
pv = df.pivot_table(index="zone", columns="year", values="pending_trial_end", aggfunc="sum")
print("\nPIVOT zone x year, pending cases (thousands):\n", (pv / 1000).round(1).reindex(ZONE_ORDER))

# ======================================================================
heading("14. HYPOTHESIS TESTS: ANOVA across zones (2024) and 2019 vs 2024")
india_tot = totals[totals.state == "All India"].set_index("year").pending_trial_end
groups = [latest.loc[latest.zone == z, "court_pendency"].dropna() for z in ZONE_ORDER]
F, p_anova = stats.f_oneway(*groups)
lev = stats.levene(*groups)
kw = stats.kruskal(*groups)
print("Group means:", {z: round(float(g.mean()), 1) for z, g in zip(ZONE_ORDER, groups)})
print(f"F = {F:.2f}, p = {p_anova:.4g}  ->",
      "reject H0" if p_anova < 0.05 else "fail to reject H0", "at alpha = 0.05")
print(f"Levene p = {lev.pvalue:.3g}; Kruskal-Wallis H = {kw.statistic:.2f}, p = {kw.pvalue:.3g}")
both = df[df.year.isin([2019, 2024])].pivot_table(index="state", columns="year",
                                                     values="court_pendency").dropna()
tt = stats.ttest_rel(both[2024], both[2019])
print(f"Paired t-test, same {len(both)} states 2019 vs 2024: mean {both[2019].mean():.1f}% -> "
      f"{both[2024].mean():.1f}%, t = {tt.statistic:.2f}, p = {tt.pvalue:.3g}")
print(f"All India pending trial: {int(india_tot.loc[2017]):,} (2017) -> "
      f"{int(india_tot.loc[2024]):,} (2024)")

# ======================================================================
heading("15. CHARTS")
india = totals[totals.state == "All India"].sort_values("year")
p24 = latest.court_pendency.dropna()


def ecdf(ax, x, label=None):
    x = np.sort(x)
    ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", label=label)


def save(name, draw, size=(6, 4)):
    fig, ax = plt.subplots(figsize=size, dpi=200)
    draw(ax)
    fig.tight_layout()
    fig.savefig(f"outputs/{name}.png")
    plt.close(fig)


save("01_histogram", lambda ax: (sns.histplot(p24, bins=12, ax=ax),
                                 ax.set(title="Court pendency of crimes against women, 2024",
                                        xlabel="pendency (%)")))
save("02_ecdf", lambda ax: ([ecdf(ax, df.loc[df.year == y, "court_pendency"].dropna(), str(y))
                             for y in (2017, 2020, 2024)],
                            ax.legend(title="year"), ax.set(title="ECDF of pendency",
                                                            xlabel="pendency (%)")))
save("03_boxplot", lambda ax: (sns.boxplot(data=latest, x="zone", y="court_pendency",
                                           order=ZONE_ORDER, ax=ax),
                               ax.tick_params(axis="x", rotation=30),
                               ax.set(title=f"Pendency by zone, 2024 (ANOVA p = {p_anova:.3f})",
                                      xlabel="")))
save("04_violin", lambda ax: (sns.violinplot(data=df[df.year.isin([2017, 2020, 2024])],
                                             x="year", y="conviction_rate", ax=ax, cut=0),
                              ax.set(title="Conviction rate across states")))

fig, ax = plt.subplots(2, 3, figsize=(17, 9.5), dpi=200)
sns.histplot(p24, bins=12, ax=ax[0, 0])
ax[0, 0].set(title="2024 pendency by state/UT (%)", xlabel="pendency (%)")
ax2 = ax[0, 1]
ax2.plot(india.year, india.pending_trial_end / 1e5, marker="o", color="tab:red")
ax2.set(title="All India: cases pending trial (lakh)", xlabel="year", ylabel="lakh cases")
ax3 = ax2.twinx()
ax3.plot(india.year, india.conviction_rate, marker="s", color="tab:blue")
ax3.set_ylabel("conviction rate (%)", color="tab:blue")
ax3.grid(False)
sns.boxplot(data=latest, x="zone", y="court_pendency", order=ZONE_ORDER, ax=ax[0, 2])
ax[0, 2].tick_params(axis="x", rotation=30)
ax[0, 2].set(title=f"Pendency by zone, 2024: F = {F:.2f}, p = {p_anova:.3f}", xlabel="")
top = latest.dropna(subset=["ftsc_pending"]).nlargest(10, "ftsc_pending")
ax[1, 0].barh(top.state, top.ftsc_pending, color="tab:purple")
ax[1, 0].invert_yaxis()
ax[1, 0].set(title="Rape + POCSO cases pending in FTSCs (Apr 2026)", xlabel="cases")
sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, cbar=False, ax=ax[1, 1],
            annot_kws={"size": 7})
ax[1, 1].set_title("Pearson correlation, 2017-2024")
ax[1, 1].tick_params(labelsize=7)
sns.heatmap(roll.reindex(ZONE_ORDER), annot=True, fmt=".1f", cmap="Reds", cbar=False,
            ax=ax[1, 2])
ax[1, 2].set(title="Weighted pendency % by zone and year", xlabel="", ylabel="")
fig.suptitle("Pendency of Court Cases of Crime against Women and Children - "
             "Executive Dashboard (NCRB 2017-2024, FTSC 2026)", fontsize=14)
fig.tight_layout()
fig.savefig("outputs/dashboard_assignment2.png")
plt.close(fig)
print("Saved charts to outputs/")

# %% [markdown]
# # Predicting Airbnb Nightly Prices (LDS7003M)

# %%
# Setup
import os, json, time, re, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from IPython.display import display
warnings.filterwarnings("ignore")

SEED = 42
QUICK = os.environ.get("QUICK", "0") == "1"
DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
OUT = Path("outputs"); FIG = OUT / "figures"; TAB = OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
REGIONS = ["Africa", "Asia Pacific", "Europe", "Latin America", "Middle East", "Northern America"]
RESULTS = {}

sns.set_theme(style="whitegrid", context="talk", font_scale=0.8)
PAL = {"main": "#1f4e79", "accent": "#e07b39", "grey": "#8c8c8c", "good": "#2e8b57", "bad": "#c0392b"}
def savefig(name):
    plt.tight_layout(); plt.savefig(FIG / f"{name}.png", dpi=170, bbox_inches="tight"); plt.show()
def save_results():
    (OUT / "results.json").write_text(json.dumps(RESULTS, indent=2, default=float))
print("QUICK mode:", QUICK, "| data dir:", DATA_DIR.resolve())

# %% [markdown]
# ## 1. Data loading and audit

# %%
# Load city files and recover distance and population
frames = []
for reg in REGIONS:
    for f in sorted((DATA_DIR / reg).glob("*.csv")):
        d = pd.read_csv(f, low_memory=False); d["source_file"] = f"{reg}/{f.name}"; frames.append(d)
cols0 = set(frames[0].columns); assert all(set(f.columns) == cols0 for f in frames), "schema mismatch between city files"
raw = pd.concat(frames, ignore_index=True)

for c in ("latitude", "longitude"): raw[c] = pd.to_numeric(raw[c], errors="coerce")
_main = pd.read_csv(DATA_DIR / "airbnb_global_2026.csv", usecols=["latitude", "longitude", "distance_from_city_center", "city_population"])
_main = _main.drop_duplicates(["latitude", "longitude"])
_n0 = len(raw); raw = raw.merge(_main, on=["latitude", "longitude"], how="left"); assert len(raw) == _n0
match_rate = raw.distance_from_city_center.notna().mean()
raw["city_population"] = raw.groupby("city").city_population.transform(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
for c in ["photos_count", "guests", "bedrooms", "beds", "baths", "min_nights", "cleaning_fee", "extra_guest_fee", "num_reviews", "rating_overall", "rating_accuracy",
          "rating_checkin", "rating_cleanliness", "rating_communication", "rating_location", "rating_value", "ttm_avg_rate"]:
    raw[c] = pd.to_numeric(raw[c], errors="coerce")
print(f"distance/population recovered for {match_rate:.1%} of listings via exact coordinate join")
_corrupt = raw.ttm_avg_rate.isna() | (raw.ttm_avg_rate <= 0) | (raw.ttm_avg_rate > 10_000)
print("corrupt-target rows removed before EDA:", int(_corrupt.sum()), raw.loc[_corrupt, "ttm_avg_rate"].tolist())
RESULTS["rows_dropped_corrupt_target"] = int(_corrupt.sum()); raw = raw.loc[~_corrupt].reset_index(drop=True)
if QUICK: raw = raw.sample(8000, random_state=SEED).reset_index(drop=True)
print("rows x cols:", raw.shape, "| cities:", raw.city.nunique(), "| countries:", raw.country.nunique())
per_city = raw.groupby("city").size()
print("listings per city: min", per_city.min(), "median", int(per_city.median()), "max", per_city.max(),
      "-> the data are a CAPPED SAMPLE (~300 per city), not a census")
RESULTS["raw_rows"] = int(len(raw)); RESULTS["n_cities"] = int(raw.city.nunique()); RESULTS["n_countries"] = int(raw.country.nunique())
RESULTS["raw_cols"] = int(raw.shape[1]); RESULTS["join_match_rate"] = float(match_rate)

# %%
# Data quality audit
audit = {}
audit["exact duplicate rows"] = int(raw.drop(columns="source_file").duplicated().sum())
vc = raw.cancellation_policy.value_counts()
valid_cancel = vc[vc >= 100].index.tolist()
bad_cancel = raw.cancellation_policy.notna() & ~raw.cancellation_policy.isin(valid_cancel)
audit["rows with impossible cancellation_policy (column-shifted)"] = int(bad_cancel.sum())
print("column-shifted rows removed before EDA:", int(bad_cancel.sum()))
_bad_rt = ~raw.room_type.isin(["entire_home", "private_room", "hotel_room", "shared_room"]) | ~raw.geographic_zone.isin(["Northern America", "Europe", "Asia Pacific", "Latin America", "Africa", "Middle East"])
audit["rows with an invalid room_type / region (more column-shifted rows)"] = int(_bad_rt.sum())
raw = raw.loc[~bad_cancel & ~_bad_rt].reset_index(drop=True); bad_cancel = pd.Series(False, index=raw.index)
RESULTS["rows_dropped_shifted_other"] = int(_bad_rt.sum())
for _c in ["superhost", "instant_book", "professional_management"]:
    _l = raw[_c].astype(str).str.strip().str.lower()
    raw[_c] = _l.map({"true": "True", "false": "False"})
print("boolean-like columns normalised:", {c: raw[c].value_counts(dropna=False).to_dict() for c in ["superhost", "instant_book", "professional_management"]})
audit["rating_overall outside [0,5]"] = int((pd.to_numeric(raw.rating_overall, errors="coerce") > 5).sum())
audit["bedrooms < 0 or > 20"] = int(((pd.to_numeric(raw.bedrooms, errors="coerce") < 0) | (pd.to_numeric(raw.bedrooms, errors="coerce") > 20)).sum())
audit["target <= 0"] = int((raw.ttm_avg_rate <= 0).sum())
audit["target missing"] = int(raw.ttm_avg_rate.isna().sum())
audit["unique hosts (privacy exposure)"] = int(raw.host_id.nunique())
audit_df = pd.DataFrame({"check": audit.keys(), "count": audit.values()}); display(audit_df)
audit_df.to_csv(TAB / "t01_data_audit.csv", index=False); RESULTS["audit"] = audit

miss = (raw.isna().mean() * 100).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 5.5))
m = miss[miss > 0].head(18)[::-1]
ax.barh(m.index, m.values, color=[PAL["bad"] if v > 50 else PAL["accent"] if v > 10 else PAL["main"] for v in m.values])
ax.set_xlabel("% missing"); ax.set_title("Missing values by column (top 18)")
savefig("fig01_missingness")

# %% [markdown]
# ## 2. Exploratory data analysis

# %%
# Target distribution
y_raw = raw.ttm_avg_rate.astype(float)
sk_raw, sk_log = stats.skew(y_raw), stats.skew(np.log1p(y_raw))
print(f"skewness raw={sk_raw:.2f}  log1p={sk_log:.2f}")
print(y_raw.describe(percentiles=[.01, .25, .5, .75, .95, .99]).round(1).to_string())
RESULTS["target_skew_raw"] = float(sk_raw); RESULTS["target_skew_log"] = float(sk_log)
RESULTS["target_median"] = float(y_raw.median()); RESULTS["target_mean"] = float(y_raw.mean())
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
ax[0].hist(y_raw.clip(upper=y_raw.quantile(.99)), bins=60, color=PAL["main"]); ax[0].set_title(f"Nightly price (USD, clipped at p99)\nskew = {sk_raw:.1f}")
ax[1].hist(np.log1p(y_raw), bins=60, color=PAL["accent"]); ax[1].set_title(f"log(1 + price)\nskew = {sk_log:.2f}")
stats.probplot(np.log1p(y_raw), plot=ax[2]); ax[2].set_title("Q-Q plot of log price")
ax[2].get_lines()[0].set_markerfacecolor(PAL["main"]); ax[2].get_lines()[0].set_markersize(2)
savefig("fig02_target_distribution")

# %%
# Price by region and room type
raw["log_price"] = np.log1p(raw.ttm_avg_rate)
order = raw.groupby("geographic_zone").log_price.median().sort_values().index
fig, ax = plt.subplots(1, 2, figsize=(16, 5))
sns.boxplot(data=raw, y="geographic_zone", x="log_price", order=order, color=PAL["main"], fliersize=1, ax=ax[0]); ax[0].set_title("log price by region"); ax[0].set_ylabel("")
ro = raw.groupby("room_type").log_price.median().sort_values().index
sns.boxplot(data=raw, y="room_type", x="log_price", order=ro, color=PAL["accent"], fliersize=1, ax=ax[1]); ax[1].set_title("log price by room type"); ax[1].set_ylabel("")
savefig("fig03_price_by_region_room")
H, p = stats.kruskal(*[g.log_price.values for _, g in raw.groupby("geographic_zone")])
eta2 = (H - raw.geographic_zone.nunique() + 1) / (len(raw) - raw.geographic_zone.nunique())
print(f"Kruskal-Wallis across regions: H={H:.0f}, p={p:.2e}, eta^2={eta2:.3f}  (region explains {eta2:.0%} of rank variance)")
sh = raw.assign(superhost=raw.superhost.astype(str))
u, p2 = stats.mannwhitneyu(sh[sh.superhost == "True"].log_price, sh[sh.superhost == "False"].log_price)
print(f"Superhost vs non-superhost price: Mann-Whitney p={p2:.2e}")
RESULTS["kruskal_region_eta2"] = float(eta2)

# %%
# Correlation with price
num_eda = ["guests", "bedrooms", "beds", "baths", "photos_count", "num_reviews", "rating_overall", "rating_value", "rating_location",
           "min_nights", "cleaning_fee", "extra_guest_fee", "distance_from_city_center", "city_population"]
eda = raw[num_eda + ["log_price"]].apply(pd.to_numeric, errors="coerce")
corr = eda.corr(method="spearman")
fig, ax = plt.subplots(figsize=(10.5, 8.5))
sns.heatmap(corr, cmap="vlag", center=0, annot=True, fmt=".2f", annot_kws={"size": 7}, cbar_kws={"shrink": .7}, ax=ax)
ax.set_title("Spearman correlation (numeric features vs log price)"); savefig("fig04_correlation")
top = corr["log_price"].drop("log_price").abs().sort_values(ascending=False).head(8)
print("Strongest Spearman |rho| with log price:\n", top.round(3).to_string())
hi = corr.abs().where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack().sort_values(ascending=False)
print("\nMost collinear feature pairs (multicollinearity -> motivates Ridge / trees):\n", hi.head(5).round(2).to_string())
RESULTS["top_corr"] = top.round(3).to_dict()

# %%
# Price against key drivers
fig, ax = plt.subplots(2, 2, figsize=(14, 9))
def binned(x, ax_, label, q=None, color=PAL["main"]):
    d = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"), "y": raw.log_price}).dropna()
    d["b"] = pd.qcut(d.x, q, duplicates="drop") if q else d.x
    g = d.groupby("b", observed=True).y.agg(["median", lambda s: s.quantile(.25), lambda s: s.quantile(.75)])
    xs = np.arange(len(g)); ax_.plot(xs, g["median"], "-o", color=color); ax_.fill_between(xs, g.iloc[:, 1], g.iloc[:, 2], alpha=.2, color=color)
    ax_.set_xticks(xs[::max(1, len(xs)//6)]); ax_.set_xticklabels([str(i) if q is None else f"{i.mid:.1f}" for i in g.index[::max(1, len(xs)//6)]]); ax_.set_xlabel(label); ax_.set_ylabel("log price (median, IQR)")
binned(raw.bedrooms.clip(upper=8), ax[0, 0], "bedrooms (capped at 8)")
binned(raw.distance_from_city_center, ax[0, 1], "distance from centre (km, deciles)", q=10, color=PAL["accent"])
binned(raw.amenities.fillna("").str.count(",") + 1, ax[1, 0], "number of amenities (deciles)", q=10, color=PAL["good"])
binned(raw.rating_overall, ax[1, 1], "overall rating (deciles)", q=10, color=PAL["grey"])
fig.suptitle("Price vs key drivers – monotone but non-linear, with wide spread", y=1.0); savefig("fig05_drivers")

# %%
# Outlier analysis
q1, q3 = raw.log_price.quantile([.25, .75]); iqr = q3 - q1
lo, hi_ = q1 - 1.5 * iqr, q3 + 1.5 * iqr; hi3 = q3 + 3 * iqr
n_iqr = int(((raw.log_price < lo) | (raw.log_price > hi_)).sum()); n_ext = int((raw.log_price > hi3).sum())
z = np.abs(stats.zscore(raw.log_price)); n_z3 = int((z > 3).sum())
print(f"Outliers on log price: IQR 1.5x rule={n_iqr} ({n_iqr/len(raw):.1%}), extreme (3x IQR)={n_ext}, |z|>3={n_z3}")
print("Highest nightly prices (USD):", raw.ttm_avg_rate.nlargest(5).round(0).tolist())
RESULTS["outliers"] = {"iqr15": n_iqr, "iqr3_upper": n_ext, "z3": n_z3}
print("Decision: keep them. After the log transform the tail is moderate and genuine (luxury villas); they are down-weighted by "
      "the log scale, and we test the impact with a sensitivity analysis in section 9.")
# %% [markdown]
# ## 3. Data cleaning

# %%
# Remove invalid rows, personal data and leaky columns
df = raw.loc[~bad_cancel].copy()
RESULTS["rows_dropped_bad"] = int(audit["rows with impossible cancellation_policy (column-shifted)"])
_bad_t = df.ttm_avg_rate.isna() | (df.ttm_avg_rate <= 0)
print(f"rows dropped for a missing/non-positive target: {int(_bad_t.sum())}"); RESULTS["rows_dropped_target"] = int(_bad_t.sum())
df = df.loc[~_bad_t].copy()
numeric_raw = ["photos_count", "guests", "bedrooms", "beds", "baths", "min_nights", "cleaning_fee", "extra_guest_fee", "num_reviews",
               "rating_overall", "rating_accuracy", "rating_checkin", "rating_cleanliness", "rating_communication", "rating_location",
               "rating_value", "distance_from_city_center", "city_population", "latitude", "longitude"]
for c in numeric_raw: df[c] = pd.to_numeric(df[c], errors="coerce")
clip_rules = {"bedrooms": (0, 10), "beds": (0, 20), "baths": (0, 10), "guests": (1, 16), "min_nights": (1, 365),
              "cleaning_fee": (0, 1000), "extra_guest_fee": (0, 500)}
n_clipped = {k: int(((df[k] < lo_) | (df[k] > hi__)).sum()) for k, (lo_, hi__) in clip_rules.items()}
for k, (lo_, hi__) in clip_rules.items(): df[k] = df[k].clip(lo_, hi__)
for c in [c for c in numeric_raw if c.startswith("rating_")]: df[c] = df[c].clip(0, 5)
print("values clipped by domain rules:", n_clipped)

LEAK_COLS = [c for c in df.columns if c.startswith(("ttm_", "l90d_"))]
leak_df = df[["l90d_avg_rate", "ttm_revpar", "l90d_revpar", "ttm_occupancy"]].copy()
y_usd = df["ttm_avg_rate"].astype(float).values
y = np.log1p(y_usd)

# %% [markdown]
# ## 4. Feature engineering

# %%
# Amenity, text and ratio features
am = df.amenities.fillna("")
df["amenities"] = am
df["amenity_count"] = am.apply(lambda s: 0 if s == "" else s.count(",") + 1)
nm = df.listing_name.fillna("").str.lower()
df["name_len"] = nm.str.len()
df["kw_luxury"] = nm.str.contains(r"luxur|penthouse|premium|boutique|exclusive|designer").astype(int)
df["kw_view_beach"] = nm.str.contains(r"view|beach|sea|ocean|lake|rooftop|terrace|balcon").astype(int)
df["kw_central"] = nm.str.contains(r"central|center|centre|downtown|heart of|old town|city").astype(int)
df["kw_studio"] = nm.str.contains(r"studio|cozy|cosy|room").astype(int)
df["guests_per_bedroom"] = df.guests / df.bedrooms.clip(lower=1)
df["beds_per_guest"] = df.beds / df.guests
df["baths_per_bedroom"] = df.baths / df.bedrooms.clip(lower=1)
for src, dst in [("distance_from_city_center", "dist_log"), ("city_population", "city_pop_log"), ("cleaning_fee", "cleaning_fee_log"),
                 ("extra_guest_fee", "extra_fee_log"), ("num_reviews", "reviews_log"), ("min_nights", "min_nights_log")]:
    df[dst] = np.log1p(df[src])
df["has_registration"] = df.registration.astype(str).str.lower().eq("true").astype(int)
df["has_cohost"] = df.cohost_ids.notna().astype(int)
share = df.listing_type.value_counts(normalize=True); keep_t = share[share >= 0.01].index
df["listing_type_grp"] = df.listing_type.where(df.listing_type.isin(keep_t), "Other")
df["cancel_grp"] = df.cancellation_policy.where(df.cancellation_policy.isin(["Flexible", "Moderate", "Firm", "Strict"]), "Other")
for c in ["superhost", "instant_book", "professional_management"]:
    df[c] = df[c].astype(str).replace({"nan": "unknown", "True": "yes", "False": "no"})

NUM = ["guests", "bedrooms", "beds", "baths", "photos_count", "reviews_log", "rating_overall", "rating_accuracy", "rating_checkin",
       "rating_cleanliness", "rating_communication", "rating_location", "rating_value", "min_nights_log", "cleaning_fee_log", "extra_fee_log",
       "dist_log", "city_pop_log", "amenity_count", "name_len", "kw_luxury", "kw_view_beach", "kw_central", "kw_studio",
       "guests_per_bedroom", "beds_per_guest", "baths_per_bedroom", "has_registration", "has_cohost"]
CAT = ["room_type", "listing_type_grp", "cancel_grp", "superhost", "instant_book", "professional_management", "geographic_zone"]
TE_COLS = ["city", "country"]
TXT = "amenities"
FEATURES = NUM + CAT + TE_COLS + [TXT]
X = df[FEATURES].copy(); X[NUM] = X[NUM].astype(float); groups = df.country.values
print(f"model matrix: {X.shape[0]} rows x {len(FEATURES)} raw inputs "
      f"({len(NUM)} numeric, {len(CAT)} categorical, {len(TE_COLS)} target-encoded, 1 text)")
print("dropped for privacy:", ["host_id", "host_name", "cohost_*", "listing_name", "cover_photo_url", "listing_id", "latitude", "longitude"])
print("dropped as leakage :", len(LEAK_COLS), "ttm_*/l90d_* columns")
RESULTS["n_model_rows"] = int(len(X)); RESULTS["n_raw_inputs"] = len(FEATURES); RESULTS["n_leak_cols"] = len(LEAK_COLS)

# %% [markdown]
# ## 5. Train/test split and preprocessing

# %%
# Split and preprocessing pipelines
from sklearn.model_selection import train_test_split, KFold, RepeatedKFold, GroupKFold, cross_validate, RandomizedSearchCV, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, TargetEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

idx_tr, idx_te = train_test_split(np.arange(len(X)), test_size=0.2, random_state=SEED, stratify=df.geographic_zone)
X_tr, X_te, y_tr, y_te = X.iloc[idx_tr], X.iloc[idx_te], y[idx_tr], y[idx_te]
g_tr = groups[idx_tr]; usd_te = y_usd[idx_te]
print(f"train {X_tr.shape[0]:,} | test {X_te.shape[0]:,}")
RESULTS["n_train"], RESULTS["n_test"] = int(len(X_tr)), int(len(X_te))

def make_prep(scale: bool):
    sc = lambda: StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", sc())]), NUM),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01, sparse_output=False), CAT),
        ("te", Pipeline([("te", TargetEncoder(target_type="continuous", random_state=SEED)), ("sc", sc())]), TE_COLS),
        ("txt", CountVectorizer(token_pattern=r"[^,]+", lowercase=False, binary=True, max_features=30), TXT)],
        sparse_threshold=0)

def build(name, **kw):
    if name == "Dummy (median)":      return Pipeline([("prep", make_prep(False)), ("m", DummyRegressor(strategy="median"))])
    if name == "Linear Regression":   return Pipeline([("prep", make_prep(True)), ("m", LinearRegression())])
    if name == "Ridge":               return Pipeline([("prep", make_prep(True)), ("m", Ridge(alpha=kw.get("alpha", 10.0)))])
    if name == "SVR (RBF)":           return Pipeline([("prep", make_prep(True)), ("m", SVR(kernel="rbf", C=kw.get("C", 3.0), epsilon=kw.get("epsilon", 0.1), gamma=kw.get("gamma", "scale")))])
    if name == "Random Forest":       return Pipeline([("prep", make_prep(False)), ("m", RandomForestRegressor(n_estimators=kw.get("n_estimators", 100), max_features=kw.get("max_features", 0.33), min_samples_leaf=kw.get("min_samples_leaf", 2), max_depth=kw.get("max_depth", None), max_samples=kw.get("max_samples", 0.6), n_jobs=-1, random_state=SEED))])
    if name == "HistGradientBoosting": return Pipeline([("prep", make_prep(False)), ("m", HistGradientBoostingRegressor(random_state=SEED, **kw))])
    raise ValueError(name)

# %% [markdown]
# ### 5.1 Multicollinearity check (VIF)

# %%
# Variance inflation factors
from statsmodels.stats.outliers_influence import variance_inflation_factor
vif_cols = ["guests", "bedrooms", "beds", "baths", "amenity_count", "dist_log", "rating_overall", "rating_value", "rating_accuracy", "rating_cleanliness"]
V = X_tr[vif_cols].fillna(X_tr[vif_cols].median()); V = (V - V.mean()) / V.std()
vif = pd.Series([variance_inflation_factor(V.values, i) for i in range(V.shape[1])], index=vif_cols).sort_values(ascending=False)
display(vif.round(2).to_frame("VIF")); vif.round(2).to_csv(TAB / "t03_vif.csv")
print("VIF above 5 shows strong collinearity, so regularised models are used.")
RESULTS["vif_max"] = float(vif.max()); RESULTS["vif_top"] = vif.round(2).head(4).to_dict()

# %% [markdown]
# ## 6. Baseline models with 5-fold cross-validation

# %%
# Cross-validated baseline comparison
cv5 = KFold(n_splits=5, shuffle=True, random_state=SEED)
SC = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}
SVR_N = 3000 if QUICK else 8000
sub_idx = np.random.RandomState(SEED).choice(len(X_tr), min(SVR_N, len(X_tr)), replace=False)

def run_cv(name, model, Xa, ya, cv=cv5):
    t0 = time.time(); r = cross_validate(model, Xa, ya, cv=cv, scoring=SC, return_train_score=True, n_jobs=1)
    return {"model": name, "n_train": len(Xa), "RMSE": -r["test_rmse"].mean(), "RMSE_sd": r["test_rmse"].std(), "MAE": -r["test_mae"].mean(),
            "MAE_sd": r["test_mae"].std(), "R2": r["test_r2"].mean(), "R2_sd": r["test_r2"].std(), "train_R2": r["train_r2"].mean(),
            "overfit_gap": r["train_r2"].mean() - r["test_r2"].mean(), "secs": time.time() - t0}

rows = []
for name in ["Dummy (median)", "Linear Regression", "Ridge", "SVR (RBF)", "Random Forest", "HistGradientBoosting"]:
    Xa, ya = (X_tr.iloc[sub_idx], y_tr[sub_idx]) if name == "SVR (RBF)" else (X_tr, y_tr)
    rows.append(run_cv(name, build(name) if name != "HistGradientBoosting" else build(name), Xa, ya)); print(f"  done {name}: R2={rows[-1]['R2']:.3f}  RMSE={rows[-1]['RMSE']:.3f}  ({rows[-1]['secs']:.0f}s)")
cv_base = pd.DataFrame(rows).set_index("model"); display(cv_base.round(4)); cv_base.round(5).to_csv(TAB / "t02_cv_baseline.csv")
RESULTS["cv_baseline"] = cv_base[["RMSE", "MAE", "R2", "overfit_gap"]].round(4).to_dict("index")

fig, ax = plt.subplots(1, 2, figsize=(15, 4.8)); d = cv_base.drop("Dummy (median)")
ax[0].barh(d.index, d.RMSE, xerr=d.RMSE_sd, color=PAL["main"]); ax[0].axvline(cv_base.loc["Dummy (median)", "RMSE"], ls="--", c=PAL["grey"]); ax[0].set_title("5-fold CV RMSE (log scale) – lower is better\n(dashed = median-predictor baseline)")
ax[1].barh(d.index, d.R2, xerr=d.R2_sd, color=PAL["accent"]); ax[1].set_xlim(0, 1); ax[1].set_title("5-fold CV R² – higher is better")
savefig("fig06_cv_baseline")
# %% [markdown]
# ## 7. Feature selection

# %%
# RFECV, RFE and mutual information
from sklearn.feature_selection import RFE, RFECV, mutual_info_regression
prep_s = make_prep(True).fit(X_tr, y_tr)
Xp = prep_s.transform(X_tr); fnames = np.array([n.split("__", 1)[1] if "__" in n else n for n in prep_s.get_feature_names_out()])
print("preprocessed feature matrix:", Xp.shape)
RESULTS["n_features_after_prep"] = int(Xp.shape[1])
rs = np.random.RandomState(SEED); samp = rs.choice(len(Xp), min(12000, len(Xp)) if not QUICK else 3000, replace=False)

t0 = time.time()
mi = mutual_info_regression(Xp[samp], y_tr[samp], random_state=SEED, n_neighbors=5)
mi_s = pd.Series(mi, index=fnames).sort_values(ascending=False)
print(f"MI done {time.time()-t0:.0f}s; top 10:\n", mi_s.head(10).round(3).to_string())

t0 = time.time()
rfecv = RFECV(Ridge(alpha=10), step=3, cv=KFold(5, shuffle=True, random_state=SEED), scoring="neg_root_mean_squared_error",
              min_features_to_select=10, n_jobs=1).fit(Xp, y_tr)
k_opt = int(rfecv.n_features_)
cr = rfecv.cv_results_
nf = np.array(cr["n_features"]) if "n_features" in cr else np.arange(len(cr["mean_test_score"]))
curve = pd.DataFrame({"n_features": nf, "rmse": -np.array(cr["mean_test_score"])}).sort_values("n_features")
print(f"RFECV(Ridge): optimum = {k_opt} of {Xp.shape[1]} features ({time.time()-t0:.0f}s)")
mask_ridge = rfecv.support_
best_rmse = curve.rmse.min(); k_c = int(max(10, curve[curve.rmse <= best_rmse * 1.01].n_features.min()))
order = np.argsort(rfecv.ranking_, kind="stable"); mask_ridge_c = np.zeros(Xp.shape[1], bool); mask_ridge_c[order[:k_c]] = True
print(f"Compact model: smallest k within 1% of the best CV RMSE = {k_c} features (full optimum k = {k_opt})")

t0 = time.time()
rfe_rf = RFE(RandomForestRegressor(n_estimators=60, max_depth=14, max_features=0.5, n_jobs=-1, random_state=SEED),
             n_features_to_select=k_c, step=8).fit(Xp[samp], y_tr[samp])
mask_rf = rfe_rf.support_
print(f"RFE(RandomForest) done ({time.time()-t0:.0f}s)")
mask_mi = np.isin(fnames, mi_s.head(k_c).index)
jac = lambda a, b: (a & b).sum() / (a | b).sum()
print(f"Agreement (Jaccard) Ridge-RFE vs RF-RFE: {jac(mask_ridge, mask_rf):.2f} | Ridge-RFE vs MI: {jac(mask_ridge, mask_mi):.2f}")

fig, ax = plt.subplots(1, 2, figsize=(15, 5))
ax[0].plot(curve.n_features, curve.rmse, "-o", color=PAL["main"], ms=3); ax[0].axvline(k_opt, ls="--", c=PAL["accent"]); ax[0].axvline(k_c, ls=":", c=PAL["good"]); ax[0].set_xlabel("number of features kept"); ax[0].set_ylabel("CV RMSE (log)")
ax[0].set_title(f"RFECV (Ridge): optimum = {k_opt} (dashed); within 1% at k = {k_c} (dotted)")
imp = pd.Series(rfe_rf.estimator_.feature_importances_, index=fnames[mask_rf]).sort_values().tail(15)
ax[1].barh(imp.index, imp.values, color=PAL["accent"]); ax[1].set_title("RFE-Random Forest: top-15 surviving features (importance)")
savefig("fig07_feature_selection")

# %%
# Compare feature subsets
def hgb_cv(mask):
    r = cross_validate(HistGradientBoostingRegressor(random_state=SEED), Xp[:, mask], y_tr, cv=KFold(3, shuffle=True, random_state=SEED),
                       scoring=SC, n_jobs=1)
    return -r["test_rmse"].mean(), -r["test_mae"].mean(), r["test_r2"].mean()
subsets = {"All features": np.ones(Xp.shape[1], bool), f"RFE-Ridge optimum (k={k_opt})": mask_ridge, f"RFE-Ridge compact (k={k_c})": mask_ridge_c,
           f"RFE-RandomForest (k={k_c})": mask_rf, f"Mutual-information top-{k_c}": mask_mi, "Top-20 by MI": np.isin(fnames, mi_s.head(20).index)}
fs_rows = []
for nme, mk in subsets.items():
    a, b, c = hgb_cv(mk); fs_rows.append({"feature set": nme, "n_features": int(mk.sum()), "RMSE": a, "MAE": b, "R2": c}); print("  ", nme, round(c, 4))
fs_df = pd.DataFrame(fs_rows).set_index("feature set"); display(fs_df.round(4)); fs_df.round(5).to_csv(TAB / "t04_feature_selection.csv")
RESULTS["feature_selection"] = fs_df.round(4).to_dict("index"); RESULTS["k_opt"] = k_opt; RESULTS["k_compact"] = k_c; RESULTS["n_curve"] = curve.round(4).to_dict("list")
RESULTS["top_mi"] = mi_s.head(10).round(3).to_dict()
RESULTS["top_rfe_rf"] = imp.sort_values(ascending=False).head(8).round(3).to_dict()
dropped = fnames[~mask_ridge_c]; print("Examples dropped by the compact RFE-Ridge set:", list(dropped[:15]))
RESULTS["dropped_examples"] = list(dropped[:15])

# %% [markdown]
# ## 8. Hyperparameter tuning

# %%
# Grid and randomized search
from scipy.stats import loguniform
tuned, best_params, tune_secs = {}, {}, {}
def tune(name, search, Xa, ya):
    t0 = time.time(); search.fit(Xa, ya); tuned[name] = search.best_estimator_
    best_params[name] = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in search.best_params_.items()}
    tune_secs[name] = time.time() - t0; print(f"{name}: best CV RMSE={-search.best_score_:.4f}  params={best_params[name]}  ({tune_secs[name]:.0f}s)")

tune("Ridge", GridSearchCV(build("Ridge"), {"m__alpha": np.logspace(-1, 3, 9)}, cv=cv5, scoring=SC["rmse"], n_jobs=1), X_tr, y_tr)
svr_grid = {"m__C": [1, 3, 10], "m__gamma": ["scale", 0.003], "m__epsilon": [0.05, 0.2]} if not QUICK else {"m__C": [1, 3], "m__gamma": ["scale"]}
tune("SVR (RBF)", GridSearchCV(build("SVR (RBF)"), svr_grid, cv=KFold(3, shuffle=True, random_state=SEED), scoring=SC["rmse"], n_jobs=1), X_tr.iloc[sub_idx], y_tr[sub_idx])

rf_idx = np.random.RandomState(SEED + 1).choice(len(X_tr), min(12000 if not QUICK else 3000, len(X_tr)), replace=False)
rf_dist = {"m__n_estimators": [100, 150, 250], "m__max_depth": [10, 16, 24, None], "m__min_samples_leaf": [1, 2, 4, 8],
           "m__max_features": [0.2, 0.33, 0.5], "m__max_samples": [0.5, 0.7]}
rf_search = RandomizedSearchCV(build("Random Forest"), rf_dist, n_iter=6 if not QUICK else 3, cv=KFold(3, shuffle=True, random_state=SEED),
                               scoring=SC["rmse"], random_state=SEED, n_jobs=1, refit=False)
t0 = time.time(); rf_search.fit(X_tr.iloc[rf_idx], y_tr[rf_idx])
best_params["Random Forest"] = {k.replace("m__", ""): v for k, v in rf_search.best_params_.items()}
tuned["Random Forest"] = build("Random Forest", **best_params["Random Forest"]).fit(X_tr, y_tr)
tune_secs["Random Forest"] = time.time() - t0; print("Random Forest: best CV RMSE (subsample) =", round(-rf_search.best_score_, 4), best_params["Random Forest"], f"({tune_secs['Random Forest']:.0f}s)")

hgb_dist = {"m__learning_rate": loguniform(0.03, 0.25), "m__max_iter": [200, 400, 700], "m__max_leaf_nodes": [15, 31, 63],
            "m__min_samples_leaf": [10, 20, 50, 100], "m__l2_regularization": [0, 0.1, 1, 10], "m__max_features": [0.5, 0.8, 1.0]}
tune("HistGradientBoosting", RandomizedSearchCV(build("HistGradientBoosting", early_stopping=True, n_iter_no_change=20), hgb_dist,
     n_iter=10 if not QUICK else 4, cv=KFold(3, shuffle=True, random_state=SEED), scoring=SC["rmse"], random_state=SEED, n_jobs=1), X_tr, y_tr)
tuned["Linear Regression"] = build("Linear Regression").fit(X_tr, y_tr)
RESULTS["best_params"] = {k: {kk: (vv if not isinstance(vv, (np.integer,)) else int(vv)) for kk, vv in v.items()} for k, v in best_params.items()}
RESULTS["tune_secs"] = {k: round(v) for k, v in tune_secs.items()}

# %%
# Tuning gain
rows = []
for name in ["Linear Regression", "Ridge", "SVR (RBF)", "Random Forest", "HistGradientBoosting"]:
    Xa, ya = (X_tr.iloc[sub_idx], y_tr[sub_idx]) if name == "SVR (RBF)" else (X_tr, y_tr)
    rows.append(run_cv(name, tuned[name], Xa, ya)); print("  ", name, round(rows[-1]["R2"], 4))
cv_tuned = pd.DataFrame(rows).set_index("model")
cmp_ = pd.DataFrame({"RMSE untuned": cv_base.RMSE, "RMSE tuned": cv_tuned.RMSE, "R2 untuned": cv_base.R2, "R2 tuned": cv_tuned.R2}).dropna()
cmp_["RMSE gain %"] = 100 * (cmp_["RMSE untuned"] - cmp_["RMSE tuned"]) / cmp_["RMSE untuned"]
display(cmp_.round(4)); cmp_.round(5).to_csv(TAB / "t05_tuning_gain.csv"); cv_tuned.round(5).to_csv(TAB / "t05b_cv_tuned.csv")
RESULTS["tuning_gain"] = cmp_.round(4).to_dict("index"); RESULTS["cv_tuned"] = cv_tuned[["RMSE", "MAE", "R2", "overfit_gap"]].round(4).to_dict("index")
fig, ax = plt.subplots(figsize=(9.5, 4.8)); w = .38; xs = np.arange(len(cmp_))
ax.bar(xs - w/2, cmp_["R2 untuned"], w, label="default hyper-parameters", color=PAL["grey"]); ax.bar(xs + w/2, cmp_["R2 tuned"], w, label="tuned", color=PAL["main"])
ax.set_xticks(xs); ax.set_xticklabels(cmp_.index, rotation=15); ax.set_ylabel("5-fold CV R²"); ax.set_ylim(cmp_[["R2 untuned", "R2 tuned"]].min().min() - .05, 1); ax.legend(); ax.set_title("Effect of hyper-parameter tuning")
savefig("fig08_tuning_gain")

# %%
# Corrected resampled t-test
rep = RepeatedKFold(n_splits=5, n_repeats=2, random_state=SEED)
sc_rmse = {}
for name in ["HistGradientBoosting", "Random Forest", "Ridge"]:
    r = cross_validate(tuned[name], X_tr, y_tr, cv=rep, scoring=SC["rmse"], n_jobs=1); sc_rmse[name] = -r["test_score"]
def nb_test(a, b, n_train, n_test):
    d = a - b; k = len(d); t = d.mean() / np.sqrt((1 / k + n_test / n_train) * d.var(ddof=1)); return d.mean(), t, 2 * stats.t.sf(abs(t), k - 1)
n_tr_f, n_te_f = int(len(X_tr) * .8), int(len(X_tr) * .2); tests = []
for a, b in [("HistGradientBoosting", "Random Forest"), ("HistGradientBoosting", "Ridge"), ("Random Forest", "Ridge")]:
    dm, t, p = nb_test(sc_rmse[a], sc_rmse[b], n_tr_f, n_te_f); tests.append({"A": a, "B": b, "mean RMSE diff (A-B)": dm, "t": t, "p-value": p})
tests = pd.DataFrame(tests); display(tests.round(5)); tests.round(6).to_csv(TAB / "t06_significance.csv", index=False); RESULTS["sig_tests"] = tests.round(6).to_dict("records")
# %% [markdown]
# ## 9. Hold-out test evaluation

# %%
# Hold-out metrics
test_rows = {}
def holdout(name, model):
    p = model.predict(X_te); pu = np.expm1(p); ape = np.abs(pu - usd_te) / usd_te
    return {"RMSE (log)": float(np.sqrt(mean_squared_error(y_te, p))), "MAE (log)": float(mean_absolute_error(y_te, p)), "R2 (log)": float(r2_score(y_te, p)),
            "MAE (USD)": float(np.mean(np.abs(pu - usd_te))), "RMSE (USD)": float(np.sqrt(np.mean((pu - usd_te) ** 2))), "MdAPE %": float(100 * np.median(ape)),
            "within ±20 %": float(100 * np.mean(ape <= .2)), "within ±30 %": float(100 * np.mean(ape <= .3))}, p
preds = {}
dummy = build("Dummy (median)").fit(X_tr, y_tr)
for nm, mdl in [("Dummy (median)", dummy)] + [(k, tuned[k]) for k in ["Linear Regression", "Ridge", "SVR (RBF)", "Random Forest", "HistGradientBoosting"]]:
    test_rows[nm], preds[nm] = holdout(nm, mdl)
best_name = cv_tuned.RMSE.idxmin(); best = tuned[best_name]
print("Model selected by cross-validation:", best_name)
test_df = pd.DataFrame(test_rows).T; display(test_df.round(3)); test_df.round(4).to_csv(TAB / "t07_holdout_metrics.csv")
RESULTS["best_model"] = best_name; RESULTS["holdout"] = test_df.round(4).to_dict("index")
cvR2, teR2 = cv_tuned.loc[best_name, "R2"], test_df.loc[best_name, "R2 (log)"]
print(f"CV R² = {cvR2:.4f}  vs  hold-out R² = {teR2:.4f}  (difference {teR2 - cvR2:+.4f})")

# %%
# Residual diagnostics
pb = preds[best_name]; res = y_te - pb
fig, ax = plt.subplots(2, 2, figsize=(14, 10.5))
ticks = np.log1p([10, 30, 100, 300, 1000, 3000]); tl = ["$10", "$30", "$100", "$300", "$1k", "$3k"]
hb = ax[0, 0].hexbin(y_te, pb, gridsize=45, cmap="Blues", mincnt=1, bins="log"); ax[0, 0].plot([2, 8], [2, 8], "r--", lw=1)
ax[0, 0].set_xticks(ticks); ax[0, 0].set_xticklabels(tl); ax[0, 0].set_yticks(ticks); ax[0, 0].set_yticklabels(tl); ax[0, 0].set_xlabel("actual nightly price"); ax[0, 0].set_ylabel("predicted"); ax[0, 0].set_title(f"{best_name}: predicted vs actual (hold-out)")
ax[0, 1].hexbin(pb, res, gridsize=45, cmap="Oranges", mincnt=1, bins="log"); ax[0, 1].axhline(0, c="k", lw=1); ax[0, 1].set_xlabel("predicted log price"); ax[0, 1].set_ylabel("residual"); ax[0, 1].set_title("Residuals vs fitted (funnel = heteroscedasticity)")
ax[1, 0].hist(res, bins=60, color=PAL["main"]); ax[1, 0].set_title(f"Residual distribution (skew = {stats.skew(res):.2f}, kurtosis = {stats.kurtosis(res):.1f})"); ax[1, 0].set_xlabel("residual (log scale)")
dec = pd.qcut(pd.Series(y_te), 10, labels=False); bias_dec = pd.Series(res).groupby(dec.values).mean()
ax[1, 1].bar(bias_dec.index + 1, bias_dec.values, color=[PAL["bad"] if v > 0 else PAL["main"] for v in bias_dec.values]); ax[1, 1].axhline(0, c="k", lw=1)
ax[1, 1].set_xlabel("actual-price decile (1 = cheapest)"); ax[1, 1].set_ylabel("mean residual"); ax[1, 1].set_title("Regression to the mean: cheap listings over-, luxury under-predicted")
savefig("fig09_diagnostics")
RESULTS["resid_skew"] = float(stats.skew(res)); RESULTS["bias_decile1"] = float(bias_dec.iloc[0]); RESULTS["bias_decile10"] = float(bias_dec.iloc[-1])
sh_p = stats.shapiro(res[:5000]); bp_corr = stats.spearmanr(np.abs(res), pb)
print(f"Shapiro-Wilk on residuals p={sh_p.pvalue:.2e} (non-normal tails) | Spearman(|resid|, fitted)={bp_corr.statistic:.3f} (heteroscedasticity)")

# %%
# Model comparison on the hold-out set
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6)); d = test_df.drop("Dummy (median)")
for a, col, c in zip(ax, ["R2 (log)", "MdAPE %", "MAE (USD)"], [PAL["main"], PAL["accent"], PAL["good"]]):
    s = d[col].sort_values(ascending=(col != "R2 (log)")); a.barh(s.index, s.values, color=c); a.set_title(col + (" – higher is better" if col == "R2 (log)" else " – lower is better"))
    for i, v in enumerate(s.values): a.text(v, i, f" {v:.2f}" if col != "MAE (USD)" else f" ${v:.0f}", va="center", fontsize=9)
savefig("fig10_model_comparison_holdout")

# %% [markdown]
# ## 10. Critical evaluation
# ### 10.1 Learning curve

# %%
# Learning curve
from sklearn.model_selection import learning_curve
from sklearn.base import clone
sizes, trs, vas = learning_curve(clone(best), X_tr, y_tr, train_sizes=[.1, .25, .5, .75, 1.0], cv=KFold(3, shuffle=True, random_state=SEED), scoring="r2", n_jobs=1)
fig, ax = plt.subplots(figsize=(8, 4.8)); ax.plot(sizes, trs.mean(1), "-o", c=PAL["grey"], label="training R²"); ax.plot(sizes, vas.mean(1), "-o", c=PAL["main"], label="validation R²")
ax.fill_between(sizes, vas.mean(1) - vas.std(1), vas.mean(1) + vas.std(1), alpha=.2, color=PAL["main"]); ax.set_xlabel("training examples"); ax.set_ylabel("R²"); ax.legend(); ax.set_title("Learning curve – validation R² still rising → data/feature-limited")
savefig("fig11_learning_curve"); RESULTS["learning_curve"] = {"sizes": sizes.tolist(), "val_r2": vas.mean(1).round(4).tolist(), "train_r2": trs.mean(1).round(4).tolist()}

# %% [markdown]
# ### 10.2 Unseen-country cross-validation

# %%
# Random vs grouped-by-country CV
gkf = GroupKFold(n_splits=5); rows = []
for name in ["Ridge", best_name] if best_name != "Ridge" else ["Ridge"]:
    r_rand = cross_validate(tuned[name], X_tr, y_tr, cv=cv5, scoring=SC, n_jobs=1)
    r_grp = cross_validate(tuned[name], X_tr, y_tr, cv=gkf, groups=g_tr, scoring=SC, n_jobs=1)
    rows.append({"model": name, "R2 random CV": r_rand["test_r2"].mean(), "R2 unseen-country CV": r_grp["test_r2"].mean(),
                 "RMSE random": -r_rand["test_rmse"].mean(), "RMSE unseen-country": -r_grp["test_rmse"].mean()})
grp = pd.DataFrame(rows).set_index("model"); grp["R2 drop"] = grp["R2 random CV"] - grp["R2 unseen-country CV"]
display(grp.round(4)); grp.round(5).to_csv(TAB / "t08_unseen_country_cv.csv"); RESULTS["unseen_country"] = grp.round(4).to_dict("index")

# %% [markdown]
# ### 10.3 Error analysis by region and room type

# %%
# Error by region, room type and country
aud = pd.DataFrame({"zone": df.geographic_zone.values[idx_te], "room": df.room_type.values[idx_te], "country": df.country.values[idx_te],
                    "ape": np.abs(np.expm1(pb) - usd_te) / usd_te, "res": res, "true_usd": usd_te})
def agg(g): return pd.Series({"n": len(g), "MdAPE %": 100 * g.ape.median(), "mean residual (log)": g.res.mean(), "MAE log": g.res.abs().mean()})
by_zone = aud.groupby("zone").apply(agg).sort_values("MdAPE %"); by_room = aud.groupby("room").apply(agg)
by_ctry = aud.groupby("country").apply(agg); by_ctry = by_ctry[by_ctry.n >= 30].sort_values("MdAPE %")
display(by_zone.round(3)); display(by_room.round(3)); print("best 3 countries:\n", by_ctry.head(3).round(2).to_string(), "\nworst 3 countries:\n", by_ctry.tail(3).round(2).to_string())
by_zone.round(4).to_csv(TAB / "t09_error_by_zone.csv"); by_room.round(4).to_csv(TAB / "t09b_error_by_room.csv"); by_ctry.round(4).to_csv(TAB / "t09c_error_by_country.csv")
RESULTS["by_zone"] = by_zone.round(3).to_dict("index"); RESULTS["by_room"] = by_room.round(3).to_dict("index")
RESULTS["worst_countries"] = by_ctry.tail(3).round(2).to_dict("index"); RESULTS["best_countries"] = by_ctry.head(3).round(2).to_dict("index")
fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
ax[0].barh(by_zone.index, by_zone["MdAPE %"], color=PAL["main"]); ax[0].set_title("Median abs. % error by region (hold-out)")
ax[1].barh(by_room.index, by_room["MdAPE %"], color=PAL["accent"]); ax[1].set_title("Median abs. % error by room type")
savefig("fig12_error_audit")

# %% [markdown]
# ### 10.4 Prediction intervals

# %%
# Quantile and conformal intervals
hp = {k.replace("m__", ""): v for k, v in best_params["HistGradientBoosting"].items()}
qlo = build("HistGradientBoosting", loss="quantile", quantile=0.05, **hp).fit(X_tr, y_tr)
qhi = build("HistGradientBoosting", loss="quantile", quantile=0.95, **hp).fit(X_tr, y_tr)
lo_q, hi_q = qlo.predict(X_te), qhi.predict(X_te); cov_q = float(np.mean((y_te >= lo_q) & (y_te <= hi_q)))
ia, ic = train_test_split(np.arange(len(X_tr)), test_size=0.2, random_state=SEED)
m_c = clone(best).fit(X_tr.iloc[ia], y_tr[ia]); cal = np.abs(y_tr[ic] - m_c.predict(X_tr.iloc[ic]))
qhat = np.quantile(cal, min(1, np.ceil((len(cal) + 1) * 0.9) / len(cal))); pc = m_c.predict(X_te); cov_c = float(np.mean(np.abs(y_te - pc) <= qhat))
print(f"Quantile-GB 90% interval: coverage = {cov_q:.1%}, median width = ×{np.exp(np.median(hi_q - lo_q)):.2f}")
print(f"Conformal 90% interval:   coverage = {cov_c:.1%}, width = ×{np.exp(2 * qhat):.2f}  (price could be ÷{np.exp(qhat):.2f} … ×{np.exp(qhat):.2f} of the point estimate)")
cov_zone = pd.Series((np.abs(y_te - pc) <= qhat)).groupby(aud.zone.values).mean().round(3); print("conformal coverage by region:\n", cov_zone.to_string())
RESULTS["intervals"] = {"quantile_cov": cov_q, "conformal_cov": cov_c, "conformal_factor": float(np.exp(qhat)), "coverage_by_zone": cov_zone.to_dict()}

# %% [markdown]
# ### 10.5 Leakage test and outlier sensitivity

# %%
# Leakage ablation and outlier sensitivity
NUM_BAK = NUM.copy()
def fit_variant(extra_cols, label):
    global NUM
    NUM = NUM_BAK + extra_cols
    Xl = X.assign(**{c: df[c].values for c in extra_cols}); m = build("HistGradientBoosting", **hp).fit(Xl.iloc[idx_tr], y_tr); p = m.predict(Xl.iloc[idx_te])
    NUM = NUM_BAK
    return {"variant": label, "R2": r2_score(y_te, p), "RMSE": float(np.sqrt(mean_squared_error(y_te, p))), "MAE": mean_absolute_error(y_te, p)}
abl = [fit_variant([], "Honest model (listing attributes only)"), fit_variant(["l90d_avg_rate"], "+ last-90-day average rate (LEAKY)"), fit_variant(["ttm_revpar"], "+ RevPAR = rate × occupancy (LEAKY)")]
abl = pd.DataFrame(abl).set_index("variant"); display(abl.round(4)); abl.round(5).to_csv(TAB / "t10_leakage_ablation.csv"); RESULTS["leakage"] = abl.round(4).to_dict("index")

keep_tr = y_tr <= np.quantile(y_tr, .99); m_trim = build("HistGradientBoosting", **hp).fit(X_tr[keep_tr], y_tr[keep_tr]); p_trim = m_trim.predict(X_te)
sens = pd.DataFrame({"trained on": ["all rows", "without top-1% prices"], "R2": [r2_score(y_te, preds["HistGradientBoosting"]), r2_score(y_te, p_trim)],
                     "MAE (log)": [mean_absolute_error(y_te, preds["HistGradientBoosting"]), mean_absolute_error(y_te, p_trim)]}).set_index("trained on")
display(sens.round(4)); RESULTS["outlier_sensitivity"] = sens.round(4).to_dict("index")

# %% [markdown]
# ## 11. Feature importance and partial dependence

# %%
# Permutation importance and partial dependence
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
ps = np.random.RandomState(SEED).choice(len(X_te), min(3000, len(X_te)), replace=False)
pi = permutation_importance(best, X_te.iloc[ps], y_te[ps], n_repeats=5, random_state=SEED, scoring="neg_root_mean_squared_error", n_jobs=1)
pim = pd.Series(pi.importances_mean, index=X_te.columns).sort_values(ascending=False); pis = pd.Series(pi.importances_std, index=X_te.columns)[pim.index]
fig, ax = plt.subplots(figsize=(9, 6)); t = pim.head(15)[::-1]; ax.barh(t.index, t.values, xerr=pis[t.index].values, color=PAL["main"]); ax.set_xlabel("increase in RMSE (log) when shuffled")
ax.set_title("Permutation importance – top 15 inputs (hold-out sample)"); savefig("fig13_permutation_importance")
RESULTS["perm_importance_top"] = pim.head(10).round(4).to_dict(); print(pim.head(10).round(4).to_string())
fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
PartialDependenceDisplay.from_estimator(best, X_te.iloc[ps], ["bedrooms", "guests", "dist_log", "amenity_count"], ax=ax, line_kw={"color": PAL["accent"]}); fig.suptitle("Partial dependence (log price)", y=1.02)
savefig("fig14_partial_dependence")

# %% [markdown]
# ## 12. Ethics and privacy
# ### 12.1 Re-identification risk

# %%
# Coordinate precision and privacy-utility trade-off
rows = []
for dec in [4, 3, 2, 1]:
    k = df.assign(a=df.latitude.round(dec), b=df.longitude.round(dec)).groupby(["a", "b"]).city.transform("size")
    rows.append({"coordinate precision (decimals)": dec, "≈ resolution": {4: "11 m", 3: "110 m", 2: "1.1 km", 1: "11 km"}[dec],
                 "% listings unique (k=1)": 100 * (k == 1).mean(), "% listings in groups k<5": 100 * (k < 5).mean()})
priv = pd.DataFrame(rows).set_index("coordinate precision (decimals)"); display(priv.round(1)); priv.round(2).to_csv(TAB / "t11_reidentification.csv"); RESULTS["privacy"] = priv.round(2).to_dict("index")
hosts_multi = (df.host_id.value_counts() > 1).mean(); print(f"Hosts appearing with >1 listing: {hosts_multi:.1%}; hosts have real names in the file: {df.host_name.notna().mean():.0%}")

def dist_variant(res_km, label):
    Xv = X.copy()
    Xv["dist_log"] = np.log1p(np.round(df.distance_from_city_center / res_km) * res_km) if res_km else 0.0
    m = build("HistGradientBoosting", **hp).fit(Xv.iloc[idx_tr], y_tr); p = m.predict(Xv.iloc[idx_te])
    return {"variant": label, "R2": r2_score(y_te, p), "MAE (log)": mean_absolute_error(y_te, p)}
pu = pd.DataFrame([{"variant": "exact distance (as used)", "R2": r2_score(y_te, preds["HistGradientBoosting"]), "MAE (log)": mean_absolute_error(y_te, preds["HistGradientBoosting"])},
                   dist_variant(1, "distance rounded to 1 km"), dist_variant(5, "distance rounded to 5 km"), dist_variant(0, "distance removed")]).set_index("variant")
display(pu.round(4)); pu.round(5).to_csv(TAB / "t12_privacy_utility.csv"); RESULTS["privacy_utility"] = pu.round(4).to_dict("index")
print("Coarser location costs little accuracy, so exact coordinates and host identifiers are not needed.")

# %% [markdown]
# ## 13. Results summary

# %%
# Save results
import sklearn, scipy, platform
RESULTS["env"] = {"python": platform.python_version(), "sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__, "seed": SEED, "quick_mode": QUICK}
save_results(); print("saved outputs/results.json;", len(list(FIG.glob('*.png'))), "figures;", len(list(TAB.glob('*.csv'))), "tables")

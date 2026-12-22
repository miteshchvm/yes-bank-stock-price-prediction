"""Build (and optionally execute) the Yes Bank capstone notebook.

Usage
-----
    python scripts/build_notebook.py            # execute the notebook end to end
    python scripts/build_notebook.py --no-exec  # only write the .ipynb source

The notebook is generated from the cells below so that the analysis is easy to
review, diff and re-run. The executed notebook is written to
``notebooks/Yes_Bank_Stock_Price_Prediction.ipynb``. Figures are saved under
``reports/figures/`` and the best model under ``models/best_model.joblib``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "Yes_Bank_Stock_Price_Prediction.ipynb"
KERNEL_NAME = "python3"

cells: list = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


# =============================================================================
# TITLE, SUMMARY, PROBLEM STATEMENT AND GUIDELINES
# =============================================================================
md(
    """
# **Project Name** - Yes Bank Stock Closing Price Prediction

### *A regression case study on 185 monthly observations (Jul-2005 to Nov-2020)*

**Module 6: Machine Learning & Generative AI with Microsoft Azure, Regression Capstone**
"""
)

md(
    """
##### **Project Type**    - Regression (Supervised Machine Learning)
##### **Contribution**    - Individual
##### **Team Member 1 -** Mitesh Chavan
"""
)

md(
    """
# **Project Summary -**

Yes Bank's share price rose for more than a decade and then lost almost all of its value in two years. This project uses 185 monthly observations (July 2005 to November 2020) of the bank's Open, High, Low and Close prices. The goal is to estimate the month-end closing price from the opening price and the trading range of the same month.

The close was ₹12.46 in July 2005, reached ₹367.90 in July 2018 and was back at ₹11.95 in July 2020, a maximum drawdown of 96.8%. The four price columns are almost perfectly correlated (Pearson r = 0.978 to 0.995). Monthly returns have fat tails (excess kurtosis 3.15, Shapiro-Wilk p < 0.001), and annualised volatility rose from 48.1% before 2018 to 82.8% from 2018 onwards. I tested three hypotheses. Opening and closing prices have a strong linear association (r = 0.978, p ≈ 1.9e-126). The average monthly return fell from +3.12% to -5.40% after 2017 (Welch p = 0.049, Mann-Whitney p = 0.010). The variance of returns increased (Levene p = 0.0006).

Raw prices drift over time and repeat each other (VIF 35 to 82), so I did not use them directly. The three features are measured relative to the month's open: high-to-open, low-to-open, and the position of the open inside the month's range (VIF 2.3 to 3.7). The model predicts the close-to-open ratio, which is multiplied by the known open to get a price in rupees. This choice matters a lot for the tree models. Trained on raw rupee prices, they have a cross-validation RMSE of about ₹37. With ratio features and a ratio target it drops to between ₹6 and ₹7. I trained on the first 148 months (to October 2017) and kept the last 37 months (November 2017 to November 2020) for testing. Tuning used TimeSeriesSplit on the training months only.

I compared Ridge regression, Random Forest and Gradient Boosting, each in a baseline and a tuned version. Ridge has the lowest cross-validation error, although plain linear regression is practically tied with it. Its scores are CV RMSE ₹4.71 and, on the test months, MAE ₹9.90, MSE ₹236.66, RMSE ₹15.38, R² 0.986 and MAPE 11.55%. It beats the simple rule "close = open" (RMSE ₹38.76) and the midpoint of the month's high and low (₹20.51). Tuning improved the cross-validation error of the Random Forest to ₹5.54 and of Gradient Boosting to ₹5.88, but on the test months they stayed behind the linear model (₹19.70 and ₹16.87).

For Ridge, low-to-open and high-to-open carry nearly all of the information. The position of the open adds very little, while the tree models do use it. The main limitation is scope. High and Low are only known when the month is over, so this is an estimate within the month and not a forecast. I also tested a real forecast that uses only earlier months. It was about as accurate as a random walk (R² 0.90 for both, RMSE ₹38.75 against ₹39.35), so the model should not be used as a trading signal. It can serve as a second opinion on a month-end price and as a way to pick out unusual months for review.
"""
)

md(
    """
# **GitHub Link -**

**Repository:** https://github.com/miteshchvm/yes-bank-stock-price-prediction

The repository contains this executed notebook, the report (Markdown, DOCX and PDF), the figures, the saved model and the slides.
"""
)

md(
    """
# **Problem Statement**

**Business context.** Yes Bank is a well-known Indian private-sector bank. From 2018 onwards it was in the news because of the fraud case involving its founder, Rana Kapoor. Regulatory action, a change of leadership and a sharp loss of market confidence followed. The monthly closing price shows how the market revalued the bank during that time.

**Objective.** Given the opening, highest and lowest price of a month, estimate the closing price of that month. The target `Close` is a continuous variable (₹ per share), so this is a supervised regression problem. The dataset has 185 monthly rows from July 2005 to November 2020 with the columns `Date`, `Open`, `High`, `Low` and `Close`.

**Scope.** Open, High and Low belong to the same month as the target. The model is useful once the month's trading range is known, for example to estimate an accrual or to check a reported month-end price. It is **not** a forecast of next month, because its inputs are not known before the month has traded. Section 7.8 tests how much harder a real forecast is.

**Who could use it.** Analysts, risk and audit teams, and finance or valuation teams could use the estimate as a quick cross-check of month-end prices and to find months where the close is unusually far from what the range suggests. The output is a point estimate with a typical error. It is not a trading recommendation.
"""
)

md(
    """
# **General Guidelines** : -

1. The code is commented, and the whole notebook runs from top to bottom without errors.
2. Every chart is followed by the three template questions: why this chart, what it shows, and what it means for the business.
3. The random seeds are fixed, the dataset is in `data/`, the reusable modelling code is in `src/yes_bank_pipeline.py`, and the figures are saved in `reports/figures/`.
4. Exploration and modelling are kept apart. The exploration may use `Close`, returns and era labels. The models see only the same month's Open, High and Low, and they learn the close-to-open ratio.
5. The template has sections on class imbalance and text preprocessing. This is a regression project without text columns, so I marked those sections as not applicable and explained why.
"""
)

md(
    """
# ***Let's Begin !***

## ***1. Know Your Data***
"""
)

md("### Import Libraries")
code(
    r'''
# Import Libraries
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from IPython.display import display
from matplotlib.lines import Line2D
from scipy import stats
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    TimeSeriesSplit,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore", category=FutureWarning)

# --- Resolve project paths (works from the project root or from notebooks/) ---
CWD = Path.cwd().resolve()
PROJECT_ROOT = CWD if (CWD / "reports").exists() else CWD.parent
if not (PROJECT_ROOT / "data" / "yes_bank_stock_prices.csv").exists():
    for candidate in [CWD, *CWD.parents]:
        if (candidate / "data" / "yes_bank_stock_prices.csv").exists():
            PROJECT_ROOT = candidate
            break
DATA_PATH = PROJECT_ROOT / "data" / "yes_bank_stock_prices.csv"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
MODEL_DIR = PROJECT_ROOT / "models"
SRC_DIR = PROJECT_ROOT / "src"
for folder in (FIG_DIR, MODEL_DIR):
    folder.mkdir(parents=True, exist_ok=True)
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Reusable project pipeline: OHLC validation, feature engineering, ratio target
from yes_bank_pipeline import (  # noqa: E402
    FEATURE_COLUMNS,
    OHLCFeatureEngineer,
    RatioCloseRegressor,
    build_pipeline,
    predict_close,
    predict_frame,
    validate_ohlc,
)

print("Python      :", sys.version.split()[0])
print("Project     :", PROJECT_ROOT.name)
print("Dataset     :", DATA_PATH.relative_to(PROJECT_ROOT).as_posix())
print("Figures     :", FIG_DIR.relative_to(PROJECT_ROOT).as_posix())
'''
)

code(
    r'''
# Plotting style and project palette (consistent across every figure)
NAVY = "#1B2A41"
TEAL = "#2A9D8F"
CORAL = "#E76F51"
AMBER = "#E9C46A"
SLATE = "#6B7280"
RED = "#C0392B"
ERA_COLORS = {"Pre-2018": TEAL, "2018 onwards": CORAL}
ERA_ORDER = ["Pre-2018", "2018 onwards"]

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 170,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#D1D5DB",
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlepad": 10,
        "axes.labelsize": 10.5,
        "axes.labelcolor": NAVY,
        "text.color": NAVY,
        "xtick.color": "#374151",
        "ytick.color": "#374151",
        "grid.color": "#E5E7EB",
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "font.family": "DejaVu Sans",
    }
)


def save_fig(fig, filename, dpi=170):
    """Save a figure to reports/figures/ and return its path."""
    path = FIG_DIR / filename
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    return path


print("Figure directory:", FIG_DIR.relative_to(PROJECT_ROOT).as_posix())
'''
)

md("### Dataset Loading")
code(
    r'''
# Load Dataset
# The dataset is included in the data/ folder.
df = pd.read_csv(DATA_PATH)
df["Date"] = pd.to_datetime(df["Date"], format="%b-%y")
df = df.sort_values("Date").reset_index(drop=True)

print(f"Loaded {df.shape[0]} monthly rows from {df['Date'].min():%b-%Y} to {df['Date'].max():%b-%Y}.")
'''
)

md("### Dataset First View")
code(
    r'''
# Dataset First Look (first 8 rows)
df.head(8)
'''
)

code(
    r'''
# Dataset First Look (last 8 rows)
df.tail(8)
'''
)

md("### Dataset Rows & Columns count")
code(
    r'''
# Dataset Rows & Columns count
print(f"Rows    : {df.shape[0]}")
print(f"Columns : {df.shape[1]}")
print(f"Columns : {df.columns.tolist()}")
'''
)

md("### Dataset Information")
code(
    r'''
# Dataset Info
df.info()
'''
)

md("#### Duplicate Values")
code(
    r'''
# Dataset Duplicate Value Count
n_duplicate_rows = int(df.duplicated().sum())
n_duplicate_dates = int(df["Date"].duplicated().sum())
print(f"Duplicate rows  : {n_duplicate_rows}")
print(f"Duplicate dates : {n_duplicate_dates}")
print(f"Dates strictly increasing: {df['Date'].is_monotonic_increasing}")
print(f"Date range: {df['Date'].min():%d-%b-%Y} to {df['Date'].max():%d-%b-%Y}")
'''
)

md("#### Missing Values/Null Values")
code(
    r'''
# Missing Values/Null Values Count
missing = df.isna().sum()
display(missing.to_frame("missing_count"))

print(f"Total missing cells: {int(missing.sum())} out of {df.shape[0] * df.shape[1]}")
'''
)

code(
    r'''
# Visualizing the missing values: the matrix is intentionally empty
fig, ax = plt.subplots(figsize=(9.5, 2.6))
sns.heatmap(
    df.isna(),
    cbar=False,
    cmap=["#E5E7EB", CORAL],
    yticklabels=False,
    linewidths=0.4,
    linecolor="white",
    ax=ax,
)
ax.set_title("Missing-value check: no empty cells in 185 rows x 5 columns", fontsize=11.5)
ax.set_xlabel("Columns")
ax.set_ylabel("185 monthly rows")
save_fig(fig, "fig_00_missing_values.png")
plt.show()
'''
)

md(
    """
### What did you know about your dataset?

- **Size and shape:** 185 monthly rows and 5 columns (`Date`, `Open`, `High`, `Low`, `Close`), from July 2005 to November 2020. This period of 15 years and 5 months includes the financial crisis of 2008-09, the rise of 2014-2017 and the collapse of 2018-2020.
- **Data quality:** there are no missing cells, no duplicate rows or dates and no gaps in the calendar. High is never below Open, Close or Low, and Low is never above them. Very little cleaning was needed.
- **Target:** `Close` is a continuous price in rupees per share. It ranges from ₹9.98 to ₹367.90 and is strongly right-skewed, so the scale of the price needs attention before modelling.
- **Structure:** `Open`, `High` and `Low` come from the same month as `Close`. The close always lies inside the month's range, so these columns say a lot about it. They are also highly correlated with each other, which is the main modelling difficulty in this project.
- **Caveat:** the prices are used as supplied in the course dataset. They are not adjusted for corporate actions such as splits, bonus issues or the 2020 capital raise.
"""
)

md(
    """
## ***2. Understanding Your Variables***
"""
)

code(
    r'''
# Dataset Columns
print("Columns:", df.columns.tolist())
'''
)

code(
    r'''
# Dataset Describe (numeric summary of the five raw columns)
df[["Open", "High", "Low", "Close"]].describe().T.round(3)
'''
)

md(
    """
### Variables Description

| Variable | Type | Unit | Description | Role |
|---|---|---|---|---|
| `Date` | Datetime (month start) | - | Month label, e.g. `Jul-05` becomes 2005-07-01. Each row is one calendar month. | Time index (never a model feature) |
| `Open` | Continuous | ₹ per share | Opening price of the month | Model input (via ratios) |
| `High` | Continuous | ₹ per share | Highest traded price during the month | Model input (via ratios) |
| `Low` | Continuous | ₹ per share | Lowest traded price during the month | Model input (via ratios) |
| `Close` | Continuous | ₹ per share | Closing price of the month | **Target variable** (regression) |

Variables that I derived for the exploration, the tests and the diagnostics:

| Derived variable | Definition | Used for |
|---|---|---|
| `Return` / `ReturnPct` | Month-on-month close-to-close return (`Close.pct_change()`) | EDA, hypotheses H2/H3 |
| `CloseToOpen` | `Close / Open`: the month's close-to-open multiplier | EDA. The modelling target is built the same way inside the pipeline |
| `Range` / `RangePct` | `High - Low`, and that range as a % of `Open` | EDA, outlier discussion, hypotheses |
| `OpenPos` | `(Open - Low) / (High - Low)`, where the month opened inside its own range (0 = at the low, 1 = at the high) | EDA, feature engineering |
| `Era` | `Pre-2018` (before Jan-2018) vs `2018 onwards` | EDA and hypothesis tests only, never a model feature |
| `DrawdownPct` | `Close / running max Close - 1` | Chart 8 |
| `Vol12AnnPct` | 12-month rolling SD of returns × √12 | Chart 7 |

Every derived variable that uses `Close` (returns, drawdown, `CloseToOpen`) is for exploration and testing only. The models in Section 7 get the same month's `Open`, `High` and `Low` as inputs, so the target cannot slip into them.
"""
)

md("### Check Unique Values for each variable.")
code(
    r'''
# Check Unique Values for each variable.
unique_summary = pd.DataFrame(
    {
        "unique_values": df.nunique(),
        "examples": [df[c].dropna().unique()[:3].tolist() for c in df.columns],
    }
)
display(unique_summary)

print("Any text/object columns? ->", df.select_dtypes(include="object").columns.tolist() or "None")
print("Target is continuous ->", df["Close"].nunique(), "distinct values out of", len(df), "rows")
'''
)

md(
    """
`Date` has 185 distinct values, one per month. The price columns have between 183 and 185 distinct values, because a few prices repeat exactly. There is no hidden categorical variable to encode. The only categories are `MonthName` and `Era`, two labels that I created for charts and tests. They are not model inputs: the era label is based on hindsight and would tell the model which period a month belongs to. The target has 185 distinct values, so this is a continuous regression problem without classes (see Section 6, step 9).
"""
)

md(
    """
## 3. ***Data Wrangling***
"""
)

md("### Data Wrangling Code")
code(
    r'''
# Data Wrangling: validate, enrich and document an analysis-ready frame
df = df.sort_values("Date").reset_index(drop=True)

# 1) Validate OHLC ordering and positivity
violations = {
    "High < Low": int((df["High"] < df["Low"]).sum()),
    "High < Open": int((df["High"] < df["Open"]).sum()),
    "High < Close": int((df["High"] < df["Close"]).sum()),
    "Low > Open": int((df["Low"] > df["Open"]).sum()),
    "Low > Close": int((df["Low"] > df["Close"]).sum()),
    "non-positive price": int((df[["Open", "High", "Low", "Close"]] <= 0).sum().sum()),
}
print("OHLC violations:", violations)
assert sum(violations.values()) == 0, "OHLC integrity check failed"

# 2) Check monthly continuity: one row per calendar month, no gaps
month_periods = df["Date"].dt.to_period("M")
month_steps = (month_periods - month_periods.shift(1)).dropna().apply(lambda offset: offset.n)
print("Month-step value counts:", month_steps.value_counts().to_dict())
assert (month_steps == 1).all(), "The monthly date series has a gap"
print("Monthly continuity: 185 consecutive months, no gaps.")

# 3) Derived analysis columns (EDA / hypotheses / diagnostics only - never model inputs)
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["MonthName"] = df["Date"].dt.strftime("%b")
df["Era"] = np.where(df["Date"] < pd.Timestamp("2018-01-01"), "Pre-2018", "2018 onwards")
df["Return"] = df["Close"].pct_change()                  # month-on-month close-to-close return
df["ReturnPct"] = df["Return"] * 100
df["CloseToOpen"] = df["Close"] / df["Open"]            # close-to-open multiplier (ratio target)
df["Range"] = df["High"] - df["Low"]
df["RangePct"] = df["Range"] / df["Open"] * 100         # monthly range as % of open
df["OpenPos"] = (df["Open"] - df["Low"]) / df["Range"]   # open position inside the month's range
df["DrawdownPct"] = (df["Close"] / df["Close"].cummax() - 1) * 100
df["Vol12AnnPct"] = df["Return"].rolling(12).std() * np.sqrt(12) * 100

# 4) Sanity-check the engineered columns
assert df["OpenPos"].between(0, 1).all(), "OpenPos must lie in [0, 1]"
assert (df["RangePct"] > 0).all(), "RangePct must be positive"
print("Era counts:", df["Era"].value_counts().to_dict())
print("First return is NaN by construction:", bool(pd.isna(df["Return"].iloc[0])))

# 5) Fix the chronological train/test split BEFORE any modelling or model-driven choices.
#    Section 6, step 8 formalises and visualises the split; defining it here keeps the
#    feature-engineering sections from accidentally touching holdout rows.
n_total = len(df)
n_train = int(np.floor(n_total * 0.80))
train = df.iloc[:n_train].copy().reset_index(drop=True)
test = df.iloc[n_train:].copy().reset_index(drop=True)
X_train = train[["Open", "High", "Low"]].reset_index(drop=True)
X_test = test[["Open", "High", "Low"]].reset_index(drop=True)
y_train = train["Close"].to_numpy()
y_test = test["Close"].to_numpy()
print(f"Chronological split fixed: train = {len(train)} months ({train['Date'].min():%b-%Y} to {train['Date'].max():%b-%Y}); holdout = {len(test)} months ({test['Date'].min():%b-%Y} to {test['Date'].max():%b-%Y})")

wrangling_preview = df[["Date", "Open", "High", "Low", "Close", "ReturnPct", "RangePct", "OpenPos", "Era"]].head(5).copy()
wrangling_preview["Date"] = wrangling_preview["Date"].dt.strftime("%b-%Y")
display(wrangling_preview.round(3))
'''
)

md(
    """
### What all manipulations have you done and insights you found?

**Manipulations**

1. I parsed the month label (`Jul-05`) into a real date with the format `%b-%y` and sorted the rows by time. Sorting the text would have put `Apr` before `Jan` and broken every calculation over time.
2. I checked the price logic: High ≥ {Open, Close, Low}, Low ≤ {Open, Close, High}, all prices positive, one row per month and no gaps. There were no violations, so no row was dropped or filled in.
3. I created variables for the analysis: returns, the close-to-open ratio, the range in rupees and as a percentage of the open, the position of the open inside the range, the era label, the drawdown and the rolling 12-month volatility.
4. I kept the model inputs separate. The model in Section 7 never sees columns derived from `Close`, the `Era`, the `Year` or any lagged value. It gets the three prices that the problem statement provides.

**Insights**

- The series is complete: 185 months in a row, with no missing or impossible values.
- The price level changes enormously. The mean close is ₹105.20 with a standard deviation of ₹98.58, so the coefficient of variation is above 90%. Predicting a constant is almost useless (test RMSE ₹143.91).
- The market changed around 2018. The mean close is ₹95.02 before 2018 and ₹148.86 from 2018 onwards, but the average monthly return goes from +3.12% to -5.40% and the monthly standard deviation from 13.89% to 23.90%. For this reason I split the data in time order and report errors by sub-period.
- The close-to-open ratio is much easier to work with than the price. `Close` has a skewness of 1.25. `Close / Open` has a skewness of 0.14 and a mean of 1.01. This led to the target transformation in Section 6, step 5.
"""
)

# =============================================================================
# SECTION 4: DATA VISUALISATION (15 CHARTS, EACH WITH THE TEMPLATE Q&A)
# =============================================================================
md(
    """
## ***4. Data Vizualization, Storytelling & Experimenting with charts : Understand the relationships between variables***

The fifteen charts follow this order: what happened to the price (path, returns, drawdown), how risky it was (volatility, ranges, comparison of eras), and what the close depends on (the open, the range, correlations). Two charts check for patterns by month and by year. Every chart is saved in `reports/figures/`.

The label `2018 onwards` (Jan-2018 to Nov-2020) marks the fraud-case era, because the case entered the news in 2018. I use it for description and hypothesis tests. It is not a model feature.
"""
)

md("#### Chart - 1: Monthly closing price, July 2005 to November 2020")
code(
    r'''
# Chart - 1 visualization code
fig, ax = plt.subplots(figsize=(12.8, 5.0))
ax.axvspan(
    pd.Timestamp("2018-01-01"),
    df["Date"].max() + pd.DateOffset(months=1),
    color=CORAL,
    alpha=0.10,
    lw=0,
    label="2018 onwards (fraud-case era)",
)
ax.plot(df["Date"], df["Close"], color=NAVY, lw=1.9, label="Monthly close")
ax.axvline(pd.Timestamp("2017-11-01"), color=SLATE, ls="--", lw=1.1, label="Train / test split (Nov-2017)")

peak = df.loc[df["Close"].idxmax()]
low_2020 = df.loc[df[df["Date"] >= "2020-01-01"]["Close"].idxmin()]
ax.scatter([peak["Date"]], [peak["Close"]], color=CORAL, s=32, zorder=5)
ax.annotate(
    f"Peak ₹{peak['Close']:.2f} ({peak['Date']:%b-%Y})",
    xy=(peak["Date"], peak["Close"]),
    xytext=(-135, 34),
    textcoords="offset points",
    fontsize=9,
    color=NAVY,
    arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.8),
)
ax.scatter([low_2020["Date"]], [low_2020["Close"]], color=NAVY, s=28, zorder=5)
ax.annotate(
    f"₹{low_2020['Close']:.2f} ({low_2020['Date']:%b-%Y})\n-96.8% from peak",
    xy=(low_2020["Date"], low_2020["Close"]),
    xytext=(-150, 24),
    textcoords="offset points",
    fontsize=9,
    color=NAVY,
    arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.8),
)
ax.text(
    0.015,
    0.60,
    "Jul-2005: ₹12.46  →  Nov-2020: ₹14.67\nCAGR ≈ +1.1% over 15.4 years\nPeak-to-trough drawdown: -96.8%",
    transform=ax.transAxes,
    fontsize=8.8,
    va="top",
    bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#D1D5DB", alpha=0.95),
)
ax.set_title("Yes Bank monthly closing price: a 29x rise, then a 97% collapse")
ax.set_xlabel("Month")
ax.set_ylabel("Close price (₹ per share)")
ax.set_ylim(0, 430)
ax.legend(loc="upper left", fontsize=8.6)
save_fig(fig, "fig_01_close_over_time.png")
plt.show()
'''
)
md(
    """
##### 1. Why did you pick the specific chart?

A line chart is the natural first look at monthly prices in time order. It shows the trend, the changes of regime and the extreme values together. I shaded the later period and marked the train/test split, so that the evaluation design is visible from the start.

##### 2. What is/are the insight(s) found from the chart?

- The stock rose from ₹12.46 (Jul-2005) to a peak of ₹367.90 (Jul-2018), about 29.5 times the starting value. It then fell to ₹11.95 (Jul-2020), a drawdown of -96.8%.
- There are two very different periods. From 2005 to 2017 the price grew, with a deep but temporary fall in 2008–09. From 2018 to 2020 it collapsed and lost more than a decade of gains. The test period (Nov-2017 to Nov-2020) contains both the peak and the collapse, which makes it a hard test.
- The compound annual growth rate over the whole period is only about +1.1%, in spite of the high peak.

##### 3. Will the gained insights help creating a positive business impact? Are there any insights that lead to negative growth? Justify with specific reason.

**Positive impact:** the chart separates the years of growth from the years of loss, which is a starting point for valuation reviews and audit work. It also shows that one average price for the whole period says very little here.

**Negative growth:** the collapse of 2018–2020 is the main event in this series. It was driven by governance and regulatory news, which the month's own prices do not contain. A model like this one cannot see such a fall coming. That is why I describe it as month-end estimation and not as a prediction of future prices.
"""
)

md("#### Chart - 2: Monthly returns: where the volatility and the tail events live")
code(
    r'''
# Chart - 2 visualization code
from matplotlib.patches import Patch

fig, ax = plt.subplots(figsize=(12.8, 4.6))
ax.axvspan(
    pd.Timestamp("2018-01-01"),
    df["Date"].max() + pd.DateOffset(months=1),
    color=CORAL,
    alpha=0.10,
    lw=0,
)
colors = [TEAL if value >= 0 else RED for value in df["ReturnPct"].fillna(0)]
ax.bar(df["Date"], df["ReturnPct"], width=26, color=colors, alpha=0.88, linewidth=0)
ax.axhline(0, color=NAVY, lw=0.9)

best = df.loc[df["ReturnPct"].idxmax()]
worst = df.loc[df["ReturnPct"].idxmin()]
ax.annotate(
    f"Best month: +{best['ReturnPct']:.1f}% ({best['Date']:%b-%Y})",
    xy=(best["Date"], best["ReturnPct"]),
    xytext=(-155, 18),
    textcoords="offset points",
    fontsize=8.8,
    color=NAVY,
    arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.8),
)
ax.annotate(
    f"Worst month: {worst['ReturnPct']:.1f}% ({worst['Date']:%b-%Y})",
    xy=(worst["Date"], worst["ReturnPct"]),
    xytext=(-70, -32),
    textcoords="offset points",
    fontsize=8.8,
    color=NAVY,
    arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.8),
)
ax.set_title("Monthly returns: fat tails and a visibly more volatile post-2018 regime")
ax.set_xlabel("Month")
ax.set_ylabel("Monthly return (%)")
ax.set_ylim(-68, 86)
ax.legend(
    handles=[
        Patch(facecolor=TEAL, label="Up month"),
        Patch(facecolor=RED, label="Down month"),
    ],
    loc="upper left",
    fontsize=8.6,
)
save_fig(fig, "fig_02_monthly_returns.png")
plt.show()
'''
)
md(
    """
##### 1. Why did you pick the specific chart?

A bar for every month shows the direction and the size of each move, which a price line hides. With gains and losses in different colours, it is easy to see when large moves come in clusters. The chart also prepares the discussion of fat tails and rank tests.

##### 2. What is/are the insight(s) found from the chart?

- The best month was Oct-2019 (+70.0%, from ₹42.00 to ₹70.45) and the worst was Jul-2020 (-53.3%, from ₹25.60 to ₹11.95). Other extremes are Sep-2018 (-46.6%), Oct-2008 (-43.7%) and May-2009 (+62.6%).
- Fifteen months are outside the 1.5×IQR fences. Extreme moves go in both directions and gather in the stress periods (2008–09 and 2018–2020).
- From 2018 the bars are larger and more often negative. The variance test in Section 5 checks this formally.

##### 3. Will the gained insights help creating a positive business impact? Are there any insights that lead to negative growth? Justify with specific reason.

**Positive impact:** the strong rebounds (+70.0% in Oct-2019, +62.6% in May-2009) show that a risk model has to cover both tails. For my model, the fat tails are a reason to report MAE and MAPE next to RMSE, and to show errors by sub-period.

**Negative growth:** the cluster of large losses in 2018–2020 shows the crisis in numbers. A process based on one long-run volatility or one average return would have misjudged the risk in this period.
"""
)

md("#### Chart - 3: Distribution of the target variable (Close)")
code(
    r'''
# Chart - 3 visualization code
fig, ax = plt.subplots(figsize=(9.0, 4.7))
sns.histplot(df["Close"], bins=24, kde=True, color=TEAL, edgecolor="white", alpha=0.78, line_kws={"lw": 2.2}, ax=ax)
ax.axvline(df["Close"].mean(), color=CORAL, ls="--", lw=1.5, label=f"Mean = ₹{df['Close'].mean():.2f}")
ax.axvline(df["Close"].median(), color=NAVY, ls=":", lw=1.7, label=f"Median = ₹{df['Close'].median():.2f}")
ax.text(
    0.98,
    0.95,
    f"Skewness = {stats.skew(df['Close']):.2f}\nExcess kurtosis = {stats.kurtosis(df['Close']):.2f}\nRange = ₹{df['Close'].min():.2f} to ₹{df['Close'].max():.2f}",
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=9,
    bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#D1D5DB", alpha=0.95),
)
ax.set_title("Close price distribution: strongly right-skewed with a long high-price tail")
ax.set_xlabel("Monthly close (₹ per share)")
ax.set_ylabel("Number of months")
ax.legend(loc="upper center", fontsize=8.8)
save_fig(fig, "fig_03_close_distribution.png")
plt.show()
'''
)
md(
    """
##### 1. Why did you pick the specific chart?

Before choosing a target transformation or an error metric, I wanted to see the shape of the target. The histogram with a density curve shows the centre, the spread and the skewness. The mean and median lines make the skew easy to see.

##### 2. What is/are the insight(s) found from the chart?

- The mean close (₹105.20) is far above the median (₹62.54), and the skewness is 1.25. A small number of expensive months pull the mean up, while half of the months closed below ₹62.54.
- The target runs from ₹9.98 to ₹367.90, so the highest value is about 37 times the lowest. The distribution has more than one peak, because the price stayed at different levels in different years.
- A model trained directly on `Close` would be dominated by the expensive years. An error of ₹10 is small at ₹350 and very large at ₹15. This is why I use a relative target (Close/Open) and report MAPE next to MAE and RMSE.

##### 3. Will the gained insights help creating a positive business impact? Are there any insights that lead to negative growth? Justify with specific reason.

**Positive impact:** knowing the skew avoids reporting only an average price or only R². The better question for a user is how far off the estimate is, in rupees and in percent, at different price levels.

**Negative growth:** the long right tail comes from the high prices of 2016–2018, just before the collapse. A valuation based only on those months would be far too high for the later years. The ratio target and the split in time order deal with this risk.
"""
)

md("#### Chart - 4: Distribution of monthly returns: fat tails versus the normal assumption")
code(
    r'''
# Chart - 4 visualization code
returns = df["ReturnPct"].dropna()
fig, ax = plt.subplots(figsize=(9.0, 4.7))
sns.histplot(returns, bins=24, stat="density", kde=True, color=NAVY, edgecolor="white", alpha=0.72, line_kws={"lw": 2.0}, ax=ax, label="Observed returns (histogram + KDE)")
x_grid = np.linspace(returns.min(), returns.max(), 400)
ax.plot(
    x_grid,
    stats.norm.pdf(x_grid, returns.mean(), returns.std(ddof=1)),
    color=CORAL,
    ls="--",
    lw=1.8,
    label="Normal distribution (same mean & SD)",
)
ax.axvline(0, color=SLATE, lw=0.9, ls=":")
ax.text(
    0.02,
    0.96,
    f"Mean = {returns.mean():.2f}%   SD = {returns.std(ddof=1):.2f}%\nSkew = {stats.skew(returns):.2f}   Excess kurtosis = {stats.kurtosis(returns):.2f}\nShapiro-Wilk p = {stats.shapiro(returns).pvalue:.1e}",
    transform=ax.transAxes,
    va="top",
    fontsize=9,
    bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#D1D5DB", alpha=0.95),
)
ax.set_title("Monthly returns are fat-tailed: the normal curve understates extreme months")
ax.set_xlabel("Monthly return (%)")
ax.set_ylabel("Density")
ax.legend(loc="upper right", fontsize=8.4)
save_fig(fig, "fig_04_returns_distribution.png")
plt.show()
'''
)
md(
    """
##### 1. Why did you pick the specific chart?

The t-test in Section 5 assumes roughly normal data, and many risk measures do the same. Placing a fitted normal curve over the observed returns shows whether that assumption is safe and how much weight sits in the tails.

##### 2. What is/are the insight(s) found from the chart?

- The mean monthly return is +1.50% with a standard deviation of 16.53%. The distribution has fat tails, with an excess kurtosis of 3.15 and a skewness of 0.23. The normal curve gives too little weight to extreme months.
- Shapiro-Wilk (p = 5.7e-07) and Jarque-Bera (p = 1.4e-17) both reject normality. The extremes of -53.3% and +70.0% are more than three standard deviations from the mean.
- I therefore use Welch's t-test together with the Mann-Whitney U rank test, and Levene's test for the variance.

##### 3. Will the gained insights help creating a positive business impact? Are there any insights that lead to negative growth? Justify with specific reason.

**Positive impact:** accepting fat tails leads to better risk practice, such as stress scenarios and wider error bands. It also affects which metrics I report in Section 7.

**Negative growth:** a normal curve would have understated the chance of months like Sep-2018 (-46.6%) or Jul-2020 (-53.3%). A position size or a valuation based on it would have been far too optimistic.
"""
)

md("#### Chart - 5: Monthly OHLC range: where Open and Close sit inside the month")
code(
    r'''
# Chart - 5 visualization code
fig, ax = plt.subplots(figsize=(12.8, 5.1))
for era in ERA_ORDER:
    sub = df[df["Era"] == era]
    ax.vlines(sub["Date"], sub["Low"], sub["High"], color=ERA_COLORS[era], alpha=0.55, lw=1.15)
    ax.scatter(sub["Date"], sub["Open"], marker="_", s=46, color=ERA_COLORS[era], linewidths=1.6, zorder=3)
    ax.scatter(sub["Date"], sub["Close"], marker="o", s=11, color=ERA_COLORS[era], alpha=0.95, zorder=4)
handles = [
    Line2D([0], [0], color=TEAL, lw=2.2, label="Pre-2018"),
    Line2D([0], [0], color=CORAL, lw=2.2, label="2018 onwards"),
    Line2D([0], [0], color=SLATE, lw=1.2, label="vertical line = High-Low range"),
    Line2D([0], [0], marker="_", color=NAVY, lw=0, markersize=11, markeredgewidth=1.8, label="short tick = Open"),
    Line2D([0], [0], marker="o", color=NAVY, lw=0, markersize=5, label="dot = Close"),
]
ax.legend(handles=handles, loc="upper left", fontsize=8.3)
ax.set_title("Monthly trading ranges: the post-2018 ranges are far wider and the close often lands far from the open")
ax.set_xlabel("Month")
ax.set_ylabel("Price (₹ per share)")
ax.set_ylim(0, 430)
save_fig(fig, "fig_05_ohlc_range.png")
plt.show()
'''
)
md(
    """
##### 1. Why did you pick the specific chart?

Each month's high and low define a range, and the close must lie inside it. The vertical bar shows the size of the range, with a tick for the open and a dot for the close. This is the structure that the model has to learn.

##### 2. What is/are the insight(s) found from the chart?

- Monthly ranges become much wider after 2017. The mean range is 21.2% of the open before 2018 and 37.9% from 2018 onwards. Examples are Sep-2018 (High ₹350, Low ₹166.15, open ₹347.20, a range of 53%) and Mar-2020 (High ₹87.95, Low ₹5.55, open ₹35.20, a range of 234%).
- The close is often far from the open, and the direction depends on where the open sits inside the range. The `OpenPos` feature and the close-to-open target come from this observation.
- Wide ranges are concentrated in the stress periods. The largest errors of the model (Section 7) also fall in such months.

##### 3. Will the gained insights help creating a positive business impact? Are there any insights that lead to negative growth? Justify with specific reason.

**Positive impact:** the range is a visible measure of uncertainty. If the month's range is 20% of the open, an estimate of the close is likely to be close. If it is 50% or more, the estimate deserves much less trust.

**Negative growth:** very wide ranges go together with bad news and disorderly trading. An estimate is least reliable in exactly those months, so I recommend showing an error band and reviewing wide-range months by hand.
"""
)

md("#### Chart - 6: Closing price by calendar year: the regime shift in one picture")
code(
    r'''
# Chart - 6 visualization code
fig, ax = plt.subplots(figsize=(12.8, 4.9))
sns.boxplot(
    data=df,
    x="Year",
    y="Close",
    hue="Era",
    hue_order=ERA_ORDER,
    palette=ERA_COLORS,
    dodge=False,
    width=0.62,
    showmeans=True,
    meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor=NAVY, markersize=5),
    fliersize=2.5,
    linewidth=1.0,
    ax=ax,
)
ax.set_title("Close price by year: median level peaks in 2017-18 and collapses through 2019-20")
ax.set_xlabel("Calendar year")
ax.set_ylabel("Monthly close (₹ per share)")
ax.legend(title="Era", loc="upper right", fontsize=8.5, title_fontsize=9)
ax.tick_params(axis="x", labelsize=8.8)
save_fig(fig, "fig_06_close_by_year.png")
plt.show()
'''
)
md(
    """
##### 1. Why did you pick the specific chart?

A box plot for each year shows the median, the spread and the extremes of the monthly close. Unlike a table of yearly averages, it shows how much the price moved within a year.

##### 2. What is/are the insight(s) found from the chart?

- The average close (white diamond) rises from about ₹13 in 2005 to about ₹315 in 2017. It is ₹289 in 2018, ₹125 in 2019 and ₹22 in 2020.
- The spread is very large after 2017. Monthly closes run from ₹169.65 to ₹367.90 in 2018, from ₹41.45 to ₹275.05 in 2019 and from ₹11.95 to ₹39.20 in 2020. Most boxes before 2014 are much tighter.
- 2018 contains both the all-time high (₹367.90 in July) and a close of ₹169.65 in November. A yearly average hides that fall.

##### 3. Will the gained insights help creating a positive business impact? Are there any insights that lead to negative growth? Justify with specific reason.

**Positive impact:** the chart shows the growth from 2014 to 2017 and the change after it. It also shows that the test period is not a random sample of the history, so the errors should be reported by sub-period.

**Negative growth:** the price level falls in each year from 2018 to 2020. A valuation based on a five-year or ten-year average price would have been badly wrong. Shorter look-back windows and a check for a change of regime would have helped.
"""
)

md("#### Chart - 7: Rolling 12-month volatility: the risk regime behind the price collapse")
code(
    r'''
# Chart - 7 visualization code
fig, ax = plt.subplots(figsize=(12.8, 4.7))
ax.axvspan(
    pd.Timestamp("2018-01-01"),
    df["Date"].max() + pd.DateOffset(months=1),
    color=CORAL,
    alpha=0.10,
    lw=0,
)
ax.plot(df["Date"], df["Vol12AnnPct"], color=NAVY, lw=1.8, label="12-month rolling annualised volatility")
pre_vol = df.loc[df["Era"] == "Pre-2018", "Vol12AnnPct"].mean()
post_vol = df.loc[df["Era"] == "2018 onwards", "Vol12AnnPct"].mean()
ax.axhline(pre_vol, color=TEAL, ls="--", lw=1.2, label=f"Pre-2018 average of rolling series = {pre_vol:.1f}%")
ax.axhline(post_vol, color=CORAL, ls="--", lw=1.2, label=f"2018 onwards average of rolling series = {post_vol:.1f}%")
peak_vol = df.loc[df["Vol12AnnPct"].idxmax()]
ax.annotate(
    f"Peak {peak_vol['Vol12AnnPct']:.1f}% ({peak_vol['Date']:%b-%Y})",
    xy=(peak_vol["Date"], peak_vol["Vol12AnnPct"]),
    xytext=(-140, 12),
    textcoords="offset points",
    fontsize=8.8,
    color=NAVY,
    arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.8),
)
ax.set_title("Rolling 12-month volatility: two storms, around 2009 and after 2018")
ax.set_xlabel("Month")
ax.set_ylabel("Annualised volatility (%)")
ax.set_ylim(0, 128)
ax.legend(loc="upper left", fontsize=8.2)
save_fig(fig, "fig_07_rolling_volatility.png")
plt.show()
'''
)
md(
    """
##### 1. Why did you pick the specific chart?

Volatility is a basic risk measure for a stock. A rolling 12-month standard deviation shows how it changes over time, which one number for the full sample cannot do. The chart also belongs to hypothesis H3 (a change of variance after 2017).

##### 2. What is/are the insight(s) found from the chart?

- The rolling volatility averages 50.5% over the sample and peaks at 113.7% in Aug-2020. Its average is 44.7% before 2018 and 73.2% from 2018 onwards.
- It was fairly low until 2007, rose in 2008–09 almost to the level of the 2020 peak, moved between about 20% and 75% from 2011 to 2017, and climbed again after 2018. So 2018–2020 was not the only stormy period, but on average it was clearly more volatile than the years before.
- Based on the standard deviation of all months in each era, the annualised volatility is 48.1% before 2018 and 82.8% from 2018 onwards. The Levene test in Section 5 agrees (p = 0.0006).

##### 3. Will the gained insights help creating a positive business impact? Are there any insights that lead to negative growth? Justify with specific reason.

**Positive impact:** volatility can be followed in real time, so error bands and position limits can be adjusted to it. A band that widens in volatile months is more useful than one fixed MAE.

**Negative growth:** month-end prices became harder to estimate during the crisis. A process that assumed the old volatility of about 48% would have faced a level roughly 70% higher from 2018 to 2020.
"""
)

md("#### Chart - 8: Drawdown from the running peak: how deep the destruction went")
code(
    r'''
# Chart - 8 visualization code
fig, ax = plt.subplots(figsize=(12.8, 4.6))
ax.fill_between(df["Date"], df["DrawdownPct"], 0, color=CORAL, alpha=0.32)
ax.plot(df["Date"], df["DrawdownPct"], color=RED, lw=1.5)
ax.axhline(0, color=NAVY, lw=0.9)

dd_2009 = df.loc[(df["Date"] >= "2008-01-01") & (df["Date"] <= "2009-12-31"), "DrawdownPct"].min()
dd_2009_date = df.loc[df.loc[(df["Date"] >= "2008-01-01") & (df["Date"] <= "2009-12-31"), "DrawdownPct"].idxmin(), "Date"]
dd_max = df["DrawdownPct"].min()
dd_max_date = df.loc[df["DrawdownPct"].idxmin(), "Date"]
ax.annotate(
    f"{dd_2009:.1f}% ({dd_2009_date:%b-%Y})",
    xy=(dd_2009_date, dd_2009),
    xytext=(-30, -34),
    textcoords="offset points",
    fontsize=8.8,
    color=NAVY,
    arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.8),
)
ax.annotate(
    f"{dd_max:.1f}% ({dd_max_date:%b-%Y})",
    xy=(dd_max_date, dd_max),
    xytext=(-135, 22),
    textcoords="offset points",
    fontsize=8.8,
    color=NAVY,
    arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.8),
)
ax.set_title("Drawdown from the running all-time high: -80.3% in 2009, -96.8% in 2020")
ax.set_xlabel("Month")
ax.set_ylabel("Drawdown from previous peak (%)")
ax.set_ylim(-106, 8)
save_fig(fig, "fig_08_drawdown.png")
plt.show()
'''
)
md(
    """
##### 1. Why did you pick the specific chart?

The drawdown chart measures the loss from the previous highest close. It answers the question an investor would ask: how much of the peak value is gone? It also puts the crisis of 2008–09 and the crisis of 2018–2020 on the same scale.

##### 2. What is/are the insight(s) found from the chart?

- There were two major drawdowns: -80.3% by Mar-2009 during the global financial crisis, and -96.8% by Jul-2020 after the fraud case and the recapitalisation.
- The stock recovered from the first one over the following years. It had not recovered from the second one at the end of the sample (Nov-2020), with a close of ₹14.67 against ₹367.90 at the peak.
- After a loss of 96.8%, the price has to rise by about 3,000% to reach the old peak again.

##### 3. Will the gained insights help creating a positive business impact? Are there any insights that lead to negative growth? Justify with specific reason.

**Positive impact:** drawdown is a measure that risk committees and long-term investors understand. It shows the worst outcome and why it matters at which point of the cycle a model is used.

**Negative growth:** the drawdown of -96.8% is the clearest sign of negative growth in the dataset. It is also a strong argument against using this project as a buy or sell signal.
"""
)

md("#### Chart - 9: Opening price versus closing price: strong linearity and near-proportionality")
code(
    r'''
# Chart - 9 visualization code
fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0))
era_handles = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor=ERA_COLORS[era], markersize=8, label=era)
    for era in ERA_ORDER
]

# (a) Linear scale
ax = axes[0]
sns.scatterplot(
    data=df, x="Open", y="Close", hue="Era", hue_order=ERA_ORDER, palette=ERA_COLORS,
    s=34, alpha=0.82, legend=False, ax=ax,
)
ax.plot([0, 420], [0, 420], color=SLATE, ls="--", lw=1.2)
poly = np.polyfit(df["Open"], df["Close"], 1)
xx = np.linspace(10, 405, 100)
ax.plot(xx, np.polyval(poly, xx), color=NAVY, lw=1.7)
r_lin, p_lin = stats.pearsonr(df["Open"], df["Close"])
ax.set_title(f"(a) Linear scale:  r = {r_lin:.3f}")
ax.set_xlabel("Open price (₹)")
ax.set_ylabel("Close price (₹)")
ax.set_xlim(0, 420)
ax.set_ylim(0, 420)
ax.set_aspect("equal", adjustable="box")
ax.legend(
    handles=era_handles
    + [
        Line2D([0], [0], color=SLATE, ls="--", lw=1.2, label="Close = Open (45°)"),
        Line2D([0], [0], color=NAVY, lw=1.7, label="OLS fit"),
    ],
    loc="upper left",
    fontsize=8.1,
)

# (b) Log-log scale
ax = axes[1]
log_open = np.log(df["Open"])
log_close = np.log(df["Close"])
sns.scatterplot(
    x=log_open, y=log_close, hue=df["Era"], hue_order=ERA_ORDER, palette=ERA_COLORS,
    s=34, alpha=0.82, legend=False, ax=ax,
)
grid = np.linspace(np.log(10), np.log(380), 100)
ax.plot(grid, grid, color=SLATE, ls="--", lw=1.2)
poly_log = np.polyfit(log_open, log_close, 1)
ax.plot(grid, np.polyval(poly_log, grid), color=NAVY, lw=1.7)
r_log, p_log = stats.pearsonr(log_open, log_close)
ax.set_title(f"(b) Log-log scale:  r = {r_log:.3f}")
ax.set_xlabel("ln(Open price)")
ax.set_ylabel("ln(Close price)")
ax.legend(
    handles=[
        Line2D([0], [0], color=SLATE, ls="--", lw=1.2, label="Proportional line (slope 1)"),
        Line2D([0], [0], color=NAVY, lw=1.7, label=f"OLS fit (slope {poly_log[0]:.2f})"),
    ],
    loc="upper left",
    fontsize=8.1,
)
fig.suptitle("Open vs Close: an almost proportional relationship, with regimes visible as clusters", y=1.02, fontsize=13, fontweight="bold")
fig.tight_layout()
save_fig(fig, "fig_09_open_vs_close.png")
plt.show()
'''
)
md(
    """
##### 1. Why did you pick the specific chart?

Hypothesis H1 is about the linear association between the opening and the closing price. A scatter plot with a 45° line shows how close the relationship is to one-for-one. The log-log panel checks whether it is proportional, which is the reason for modelling the close-to-open ratio.

##### 2. What is/are the insight(s) found from the chart?

- On the linear scale, Pearson r = 0.978 (p ≈ 1.9e-126). On the log-log scale, r = 0.985. The fitted line is close to the 45° line.
- On the log-log scale the points follow a line with slope 1. The relationship is therefore proportional: percentages describe it better than rupees.
- Many months from 2018 onwards (coral) lie below the 45° line, so the same open often led to a lower close during the crisis. Both prices come from the same month, so part of the correlation only reflects the shared price level. It is no evidence of forecasting skill.

##### 3. Will the gained insights help creating a positive business impact? Are there any insights that lead to negative growth? Justify with specific reason.

**Positive impact:** the open is a very strong starting point for estimating the close. The chart supports a ratio target and features relative to the open.

**Negative growth:** it would be misleading to present r = 0.978 as proof that the model predicts the stock. The difficult part is where the close lands inside the month's range, above all in crisis months.
"""
)

md("#### Chart - 10: Where the month opened inside its range vs how it closed")
code(
    r'''
# Chart - 10 visualization code
fig, ax = plt.subplots(figsize=(9.4, 5.0))
sns.scatterplot(
    data=df, x="OpenPos", y="CloseToOpen", hue="Era", hue_order=ERA_ORDER,
    palette=ERA_COLORS, s=36, alpha=0.82, ax=ax,
)
poly = np.polyfit(df["OpenPos"], df["CloseToOpen"], 1)
xx = np.linspace(0, 1, 50)
ax.plot(xx, np.polyval(poly, xx), color=NAVY, lw=1.7, label="OLS fit")
ax.axhline(1.0, color=SLATE, ls="--", lw=1.1, label="Close = Open")
r_pos, p_pos = stats.pearsonr(df["OpenPos"], df["CloseToOpen"])
ax.text(
    0.02,
    0.04,
    f"Pearson r = {r_pos:.2f} (p = {p_pos:.1e})\nOpenPos = (Open - Low) / (High - Low)",
    transform=ax.transAxes,
    va="bottom",
    fontsize=8.8,
    bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#D1D5DB", alpha=0.95),
)
ax.set_title("Opening near the month's high tends to produce a close below the open")
ax.set_xlabel("Open position inside the month's range (0 = at the low, 1 = at the high)")
ax.set_ylabel("Close / Open  (1.03 = close 3% above open)")
ax.set_xlim(-0.03, 1.03)
ax.legend(loc="upper right", fontsize=8.4)
save_fig(fig, "fig_10_open_position_vs_return.png")
plt.show()
'''
)
md(
    """
##### 1. Why did you pick the specific chart?

The close-to-open ratio is the target of the final model, and the position of the open inside the range is one of its features. A scatter plot of the two shows how they are related.

##### 2. What is/are the insight(s) found from the chart?

- There is a clear negative relationship (r = -0.73). When a month opens near its high (`OpenPos` close to 1), the close tends to be below the open. When it opens near its low, the close tends to be above the open.
- The points scatter widely around this pattern, most of all from 2018 onwards (coral). The same opening position could be followed by very different closes.
- `OpenPos` is a function of `High/Open` and `Low/Open`. Section 6 shows that it adds almost no linear information once those two ratios are in the model. Tree models can still make use of it.

##### 3. Will the gained insights help creating a positive business impact? Are there any insights that lead to negative growth? Justify with specific reason.

**Positive impact:** the position of the open is easy to understand, and it gives an analyst a simple way to think about where a month may close.

**Negative growth:** the wide scatter in crisis months shows that the opening position says less when the range is large. Relying on it in those months would create false confidence at the worst time.
"""
)

md("#### Chart - 11: Monthly returns by calendar month: is there seasonality?")
code(
    r'''
# Chart - 11 visualization code
month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
fig, ax = plt.subplots(figsize=(12.6, 4.7))
sns.boxplot(
    data=df, x="MonthName", y="ReturnPct", order=month_order, color=TEAL, width=0.58,
    showmeans=True,
    meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor=NAVY, markersize=5),
    fliersize=0, linewidth=1.0, ax=ax,
)
sns.stripplot(
    data=df, x="MonthName", y="ReturnPct", order=month_order, color=NAVY, size=3.0,
    alpha=0.38, jitter=0.17, ax=ax,
)
ax.axhline(0, color=SLATE, ls=":", lw=1.0)
kw = stats.kruskal(*[group["ReturnPct"].dropna().values for _, group in df.groupby("Month")])
ax.set_title(f"Monthly returns by calendar month: no reliable seasonality (Kruskal-Wallis p = {kw.pvalue:.2f})")
ax.set_xlabel("Calendar month")
ax.set_ylabel("Monthly return (%)")
ax.legend(
    handles=[
        Line2D([0], [0], marker="D", color="w", markerfacecolor="white", markeredgecolor=NAVY, markersize=6, label="Mean"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=NAVY, markersize=4, label="Individual months"),
    ],
    loc="upper right",
    fontsize=8.3,
)
save_fig(fig, "fig_11_seasonality.png")
plt.show()
'''
)
md(
    """
##### 1. Why did you pick the specific chart?

Before adding calendar features, I checked whether returns follow a stable seasonal pattern. The box plot by month, with the single observations on top, shows the centre and the spread. The Kruskal-Wallis test does not assume a normal distribution.

##### 2. What is/are the insight(s) found from the chart?

- The mean returns differ between months (October is highest at about +8.5%, June lowest at about -3.5%), but the boxes overlap almost completely and the spread within each month is large.
- The Kruskal-Wallis statistic is 12.38 with p = 0.336. There is no significant evidence that returns depend on the calendar month.
- With only 15 or 16 observations per month, an apparent "best month" can easily be chance.

##### 3. Will the gained insights help creating a positive business impact? Are there any insights that lead to negative growth? Justify with specific reason.

**Positive impact:** I did not need month variables in the model. It stays small and easier to explain, and it does not learn a pattern that may not exist.

**Negative growth:** a trading desk that relied on "good months" would be relying on noise. The market period and the width of the range say more about risk than the calendar month.
"""
)

md("#### Chart - 12: Calendar-year return: the boom-bust cycle in annual terms")
code(
    r'''
# Chart - 12 visualization code
yearly = df.groupby("Year").agg(first_open=("Open", "first"), last_close=("Close", "last"))
yearly["YearReturnPct"] = (yearly["last_close"] / yearly["first_open"] - 1) * 100
fig, ax = plt.subplots(figsize=(12.6, 4.7))
colors = [TEAL if value >= 0 else RED for value in yearly["YearReturnPct"]]
bars = ax.bar(yearly.index.astype(str), yearly["YearReturnPct"], color=colors, alpha=0.88, width=0.68)
for bar, value in zip(bars, yearly["YearReturnPct"]):
    offset = 6 if value >= 0 else -13
    ax.text(bar.get_x() + bar.get_width() / 2, value + offset, f"{value:+.0f}%", ha="center", va="bottom", fontsize=8.0, color=NAVY)
ax.axhline(0, color=NAVY, lw=0.9)
ax.set_title("Calendar-year return: the cycle (+250% in 2009, -74% in 2019) dominates the long-run average")
ax.set_xlabel("Calendar year")
ax.set_ylabel("Year return (first open to last close, %)")
ax.set_ylim(-95, 285)
ax.tick_params(axis="x", labelsize=8.8)
fig.text(
    0.01,
    -0.04,
    "* 2005 covers Jul-Dec (6 months) and 2020 covers Jan-Nov (11 months). Returns are first open to last close, not total return.",
    fontsize=8,
    color=SLATE,
)
save_fig(fig, "fig_12_yearly_returns.png")
plt.show()
'''
)
md(
    """
##### 1. Why did you pick the specific chart?

Many people think in yearly returns. This bar chart turns the monthly prices into the return of each calendar year and makes the boom and the collapse easy to compare.

##### 2. What is/are the insight(s) found from the chart?

- The best years were 2009 (+249.5%), 2014 (+106.8%) and 2006 (+97.2%). The worst were 2019 (-74.3%), 2008 (-69.9%), 2020 until November (-68.7%) and 2018 (-42.1%).
- The stock fell in three years in a row (2018, 2019, 2020) and lost all the gains of 2014–2017. The growth rate from 2005 to 2020 is only about +1.1% a year.
- The crisis years follow each other directly. An annual average hides this path.

##### 3. Will the gained insights help creating a positive business impact? Are there any insights that lead to negative growth? Justify with specific reason.

**Positive impact:** the chart gives a short summary of the bank's market history, and it shows why a valuation model should be tested on crisis years and not on a random sample of years.

**Negative growth:** three years of losses are the main negative result. They also warn against extending the growth of 2014–2017 into the future. A model that followed the trend before 2018 would have been completely wrong.
"""
)

md("#### Chart - 13: Returns and trading ranges by era: the two regimes side by side")
code(
    r'''
# Chart - 13 visualization code
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9))
panel_specs = [
    (axes[0], "ReturnPct", "Monthly return (%)", "Monthly return"),
    (axes[1], "RangePct", "Monthly range as % of open", "Intra-month trading range"),
]
for ax, column, ylabel, name in panel_specs:
    sns.boxplot(
        data=df, x="Era", y=column, order=ERA_ORDER, palette=ERA_COLORS, width=0.42,
        showmeans=True,
        meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor=NAVY, markersize=6),
        fliersize=0, linewidth=1.0, ax=ax,
    )
    sns.stripplot(
        data=df, x="Era", y=column, order=ERA_ORDER, palette=ERA_COLORS, size=3.2,
        alpha=0.42, jitter=0.15, ax=ax, legend=False,
    )
    ax.axhline(0, color=SLATE, ls=":", lw=0.9)
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", labelsize=9.5)
axes[0].set_title("(a) Monthly return: mean falls from +3.1% to -5.4%")
axes[1].set_title("(b) Range %: mean rises from 21.2% to 37.9%")
axes[0].text(
    0.02, 0.97,
    f"SD: {df.loc[df['Era'] == 'Pre-2018', 'ReturnPct'].std():.1f}% vs {df.loc[df['Era'] == '2018 onwards', 'ReturnPct'].std():.1f}%\nLevene p = 0.0006",
    transform=axes[0].transAxes, va="top", fontsize=8.4,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#D1D5DB", alpha=0.95),
)
axes[1].text(
    0.02, 0.97,
    f"Mean: {df.loc[df['Era'] == 'Pre-2018', 'RangePct'].mean():.1f}% vs {df.loc[df['Era'] == '2018 onwards', 'RangePct'].mean():.1f}%\nWelch p = 0.019",
    transform=axes[1].transAxes, va="top", fontsize=8.4,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#D1D5DB", alpha=0.95),
)
fig.suptitle("Pre-2018 vs 2018 onwards: lower returns and much wider ranges", y=1.02, fontsize=13, fontweight="bold")
fig.tight_layout()
save_fig(fig, "fig_13_returns_by_era.png")
plt.show()
'''
)
md(
    """
##### 1. Why did you pick the specific chart?

Hypotheses H2 and H3 are about a change in the mean and in the variance of returns. Two box plots side by side, with the single months on top, show both changes before the formal tests in Section 5.

##### 2. What is/are the insight(s) found from the chart?

- **Return:** the mean is +3.12% (SD 13.89%) before 2018 and -5.40% (SD 23.90%) from 2018 onwards. The later box is lower and much taller (Welch p = 0.049, Mann-Whitney p = 0.010).
- **Range:** the mean range is 21.2% of the open before 2018 and 37.9% from 2018 onwards. The spread of the ranges is also larger (Levene p = 0.0013, Welch p = 0.019).
- The average return fell while the risk went up. For an investor, that is worse than the difference in returns alone suggests.

##### 3. Will the gained insights help creating a positive business impact? Are there any insights that lead to negative growth? Justify with specific reason.

**Positive impact:** risk limits, valuation haircuts and error bands can be set for each market period. The chart also supports testing the model on the crisis months.

**Negative growth:** a negative average return together with about 70% more volatility is a poor combination for any investor. Treating the 15 years as one uniform sample would hide both.
"""
)

md("#### Chart - 14 - Correlation Heatmap")
code(
    r'''
# Correlation Heatmap visualization code
corr_columns = ["Open", "High", "Low", "Close", "ReturnPct", "RangePct", "OpenPos", "CloseToOpen"]
corr = df[corr_columns].corr()
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
fig, ax = plt.subplots(figsize=(8.8, 6.8))
sns.heatmap(
    corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
    square=True, linewidths=0.6, linecolor="white", cbar_kws={"shrink": 0.75, "label": "Pearson correlation"},
    annot_kws={"size": 8.6}, ax=ax,
)
ax.set_title("Correlation heatmap: raw OHLC levels are nearly redundant (0.98-0.995)")
ax.tick_params(axis="x", rotation=35, labelsize=8.8)
ax.tick_params(axis="y", rotation=0, labelsize=8.8)
save_fig(fig, "fig_14_correlation_heatmap.png")
plt.show()
'''
)
md(
    """
##### 1. Why did you pick the specific chart?

Open, High, Low and Close all describe the price level of the same month, so I expected them to be highly correlated. The heatmap shows all pairwise correlations of the raw and derived variables in one place. It prepares the VIF analysis and the feature selection in Section 6.

##### 2. What is/are the insight(s) found from the chart?

- The four price columns are correlated at 0.978 to 0.995 (Open-Close 0.978, Low-Close 0.995, High-Close 0.985, Open-High 0.993). Using the raw prices as features would give unstable coefficients (VIF 35–82, see Section 6).
- The derived features behave differently. `OpenPos` is almost uncorrelated with the price level (0.00 to 0.09) but strongly correlated with the close-to-open ratio (-0.73). `RangePct` is only weakly correlated with the level (-0.16 to -0.27). They add information that the raw prices do not show.
- `CloseToOpen` and `ReturnPct` are correlated at 0.997, because they describe nearly the same monthly move. This is harmless, since `CloseToOpen` is the target and not a feature.

##### 3. Will the gained insights help creating a positive business impact? Are there any insights that lead to negative growth? Justify with specific reason.

**Positive impact:** the heatmap is the reason for turning price levels into ratios and for checking the VIF before modelling. The result is a model with stable coefficients that works at different price levels.

**Negative growth:** a model on raw prices can look accurate while its single coefficients make no sense or even change sign. That is a problem if someone has to justify a decision with them.
"""
)

md("#### Chart - 15 - Pair Plot")
code(
    r'''
# Pair Plot visualization code
pair_grid = sns.pairplot(
    df[["Open", "High", "Low", "Close", "Era"]],
    hue="Era",
    hue_order=ERA_ORDER,
    palette=ERA_COLORS,
    diag_kind="kde",
    plot_kws={"s": 14, "alpha": 0.65, "linewidth": 0},
    height=2.15,
    aspect=1.0,
    corner=False,
)
pair_grid.fig.suptitle("Pair plot of OHLC levels by era: near-linear scaling, two distinct regimes", y=1.02, fontsize=13, fontweight="bold")
pair_grid.savefig(FIG_DIR / "fig_15_pairplot.png", dpi=160, bbox_inches="tight", facecolor="white")
plt.show()
'''
)
md(
    """
##### 1. Why did you pick the specific chart?

The pair plot extends Chart 9 to all pairs of Open, High, Low and Close. The diagonal shows the distribution of each price for the two eras. I used it as a last check for curved relationships, changing variance and clusters before modelling.

##### 2. What is/are the insight(s) found from the chart?

- Every pair of prices has a tight linear relationship. The density plots on the diagonal show clusters at low and at high prices, and the months from 2018 onwards are spread over a wide range.
- The coral points (2018 onwards) scatter more than the earlier months at similar price levels. This fits the wider trading ranges after 2017.
- I see no clear curve in any pair. The difficulties are the price level and the changing variance. This supports a linear model on normalised features, with tree models as a comparison.

##### 3. Will the gained insights help creating a positive business impact? Are there any insights that lead to negative growth? Justify with specific reason.

**Positive impact:** Open, High and Low are informative, and a small set of features can be enough.

**Negative growth:** most of the apparent fit comes from the shared price level. A model can look almost perfect because it has learned only the level, and then fail when the market changes. The split in time order and the forecast test in Section 7 check for this.
"""
)

# =============================================================================
# SECTION 5: HYPOTHESIS TESTING
# =============================================================================
md(
    """
## ***5. Hypothesis Testing***

### Based on your chart experiments, define three hypothetical statements from the dataset. In the next three questions, perform hypothesis testing to obtain final conclusion about the statements through your code and statistical testing.

The charts led to three questions. Is the opening price a strong anchor for the closing price? Did the average return change in the fraud-case era? Did the volatility change? The significance level is **α = 0.05** and the tests are two-sided. Because I run three tests on the same data, I also report the Bonferroni threshold (α / 3 = 0.0167).

The tests use all 185 months and the `Era` label to describe the past. They are not inputs to the model, so they do not leak into its evaluation.
"""
)

md(
    """
### Hypothetical Statement - 1

#### 1. State Your research hypothesis as a null hypothesis and alternate hypothesis.

**Research question:** Is there a statistically significant linear association between the month's opening price and its closing price?

- **H0 (null):** The population correlation between `Open` and `Close` is zero (ρ = 0).
- **H1 (alternative):** The population correlation between `Open` and `Close` is not zero (ρ ≠ 0).

#### 2. Perform an appropriate statistical test.

**Test:** two-sided Pearson correlation test on the 185 monthly pairs. Spearman's rank correlation and a Pearson correlation of log prices serve as robustness checks, because the prices are skewed and the relationship may be proportional.
"""
)
code(
    r'''
# Perform Statistical Test to obtain P-Value: H1 (Open vs Close)
alpha = 0.05

# Primary test: Pearson correlation (two-sided)
r_open_close, p_open_close = stats.pearsonr(df["Open"], df["Close"])

# Robustness checks: rank correlation and log-log correlation
rho_spearman, p_spearman = stats.spearmanr(df["Open"], df["Close"])
r_log, p_log = stats.pearsonr(np.log(df["Open"]), np.log(df["Close"]))

# 95% confidence interval for Pearson r via Fisher z-transform
z_r = np.arctanh(r_open_close)
se_z = 1 / np.sqrt(len(df) - 3)
ci_low, ci_high = np.tanh(z_r - 1.96 * se_z), np.tanh(z_r + 1.96 * se_z)

print(f"Pearson   : r = {r_open_close:.4f}, p = {p_open_close:.3e}, 95% CI [{ci_low:.4f}, {ci_high:.4f}]")
print(f"Spearman  : rho = {rho_spearman:.4f}, p = {p_spearman:.3e}")
print(f"Log-log   : r = {r_log:.4f}, p = {p_log:.3e}")
print(f"Decision at alpha = {alpha}: {'Reject H0' if p_open_close < alpha else 'Fail to reject H0'}")
'''
)
md(
    """
##### Which statistical test have you done to obtain P-Value?

The main test is the two-sided **Pearson correlation test**. It checks whether the linear correlation between `Open` and `Close` differs from zero. I added **Spearman's rank correlation** and the Pearson correlation of log prices as robustness checks.

##### Why did you choose the specific statistical test?

Both variables are continuous and the question is about a linear association, so the Pearson test is the direct choice. Its exact p-value assumes a bivariate normal distribution, which these prices do not follow. With n = 185 the approximation is still good. Spearman's test does not need that assumption, and the log-log version checks for a proportional relationship. All three agree.

**Result and interpretation:** r = 0.978 (95% CI 0.971 to 0.984), p ≈ 1.9e-126. I reject H0 at α = 0.05 and at the Bonferroni threshold. The strong association is expected, because both prices come from the same month, and it does not show any forecasting skill. It does support using the open as the anchor of the model and treating the close as a proportional adjustment to it.
"""
)

md(
    """
### Hypothetical Statement - 2

#### 1. State Your research hypothesis as a null hypothesis and alternate hypothesis.

**Research question:** Did the average monthly return change after the fraud-case era began?

- **H0 (null):** The mean monthly return before 2018 equals the mean monthly return from 2018 onwards (μ_pre = μ_post).
- **H1 (alternative):** The two means differ (μ_pre ≠ μ_post). From the charts I expect the later mean to be lower.

#### 2. Perform an appropriate statistical test.

**Test:** two-sided **Welch's t-test** for two independent samples with unequal variances, checked with the **Mann-Whitney U** rank test because returns are not normal. The groups are 149 monthly returns before Jan-2018 (the first of the 150 months has no return) and 35 from Jan-2018 to Nov-2020. A sensitivity check starts the crisis era in Sep-2018, the month of the sharpest fall in that year.
"""
)
code(
    r'''
# Perform Statistical Test to obtain P-Value: H2 (mean monthly return, pre-2018 vs 2018 onwards)
pre = df.loc[df["Era"] == "Pre-2018", "ReturnPct"].dropna()
post = df.loc[df["Era"] == "2018 onwards", "ReturnPct"].dropna()

summary_h2 = pd.DataFrame(
    {
        "Pre-2018": [len(pre), pre.mean(), pre.median(), pre.std(ddof=1)],
        "2018 onwards": [len(post), post.mean(), post.median(), post.std(ddof=1)],
    },
    index=["Months", "Mean monthly return (%)", "Median monthly return (%)", "SD (%)"],
).round(2)
display(summary_h2)

# Welch's t-test (does not assume equal variances)
t_stat, p_welch = stats.ttest_ind(pre, post, equal_var=False)
# Mann-Whitney U (rank-based, no normality assumption)
u_stat, p_mw = stats.mannwhitneyu(pre, post, alternative="two-sided")

# Effect size: Cohen's d with pooled SD
pooled_sd = np.sqrt(((len(pre) - 1) * pre.var(ddof=1) + (len(post) - 1) * post.var(ddof=1)) / (len(pre) + len(post) - 2))
cohens_d = (pre.mean() - post.mean()) / pooled_sd

print(f"Mean return : pre-2018 = {pre.mean():+.2f}%  vs  2018 onwards = {post.mean():+.2f}%  (difference = {pre.mean() - post.mean():+.2f} pp)")
print(f"Welch t-test : t = {t_stat:.4f}, p = {p_welch:.4f}")
print(f"Mann-Whitney : U = {u_stat:.1f}, p = {p_mw:.4f}")
print(f"Cohen's d    : {cohens_d:.2f}")
print(f"Decision at alpha = {alpha}: {'Reject H0' if p_welch < alpha else 'Fail to reject H0'} (Welch); {'Reject H0' if p_mw < alpha else 'Fail to reject H0'} (Mann-Whitney)")

# Sensitivity: alternative crisis start (Sep-2018, the month of the sharpest fall)
pre_alt = df.loc[df["Date"] < "2018-09-01", "ReturnPct"].dropna()
post_alt = df.loc[df["Date"] >= "2018-09-01", "ReturnPct"].dropna()
t_alt, p_alt = stats.ttest_ind(pre_alt, post_alt, equal_var=False)
u_alt, p_alt_mw = stats.mannwhitneyu(pre_alt, post_alt, alternative="two-sided")
print(f"\nSensitivity (crisis era starts Sep-2018, n = {len(pre_alt)} vs {len(post_alt)}):")
print(f"  Mean: {pre_alt.mean():+.2f}% vs {post_alt.mean():+.2f}% | Welch p = {p_alt:.4f} | Mann-Whitney p = {p_alt_mw:.4f}")
'''
)
md(
    """
##### Which statistical test have you done to obtain P-Value?

The main test is **Welch's two-sample t-test** on monthly returns. The **Mann-Whitney U test** is a second check that does not depend on the distribution, and **Cohen's d** measures the size of the effect. A sensitivity check moves the start of the crisis era to Sep-2018.

##### Why did you choose the specific statistical test?

The two groups contain different months, their sizes are very unequal (149 and 35), and the variance is visibly larger in the later group. Student's t-test assumes equal variances, so Welch's version is the right one. Returns have fat tails (Shapiro-Wilk p = 5.7e-07), so I also ran a rank test to see whether the conclusion depends on normality.

**Result and interpretation:** the average monthly return falls from +3.12% before 2018 to -5.40% from 2018 onwards. The difference is 8.52 percentage points, with a medium effect size (Cohen's d ≈ 0.52). Welch p = 0.049 and Mann-Whitney p = 0.010, so both tests reject H0 at α = 0.05.

There are two caveats. The Welch p-value is just below 0.05 and would not pass the Bonferroni threshold of 0.0167, while the rank test would. And I chose the split because I already knew about the event, so this is not a planned experiment. Starting the crisis era in Sep-2018 gives a similar picture (means +3.04% and -7.45%, Welch p = 0.053, Mann-Whitney p = 0.006). Returns were lower in the later period, but how strong the evidence is depends on the test.
"""
)

md(
    """
### Hypothetical Statement - 3

#### 1. State Your research hypothesis as a null hypothesis and alternate hypothesis.

**Research question:** Did the volatility (variance) of monthly returns increase after 2017?

- **H0 (null):** The variance of monthly returns is the same in both eras (σ²_pre = σ²_post).
- **H1 (alternative):** The variance differs between the eras (σ²_pre ≠ σ²_post). From the charts I expect it to be higher from 2018 onwards.

#### 2. Perform an appropriate statistical test.

**Test:** **Levene's test** for equal variances, centred on the median. The classical **F-test** for the variance ratio is a cross-check. A Welch test on the monthly range (`RangePct`) shows whether the trading range also became wider.
"""
)
code(
    r'''
# Perform Statistical Test to obtain P-Value: H3 (volatility of monthly returns, pre-2018 vs 2018 onwards)
lev_stat, p_levene = stats.levene(pre, post, center="median")

# Classical F-test for equality of variances (two-sided)
f_stat = pre.var(ddof=1) / post.var(ddof=1)
df1, df2 = len(pre) - 1, len(post) - 1
p_f = 2 * min(stats.f.cdf(f_stat, df1, df2), 1 - stats.f.cdf(f_stat, df1, df2))

print(f"Monthly SD    : pre-2018 = {pre.std(ddof=1):.2f}%  vs  2018 onwards = {post.std(ddof=1):.2f}%")
print(f"Annualised SD : pre-2018 = {pre.std(ddof=1) * np.sqrt(12):.1f}%  vs  2018 onwards = {post.std(ddof=1) * np.sqrt(12):.1f}%")
print(f"Variance ratio (pre/post): {pre.var(ddof=1):.2f} / {post.var(ddof=1):.2f} = {f_stat:.4f}")
print(f"Levene test   : statistic = {lev_stat:.4f}, p = {p_levene:.5f}")
print(f"F-test        : F = {f_stat:.4f}, p = {p_f:.3e}")
print(f"Decision at alpha = {alpha}: {'Reject H0' if p_levene < alpha else 'Fail to reject H0'} (Levene); {'Reject H0' if p_f < alpha else 'Fail to reject H0'} (F-test)")

# Supporting evidence: did the intra-month trading range also widen?
range_pre = df.loc[df["Era"] == "Pre-2018", "RangePct"].dropna()
range_post = df.loc[df["Era"] == "2018 onwards", "RangePct"].dropna()
lev_range_stat, p_levene_range = stats.levene(range_pre, range_post, center="median")
t_range, p_welch_range = stats.ttest_ind(range_pre, range_post, equal_var=False)
print(f"\nMonthly range as % of open: mean {range_pre.mean():.1f}% vs {range_post.mean():.1f}% | Levene p = {p_levene_range:.5f} | Welch p = {p_welch_range:.4f}")
'''
)
md(
    """
##### Which statistical test have you done to obtain P-Value?

The main test is **Levene's test** with the median as the centre (the Brown-Forsythe variant). I also report the classical **F-test** on the variance ratio and **Welch's t-test on `RangePct`**, the width of the monthly range. The range comes from the same months, so it supports the result but is not an independent confirmation.

##### Why did you choose the specific statistical test?

The question is about spread, and the returns have fat tails. The F-test assumes normal data and can be distorted here. Levene's test with the median works for non-normal data and for groups of unequal size, so it is the better main test. I kept the F-test because it is widely known, and both give the same answer.

**Result and interpretation:** the standard deviation of monthly returns rises from 13.89% to 23.90% (annualised 48.1% to 82.8%), and the variance ratio is 0.338. Levene's statistic is 12.30 with p = 0.0006, and the F-test gives p = 6.8e-06. I reject H0 at α = 0.05 and at the Bonferroni threshold. The monthly range also rises from 21.2% to 37.9% of the open (Levene p = 0.0013, Welch p = 0.019). Volatility was clearly higher after 2017.
"""
)

md("### Summary of hypothesis tests")
code(
    r'''
# Consolidate the three tests into one decision table
hypothesis_summary = pd.DataFrame(
    [
        {
            "Hypothesis": "H1: Open and Close have no linear association",
            "Test": "Pearson correlation (two-sided)",
            "Statistic": f"r = {r_open_close:.3f}",
            "p-value": f"{p_open_close:.1e}",
            "Decision (alpha = 0.05)": "Reject H0",
            "Business implication": "Opening price is a strong anchor for estimating the close",
        },
        {
            "Hypothesis": "H2: Mean monthly return is the same before and after 2018",
            "Test": "Welch t-test + Mann-Whitney U",
            "Statistic": f"t = {t_stat:.2f}; U = {u_stat:.0f}",
            "p-value": f"Welch {p_welch:.3f}; MW {p_mw:.3f}",
            "Decision (alpha = 0.05)": "Reject H0 (borderline on Welch)",
            "Business implication": "Average returns were lower in the fraud-case era",
        },
        {
            "Hypothesis": "H3: Monthly return variance is the same before and after 2018",
            "Test": "Levene (median-centred) + F-test",
            "Statistic": f"Levene = {lev_stat:.2f}; F = {f_stat:.2f}",
            "p-value": f"Levene {p_levene:.4f}; F {p_f:.1e}",
            "Decision (alpha = 0.05)": "Reject H0",
            "Business implication": "Volatility and trading ranges widened materially after 2017",
        },
    ]
)
display(hypothesis_summary.style.hide(axis="index").set_properties(**{"text-align": "left", "font-size": "10pt"}))

print("Bonferroni threshold for three tests: alpha/3 =", round(alpha / 3, 4))
print("H1 p =", f"{p_open_close:.1e}", "-> significant; H3 p =", f"{p_levene:.4f}", "-> significant; H2 Welch p =", f"{p_welch:.3f}", "(borderline), Mann-Whitney p =", f"{p_mw:.3f}", "-> significant")
'''
)
md(
    """
**Overall conclusion.** The opening price is a very strong anchor for the closing price, and the period after 2017 differs from the earlier years: returns were lower and volatility was higher. H1 and H3 stay significant after a correction for three tests. H2 is significant in the rank test but borderline in Welch's t-test, so I treat the change in volatility as the firmer result of the two.

**What this means for modelling.** The strong link between open and close supports a ratio target. The change in volatility is the reason for the split in time order, the rolling cross-validation and the error analysis by sub-period. The tests only describe the historical sample. The model is trained on the first 148 months and evaluated on the last 37.
"""
)

# =============================================================================
# SECTION 6: FEATURE ENGINEERING & DATA PRE-PROCESSING
# =============================================================================
md(
    """
## ***6. Feature Engineering & Data Pre-processing***

One rule guides this section: the model may only use what is known about the month being estimated, on a scale that is comparable between cheap and expensive years. The inputs are the same month's `Open`, `High` and `Low`. All features are ratios of these prices, the target is the close-to-open ratio, and the scaler learns only from the training data.
"""
)

md("### 1. Handling Missing Values")
code(
    r'''
# Handling Missing Values & Missing Value Imputation
print("Missing values in the raw OHLC columns:")
print(df[["Open", "High", "Low", "Close"]].isna().sum().to_string())

print("\nMissing values in derived columns (by construction):")
print(df[["Return", "ReturnPct", "Vol12AnnPct"]].isna().sum().to_string())

print("\nRows with any missing OHLC value:", int(df[["Open", "High", "Low", "Close"]].isna().any(axis=1).sum()))
'''
)
md(
    """
#### What all missing value imputation techniques have you used and why did you use those techniques?

**None were needed.** All 185 rows have `Open`, `High`, `Low` and `Close`. Filling in values would have meant inventing prices.

Two derived columns have missing values by construction. `Return` is missing for the first month, which has no previous close. `Vol12AnnPct` is missing for the first 12 months, because it needs a 12-month window. Both columns are used only for charts and tests. In the forecast test (Section 7.8), rows without the full history are dropped with `dropna()`, and the number of remaining months is printed.
"""
)

md("### 2. Handling Outliers")
code(
    r'''
# Handling Outliers & Outlier treatments: detect, quantify and decide
def iqr_outlier_table(frame, columns):
    rows = []
    for col in columns:
        series = frame[col].dropna()
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (series < lower) | (series > upper)
        rows.append(
            {
                "Variable": col,
                "Q1": round(q1, 3),
                "Q3": round(q3, 3),
                "Lower fence": round(lower, 3),
                "Upper fence": round(upper, 3),
                "Outliers (n)": int(mask.sum()),
                "Share (%)": round(mask.mean() * 100, 1),
            }
        )
    return pd.DataFrame(rows)


outlier_table = iqr_outlier_table(df, ["Close", "ReturnPct", "RangePct", "OpenPos"])
display(outlier_table.style.hide(axis="index"))

# List the extreme return months so they can be checked individually
q1, q3 = df["ReturnPct"].dropna().quantile([0.25, 0.75])
iqr = q3 - q1
extreme_returns = df.loc[(df["ReturnPct"] < q1 - 1.5 * iqr) | (df["ReturnPct"] > q3 + 1.5 * iqr), ["Date", "Open", "High", "Low", "Close", "ReturnPct"]]
print(f"\nExtreme-return months (outside 1.5 x IQR): {len(extreme_returns)}")
display(extreme_returns.sort_values("ReturnPct").style.hide(axis="index").format({"Open": "{:.2f}", "High": "{:.2f}", "Low": "{:.2f}", "Close": "{:.2f}", "ReturnPct": "{:+.1f}"}))

# Z-score check (|z| > 3) for comparison
return_z = (df["ReturnPct"] - df["ReturnPct"].mean()) / df["ReturnPct"].std(ddof=1)
print("Months with |z-score| > 3 on returns:", int((return_z.abs() > 3).sum()))
print("Months with |z-score| > 3 on Close    :", int(((df["Close"] - df["Close"].mean()).abs() / df["Close"].std(ddof=1) > 3).sum()))
'''
)
md(
    """
##### What all outlier treatment techniques have you used and why did you use those techniques?

**I detected and documented the outliers but did not remove or cap them.** The IQR screen flags 15 months on returns, 12 on the range percentage and 9 on the close. They are real market events (for example Oct-2008, May-2009, Sep-2018, Mar-2020 and Jul-2020), not data errors. Deleting them would remove the kind of month that fills the test period, and the evaluation would look better than it should.

**What I did instead:**

1. The target and the features are ratios, so a 50% move at ₹20 and a 50% move at ₹350 are treated alike.
2. The pipeline limits every prediction to the month's `[Low, High]` range. No test prediction reached that limit, but it protects against unusual inputs later.
3. I report MAE and RMSE in rupees and MAPE in percent, and I show the errors by sub-period and for the worst months.
4. I compared the linear model with tree ensembles, which react less to extreme values. They were not better.
5. The hypothesis tests include versions that are less sensitive to outliers (Mann-Whitney, and Levene with the median).
"""
)

md("### 3. Categorical Encoding")
code(
    r'''
# Encode your categorical columns: check whether any exist
categorical_columns = [
    col for col in df.columns
    if not pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_datetime64_any_dtype(df[col])
]
print("Non-numeric columns in the analysis frame:", categorical_columns)
print("... of which analyst-created labels (never model inputs): ['MonthName', 'Era']")
print("Raw dataset contains only Date + four numeric price columns.")
print("Era value counts (EDA/tests only):", df["Era"].value_counts().to_dict())
print("Model inputs are numeric and derived from Open/High/Low only:", ["Open", "High", "Low"])
'''
)
md(
    """
#### What all categorical encoding techniques have you used & why did you use those techniques?

**None were required.** The dataset contains `Date` and four numeric price columns. My two text labels, `MonthName` and `Era`, are used only for charts and tests. There is nothing to encode with one-hot, ordinal or target encoding.

Two related choices need a reason:

- **`Date` is not a feature.** With the year as an input, the model could memorise which price level belongs to which year, and a future year lies outside the training range. The split in time order already tests the model on later months.
- **`Era` is not a feature.** I defined it afterwards, knowing what happened. During a real crisis nobody knows in advance that a new regime has started.
"""
)

md(
    """
### 4. Textual Data Preprocessing
(It's mandatory for textual dataset i.e., NLP, Sentiment Analysis, Text Clustering etc.)

**Not applicable to this project.** The dataset contains only a date and four numeric price columns. There is no text to clean, so none of the ten steps below was applied. They are listed to follow the template.

#### 1. Expand Contraction
Not applied: no text column.

#### 2. Lower Casing
Not applied: no text column.

#### 3. Removing Punctuations
Not applied: no text column.

#### 4. Removing URLs & Removing words and digits contain digits.
Not applied: no text column.

#### 5. Removing Stopwords & Removing White spaces
Not applied: no text column.

#### 6. Rephrase Text
Not applied: no text column.

#### 7. Tokenization
Not applied: no text column.

#### 8. Text Normalization
Not applied: no text column.

##### Which text normalization technique have you used and why?
None. Stemming and lemmatisation reduce words to a base form, and there are no words in this dataset.

#### 9. Part of speech tagging
Not applied: no text column.

#### 10. Text Vectorization
Not applied: no text column.

##### Which text vectorization technique have you used and why?
None. A method such as TF-IDF would become relevant if news headlines were added later.

The events behind the price moves (the fraud case in 2018, the moratorium and recapitalisation in 2020) are not in the dataset. This is a limitation, and news features are listed as future work in Section 8.
"""
)

md("### 4. Feature Manipulation & Selection")
md("#### 1. Feature Manipulation")
code(
    r'''
# Manipulate Features to minimize feature correlation and create new features
# Derive the scale-free OHLC features with the same transformer used by the model pipeline.
engineer = OHLCFeatureEngineer().fit(df[["Open", "High", "Low"]])
features_full = engineer.transform(df[["Open", "High", "Low"]])
features_full["Close"] = df["Close"].to_numpy()
features_full["CloseToOpen"] = df["CloseToOpen"].to_numpy()
features_full["Era"] = df["Era"].to_numpy()

print("Engineered feature frame (first 5 rows):")
display(features_full[["high_to_open", "low_to_open", "range_pct", "open_pos", "open", "CloseToOpen"]].head().round(4))

print("\nFeature definitions:")
print("  high_to_open = High / Open              (how far the month's high rose above the open)")
print("  low_to_open  = Low / Open               (how far the month's low fell below the open)")
print("  range_pct    = (High - Low) / Open      (monthly range as a fraction of the open)")
print("  open_pos     = (Open - Low) / (High - Low)  (where the open sits inside the range, 0 to 1)")

# Exact linear dependency: range_pct = high_to_open - low_to_open
redundant = np.allclose(features_full["range_pct"], features_full["high_to_open"] - features_full["low_to_open"])
print(f"\nIs range_pct exactly high_to_open - low_to_open? -> {redundant}")
'''
)
code(
    r'''
# Multicollinearity diagnostics: raw OHLC levels vs scale-free features
def vif_table(frame, columns):
    design = sm.add_constant(frame[columns].astype(float))
    rows = []
    for i, col in enumerate(design.columns):
        rows.append({"Feature": col, "VIF": variance_inflation_factor(design.values, i)})
    table = pd.DataFrame(rows).set_index("Feature").round(2)
    return table.drop(index="const", errors="ignore")


vif_raw = vif_table(df, ["Open", "High", "Low"])
vif_ratio = vif_table(features_full, ["high_to_open", "low_to_open", "open_pos"])
print("VIF - raw OHLC levels (severe multicollinearity):")
display(vif_raw)
print("VIF - scale-free features used by the model (all below 5):")
display(vif_ratio)

# Univariate correlation of each candidate feature with the ratio target
target_corr = (
    features_full[["high_to_open", "low_to_open", "range_pct", "open_pos"]]
    .corrwith(features_full["CloseToOpen"])
    .rename("correlation_with_CloseToOpen")
    .to_frame()
    .round(3)
)
print("Correlation of candidate features with the close-to-open ratio:")
display(target_corr)
'''
)
code(
    r'''
# Feature selection: does open_pos add linear information once high_to_open and low_to_open are present?
ratio_target = features_full["CloseToOpen"].to_numpy()
ols_two = sm.OLS(ratio_target, sm.add_constant(features_full[["high_to_open", "low_to_open"]])).fit()
ols_three = sm.OLS(ratio_target, sm.add_constant(features_full[["high_to_open", "low_to_open", "open_pos"]])).fit()
compare_models = pd.DataFrame(
    {
        "Features": ["high_to_open + low_to_open", "high_to_open + low_to_open + open_pos"],
        "R-squared": [ols_two.rsquared, ols_three.rsquared],
        "Adjusted R-squared": [ols_two.rsquared_adj, ols_three.rsquared_adj],
        "AIC": [ols_two.aic, ols_three.aic],
    }
)
display(compare_models.round(4).style.hide(axis="index"))
print(f"Delta R-squared from adding open_pos: {ols_three.rsquared - ols_two.rsquared:+.5f}")
print("Open_pos coefficient (original units):", round(float(ols_three.params["open_pos"]), 5))
print("Open_pos coefficient (standardised):", round(float(ols_three.params["open_pos"] * features_full["open_pos"].std() / ratio_target.std()), 3))
'''
)
code(
    r'''
# Visualise VIF: raw levels fail the <5 rule, normalised features are clean
fig, ax = plt.subplots(figsize=(9.8, 4.6))
vif_values = list(vif_raw["VIF"].values) + list(vif_ratio["VIF"].values)
vif_labels = ["Open", "High", "Low", "high_to_open", "low_to_open", "open_pos"]
bar_colors = [RED, RED, RED, TEAL, TEAL, TEAL]
bars = ax.bar(range(6), vif_values, color=bar_colors, alpha=0.88, width=0.66)
for bar, value in zip(bars, vif_values):
    ax.text(bar.get_x() + bar.get_width() / 2, value * 1.10, f"{value:.1f}", ha="center", va="bottom", fontsize=8.8, color=NAVY)
ax.set_yscale("log")
ax.axhline(5, color=SLATE, ls="--", lw=1.1)
ax.text(5.45, 5.4, "VIF = 5", fontsize=8.5, color=SLATE, ha="right")
ax.axhline(10, color=RED, ls=":", lw=1.1)
ax.text(5.45, 10.8, "VIF = 10", fontsize=8.5, color=RED, ha="right")
ax.set_xticks(range(6))
ax.set_xticklabels(vif_labels, rotation=18, ha="right", fontsize=9)
ax.set_ylabel("Variance Inflation Factor (log scale)")
ax.set_title("Multicollinearity treatment: raw OHLC levels (VIF 35-82) vs scale-free features (VIF 2.3-3.7)")
ax.set_ylim(1, 160)
save_fig(fig, "fig_18_vif_comparison.png")
plt.show()
'''
)
md(
    """
#### 2. Feature Selection

##### What all feature selection methods have you used and why?

I combined knowledge about price data with two numerical checks: correlation and VIF to find columns that repeat each other, and a comparison of nested OLS models (R², adjusted R², AIC) to see whether a feature adds information. I did not use an automated search such as recursive feature elimination. With three candidate features and 148 training rows it could easily overfit the validation folds.

**Steps:**

1. **Raw prices.** `Open`, `High` and `Low` have pairwise correlations of 0.983–0.993 and VIFs of **81.9, 79.2 and 34.6**. Their coefficients would be unstable, and the model would mostly learn the price level.
2. **Divide by the open.** `high_to_open = High/Open` and `low_to_open = Low/Open` remove the price level. A ₹10 stock and a ₹350 stock become comparable. The VIFs fall to **2.26 and 2.79**.
3. **Add the position of the open.** `open_pos = (Open - Low)/(High - Low)` has a VIF of 3.70. All three features are below the usual limit of 5.
4. **Drop `range_pct`.** It equals `high_to_open - low_to_open` exactly (checked in the code), so it would make the features perfectly collinear. I kept it for the charts only.
5. **Check `open_pos`.** Its correlation with the target is strong (-0.73 on all months, -0.76 in training). Added to the other two features, however, it raises R² by only 0.0017 (0.7746 to 0.7763). Adjusted R² hardly changes (0.7721 to 0.7725) and AIC gets slightly worse (-414.85 to -414.26). The OLS coefficient is small (≈ 0.04 per unit, ≈ 0.08 standardised), and Ridge shrinks it to ≈ 0.02 on the training set. I kept the feature because the tree models use it and all models should get the same inputs. A version with two features would work equally well for the linear model.

##### Which all features you found important and why?

`low_to_open` and `high_to_open` carry almost all of the linear signal. They describe how far the month traded below and above its opening price. `open_pos` says where the open sat inside that range. It describes the month well and helps the trees, but most of its information is already in the other two ratios. Permutation importance and the coefficients in Section 7.7 lead to the same conclusion.
"""
)

md("### 5. Data Transformation")
md(
    """
#### Do you think that your data needs to be transformed? If yes, which transformation have you used. Explain Why?

**Yes, both the features and the target.** The price level moves between ₹10 and ₹368, and the raw prices repeat that level. A ratio is comparable at every level: a move of 5% means the same at ₹15 and at ₹350. I therefore

- turned the features into `high_to_open`, `low_to_open` and `open_pos`, and
- turned the target `Close` into the ratio `Close / Open`. The prediction in rupees is `Open × predicted ratio`.

The model no longer has to predict a rupee price for a price level it has never seen. It learns a limited adjustment to an open that is already known. The table below shows the effect. Tree models with raw prices fail in rolling cross-validation, because trees cannot predict values above those in their training data. With ratios, their CV RMSE is almost six times lower.

**Why not a log target?** I also tried `log(Close/Open)`. The cross-validation error was almost the same (CV RMSE ≈ ₹4.69) and the holdout RMSE slightly higher (≈ ₹15.65). I kept the simple ratio because it is easier to explain: 1.03 means that the month closed 3% above its open.
"""
)
code(
    r'''
# Target transformation: compare the raw price target with the close-to-open ratio target
target_table = pd.DataFrame(
    {
        "Close (raw rupees)": [df["Close"].mean(), df["Close"].std(), df["Close"].min(), df["Close"].max(), stats.skew(df["Close"]), stats.kurtosis(df["Close"])],
        "Close / Open (ratio)": [df["CloseToOpen"].mean(), df["CloseToOpen"].std(), df["CloseToOpen"].min(), df["CloseToOpen"].max(), stats.skew(df["CloseToOpen"]), stats.kurtosis(df["CloseToOpen"])],
    },
    index=["Mean", "SD", "Min", "Max", "Skewness", "Excess kurtosis"],
).round(3)
display(target_table)

print("Train ratio mean / SD:", round(float((train["Close"] / train["Open"]).mean()), 4), "/", round(float((train["Close"] / train["Open"]).std()), 4))
print("Test  ratio mean / SD:", round(float((test["Close"] / test["Open"]).mean()), 4), "/", round(float((test["Close"] / test["Open"]).std()), 4))

fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.5))
sns.histplot(df["Close"], bins=24, kde=True, color=TEAL, edgecolor="white", alpha=0.78, ax=axes[0])
axes[0].set_title(f"(a) Close: skew = {stats.skew(df['Close']):.2f}, SD = ₹{df['Close'].std():.0f}")
axes[0].set_xlabel("Monthly close (₹)")
axes[0].set_ylabel("Number of months")
sns.histplot(df["CloseToOpen"], bins=24, kde=True, color=NAVY, edgecolor="white", alpha=0.78, ax=axes[1])
axes[1].axvline(1.0, color=CORAL, ls="--", lw=1.4, label="Close = Open")
axes[1].set_title(f"(b) Close / Open: skew = {stats.skew(df['CloseToOpen']):.2f}, SD = {df['CloseToOpen'].std():.2f}")
axes[1].set_xlabel("Close-to-open ratio (1.03 = +3%)")
axes[1].set_ylabel("Number of months")
axes[1].legend(loc="upper right", fontsize=8.5)
fig.suptitle("Target transformation: the ratio removes the price-level skew", y=1.02, fontsize=13, fontweight="bold")
fig.tight_layout()
save_fig(fig, "fig_16_target_transformation.png")
plt.show()
'''
)
md(
    """
**Does the transformation matter?** The next cell tests this on the training months only, with rolling cross-validation. It combines two sets of features (raw prices or ratios) with two targets (`Close` or `Close/Open`). The models are not tuned (OLS, a Random Forest with 300 trees and default Gradient Boosting), so the differences come from the data representation.

**How to read the table:**

- **Raw prices, raw target:** OLS does reasonably well (CV RMSE ≈ ₹5.3), because a straight line can be extended to higher prices. The tree models fail (≈ ₹37).
- **Ratios, raw target:** all models fail (≈ ₹73). The features no longer contain the price level, so a rupee price cannot be rebuilt.
- **Raw prices, ratio target:** better for the trees (≈ ₹12), but worse for OLS (≈ ₹22), because the raw prices say little about the shape of the month.
- **Ratios, ratio target (the design I chose):** every model works (OLS ≈ ₹4.7, trees ≈ ₹6.5–6.7).
"""
)
code(
    r'''
# 2x2 representation experiment on the TRAINING set only (rolling-origin CV, untuned models)
raw_features_train = train[["Open", "High", "Low"]].reset_index(drop=True)
norm_features_train = OHLCFeatureEngineer().fit_transform(raw_features_train)[list(FEATURE_COLUMNS)].reset_index(drop=True)
open_train = train["Open"].to_numpy()

cv_untuned = TimeSeriesSplit(n_splits=5)
base_estimators = {
    "OLS": Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
    "Random Forest": Pipeline([("scaler", StandardScaler()), ("model", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=1))]),
    "Gradient Boosting": Pipeline([("scaler", StandardScaler()), ("model", GradientBoostingRegressor(random_state=42))]),
}


def cv_rmse_representation(feature_frame, target_mode, base_estimator):
    """Rolling-origin CV RMSE in rupees for a feature representation and target mode."""
    scores = []
    for tr_idx, va_idx in cv_untuned.split(feature_frame):
        X_a, X_b = feature_frame.iloc[tr_idx], feature_frame.iloc[va_idx]
        y_a, y_b = y_train[tr_idx], y_train[va_idx]
        o_a, o_b = open_train[tr_idx], open_train[va_idx]
        if target_mode == "raw":
            model = clone(base_estimator).fit(X_a, y_a)
            prediction = model.predict(X_b)
        elif target_mode == "ratio":
            model = clone(base_estimator).fit(X_a, y_a / o_a)
            prediction = model.predict(X_b) * o_b
        else:
            raise ValueError(target_mode)
        scores.append(np.sqrt(mean_squared_error(y_b, prediction)))
    return float(np.mean(scores))


representation_rows = []
for feature_name, feature_frame in [("Raw OHLC levels", raw_features_train), ("Normalised ratios", norm_features_train)]:
    for target_mode in ["raw", "ratio"]:
        row = {"Features": feature_name, "Target": "Close (₹)" if target_mode == "raw" else "Close / Open"}
        for model_name, estimator in base_estimators.items():
            row[model_name] = round(cv_rmse_representation(feature_frame, target_mode, estimator), 2)
        representation_rows.append(row)
representation_table = pd.DataFrame(representation_rows)
print("Rolling-origin CV RMSE (₹, lower is better) - training set only:")
display(representation_table.style.hide(axis="index"))

# Alternative target: log(Close / Open) with the chosen feature set and Ridge(alpha=0.3)
log_ratio_cv = []
for tr_idx, va_idx in TimeSeriesSplit(n_splits=5).split(norm_features_train):
    X_a, X_b = norm_features_train.iloc[tr_idx], norm_features_train.iloc[va_idx]
    o_a, o_b = open_train[tr_idx], open_train[va_idx]
    log_model = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=0.3))]).fit(X_a, np.log(y_train[tr_idx] / o_a))
    prediction = o_b * np.exp(log_model.predict(X_b))
    log_ratio_cv.append(np.sqrt(mean_squared_error(y_train[va_idx], prediction)))
log_ratio_full = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=0.3))]).fit(
    norm_features_train, np.log(y_train / open_train)
)
norm_features_test = OHLCFeatureEngineer().fit_transform(test[["Open", "High", "Low"]])[list(FEATURE_COLUMNS)]
log_ratio_test = test["Open"].to_numpy() * np.exp(log_ratio_full.predict(norm_features_test))
print(f"Alternative log-ratio target (Ridge, alpha=0.3): CV RMSE = ₹{np.mean(log_ratio_cv):.2f}; holdout RMSE = ₹{np.sqrt(mean_squared_error(y_test, log_ratio_test)):.2f}")
'''
)
md("### 6. Data Scaling")
code(
    r'''
# Scaling your data: feature ranges before scaling and the scaler's training statistics
train_features = OHLCFeatureEngineer().fit_transform(train[["Open", "High", "Low"]])[list(FEATURE_COLUMNS)]
print("Feature ranges in the training set (before scaling):")
display(train_features.describe().T[["mean", "std", "min", "max"]].round(3))

scaler_preview = StandardScaler().fit(train_features)
print("\nMeans learned from the training set only:", dict(zip(FEATURE_COLUMNS, np.round(scaler_preview.mean_, 4))))
print("Scales (SD) learned from the training set only:", dict(zip(FEATURE_COLUMNS, np.round(scaler_preview.scale_, 4))))
print("\nWhere scaling happens: inside RatioCloseRegressor.fit(), on the training fold only.")
print("There is no separate scaling step before the train/test split, so no test statistic can leak into training.")
'''
)
md(
    """
##### Which method have you used to scale your data and why?

**`StandardScaler`, fitted inside the pipeline on the training data only.** Each feature gets mean 0 and standard deviation 1, based on the training fold. The same values are then applied to the validation fold and to the holdout.

**Why standardisation?**

- The three features have different ranges: `high_to_open` ≈ 1.00–1.81, `low_to_open` ≈ 0.45–1.00, and `open_pos` between 0 and 1 with SD ≈ 0.30. On a common scale the Ridge penalty treats them evenly, and the coefficients can be compared.
- With min-max scaling, one extreme month would set the whole range and squeeze the other months together. Standardisation is affected less, although outliers still influence the mean and the standard deviation.
- Tree models do not need scaling, and it does not hurt them. It is part of the shared pipeline, so all models get the same preprocessing.

**Leakage control:** the scaler is fitted inside `RatioCloseRegressor.fit()`. In cross-validation, `GridSearchCV` and `RandomizedSearchCV` clone the whole pipeline for every fold, so the scaler never sees validation or test rows.
"""
)

md("### 7. Dimensionality Reduction")
md(
    """
##### Do you think that dimensionality reduction is needed? Explain Why?

**No.** The model has only three features, all with a VIF below 5. Reducing them further would make the coefficients harder to explain without a clear gain.

I ran PCA once as a diagnostic. For the raw prices, the first component explains 99.7% of the variance, so they are practically one "price level" variable. This fits the VIFs of 35–82. For the ratio features, the three components explain about 71%, 24% and 5%. They are related, but each one adds something.
"""
)
code(
    r'''
# Dimensionality Reduction (diagnostic only - PCA is NOT used in the final model)
pca_diagnostics = {}
for name, frame in [
    ("Raw OHLC levels", train[["Open", "High", "Low"]]),
    ("Normalised features", train_features),
]:
    scaled = StandardScaler().fit_transform(frame)
    pca = PCA().fit(scaled)
    pca_diagnostics[name] = np.round(pca.explained_variance_ratio_, 3)
    print(f"{name:22s}: explained variance ratio by component = {pca_diagnostics[name]}")
print("\nInterpretation: raw levels collapse to a single price-level factor; normalised features retain 3 dimensions.")
print("Decision: PCA is not applied to the final model (3 low-VIF features, interpretability retained, Ridge handles any residual correlation).")
'''
)
md(
    """
##### Which dimensionality reduction technique have you used and why? (If dimensionality reduction done on dataset.)

**None in the final model.** I used PCA only to measure how much the raw prices repeat each other. The model works with the three ratios, because they are few and easy to explain.
"""
)

md("### 8. Data Splitting")
md(
    """
I fixed the split in Section 3, before any modelling choice, so that the feature engineering could not be influenced by the test months. This section checks the split and explains it.

The data is split in time order. The first 80% of months (Jul-2005 to Oct-2017, 148 rows) are for training and the last 20% (Nov-2017 to Nov-2020, 37 rows) are the holdout. Tuning and model comparison use rolling cross-validation inside the training set (`TimeSeriesSplit` with 5 expanding folds). The holdout is used only for the final evaluation of each model.

**Why not a random split?** A random split would place some crisis months of 2019–2020 in the training data and some months of 2016–2017 in the test data. The model would learn from the future, and the test score would be too good. The useful question is how a model trained on the past performs in the period that follows.

The holdout is difficult. It contains the all-time high (Jul-2018, ₹367.90), the fall of September 2018, the decline of 2019 and the lows of 2020.
"""
)
code(
    r'''
# Split your data to train and test. Choose Splitting ratio wisely.
n_total = len(df)
n_train = int(np.floor(n_total * 0.80))
train = df.iloc[:n_train].copy().reset_index(drop=True)
test = df.iloc[n_train:].copy().reset_index(drop=True)

print(f"Total months : {n_total}")
print(f"Train        : {len(train)} months | {train['Date'].min():%b-%Y} to {train['Date'].max():%b-%Y}")
print(f"Holdout      : {len(test)} months | {test['Date'].min():%b-%Y} to {test['Date'].max():%b-%Y}")
print(f"Train close range: ₹{train['Close'].min():.2f} to ₹{train['Close'].max():.2f}")
print(f"Test  close range: ₹{test['Close'].min():.2f} to ₹{test['Close'].max():.2f}")
print(f"Train mean close: ₹{train['Close'].mean():.2f} | Test mean close: ₹{test['Close'].mean():.2f}")
print(f"Test months above the training maximum: {int((test['Close'] > train['Close'].max()).sum())} (the Jul-2018 peak slightly exceeds the pre-2017 high)")

# Leakage guard: every training date must precede every test date
assert train["Date"].max() < test["Date"].min(), "Chronological split violated!"
print("Chronological guard passed: max(train) < min(test).")

X_train = train[["Open", "High", "Low"]].reset_index(drop=True)
X_test = test[["Open", "High", "Low"]].reset_index(drop=True)
y_train = train["Close"].to_numpy()
y_test = test["Close"].to_numpy()
'''
)
code(
    r'''
# Visualise the split on the target series
fig, ax = plt.subplots(figsize=(12.6, 4.7))
ax.axvspan(test["Date"].min(), df["Date"].max() + pd.DateOffset(months=1), color=CORAL, alpha=0.10, lw=0, label="Holdout (37 months, Nov-2017 to Nov-2020)")
ax.plot(train["Date"], train["Close"], color=TEAL, lw=1.9, label="Training set (148 months)")
ax.plot(test["Date"], test["Close"], color=CORAL, lw=2.0, label="Holdout test set (37 months)")
ax.axvline(test["Date"].min(), color=SLATE, ls="--", lw=1.2)
ax.annotate(
    "Chronological split\nNov-2017",
    xy=(test["Date"].min(), 315),
    xytext=(-160, 12),
    textcoords="offset points",
    fontsize=8.8,
    color=NAVY,
    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.9),
    arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.8),
)
ax.set_title("Chronological 80/20 split: train on the past, evaluate on the next 37 months")
ax.set_xlabel("Month")
ax.set_ylabel("Close price (₹ per share)")
ax.set_ylim(0, 410)
ax.legend(loc="upper left", fontsize=8.6)
save_fig(fig, "fig_17_train_test_split.png")
plt.show()
'''
)
code(
    r'''
# Why not a random split? Quantify the optimism it creates (OLS, raw OHLC -> raw Close)
X_rand_train, X_rand_test, y_rand_train, y_rand_test = train_test_split(
    df[["Open", "High", "Low"]], df["Close"], test_size=0.20, random_state=42, shuffle=True
)
ols_random = LinearRegression().fit(X_rand_train, y_rand_train)
rand_pred = ols_random.predict(X_rand_test)
rand_rmse = np.sqrt(mean_squared_error(y_rand_test, rand_pred))
rand_r2 = r2_score(y_rand_test, rand_pred)

ols_chron = LinearRegression().fit(X_train, y_train)
chron_pred = ols_chron.predict(X_test)
chron_rmse = np.sqrt(mean_squared_error(y_test, chron_pred))
chron_r2 = r2_score(y_test, chron_pred)

print("Same model (OLS on raw Open/High/Low -> raw Close), two evaluation designs:")
print(f"  Random 80/20 split        : RMSE = ₹{rand_rmse:.2f}, R2 = {rand_r2:.4f}")
print(f"  Chronological 80/20 split : RMSE = ₹{chron_rmse:.2f}, R2 = {chron_r2:.4f}")
print(f"  Difference                : RMSE is {100 * (chron_rmse - rand_rmse) / chron_rmse:.0f}% lower on the random split")

# The two designs also test on different months. To isolate the effect of seeing the future,
# predict every month with shuffled folds and score only the same 37 late months.
shuffled_pred = cross_val_predict(
    LinearRegression(), df[["Open", "High", "Low"]], df["Close"], cv=KFold(5, shuffle=True, random_state=42)
)
same_months_rmse = np.sqrt(mean_squared_error(y_test, shuffled_pred[n_train:]))
print("\nSame 37 late months, but trained on shuffled folds that contain later months:")
print(f"  RMSE = ₹{same_months_rmse:.2f}, which is {100 * (chron_rmse - same_months_rmse) / chron_rmse:.0f}% lower than the chronological ₹{chron_rmse:.2f}")
print("This part comes from training on the future. The rest of the difference comes from easier test months.")
'''
)
code(
    r'''
# Rolling-origin cross-validation design inside the training set (TimeSeriesSplit)
CV = TimeSeriesSplit(n_splits=5)
fold_rows = []
for fold, (tr_idx, va_idx) in enumerate(CV.split(X_train), start=1):
    fold_rows.append(
        {
            "Fold": fold,
            "Train months": len(tr_idx),
            "Validation months": len(va_idx),
            "Train period": f"{train['Date'].iloc[tr_idx[0]]:%b-%Y} to {train['Date'].iloc[tr_idx[-1]]:%b-%Y}",
            "Validation period": f"{train['Date'].iloc[va_idx[0]]:%b-%Y} to {train['Date'].iloc[va_idx[-1]]:%b-%Y}",
        }
    )
display(pd.DataFrame(fold_rows).style.hide(axis="index"))
print("Each fold trains on all months up to the fold start and validates on the next block; the holdout is never used for tuning.")
'''
)
md(
    """
##### What data splitting ratio have you used and why?

80/20 in time order: 148 training months (Jul-2005 to Oct-2017) and 37 holdout months (Nov-2017 to Nov-2020). This leaves more than 12 years for training and a test period of three years that contains the peak and the collapse. A 70/30 split would cut the training history to 129 months. A 90/10 split would leave only 18 or 19 test months, too few for a reliable result, and the peak of 2018 would no longer be in the test period.

The comparison above shows what a random split would do. OLS on raw prices has an RMSE of about ₹9.3 with a random split and about ₹15.8 with the split in time order, so the random result looks 41% better. There are two reasons. The random test months come from all years, and many of them are cheap and calm. In addition, the model has already seen months that come after the test month. If both designs are scored on the same 37 late months, the shuffled folds give ₹12.57, which is 21% lower. So about half of the apparent gain comes from seeing the future.
"""
)

md("### 9. Handling Imbalanced Dataset")
md(
    """
##### Do you think the dataset is imbalanced? Explain Why.

**Not applicable, because this is regression.** Imbalance means that one class appears far less often than another, for example 2% fraud and 98% non-fraud. It is handled with resampling, class weights or a different threshold. Here `Close` is continuous with 185 distinct values, so there are no classes to balance.

Two properties of the data are related to this idea:

- **Skewed target.** `Close` has a skewness of 1.25 and returns have an excess kurtosis of 3.15. I handle this with the ratio target (skewness 0.14), with MAE and MAPE, and with errors by sub-period.
- **Few crisis months.** 81% of all months are from before 2018. The training set lies completely before 2018, and 35 of the 37 holdout months are from 2018–2020. Copying the few crisis months (as SMOTE or oversampling would do) would only create false precision. I keep the time order and report the crisis period separately.

Giving more weight to recent or wide-range months is possible and is listed under future work. With 148 training rows I expected it to add more noise than value.
"""
)
code(
    r'''
# Verify that the target is continuous (no classes) - the imbalance question is N/A
print("Target dtype:", df["Close"].dtype)
print("Distinct target values:", df["Close"].nunique(), "out of", len(df), "rows")
print("Any class labels present?", False)
print("Regression analogue checks: target skew =", round(float(stats.skew(df["Close"])), 2), "| ratio skew =", round(float(stats.skew(df["CloseToOpen"])), 2))
print("Handling: ratio target + MAE/MAPE + chronological validation + sub-period error analysis (no SMOTE/class weights).")
'''
)
md(
    """
##### What technique did you use to handle the imbalance dataset and why? (If needed to be balanced)

**None, because there are no classes in a continuous target.** The model is tested on the later period, and the errors are reported for each sub-period.
"""
)

# === PART 4 ===

# =============================================================================
# SECTION 7: ML MODEL IMPLEMENTATION
# =============================================================================
md(
    """
## ***7. ML Model Implementation***

### Modelling strategy

1. **Simple rules first.** I start with three baselines: the training mean, "close = open", and the midpoint of the month's high and low. A model has to beat the midpoint to be useful.
2. **Three model families**, each in an untuned and a tuned version:
   - **Model 1: Linear Regression (OLS) → Ridge.** Ridge adds an L2 penalty, and `alpha` is tuned with a grid search. A linear model is the natural start when the relationship is close to linear.
   - **Model 2: Random Forest Regressor**, tuned with `RandomizedSearchCV`. It averages many trees and can learn non-linear effects and interactions.
   - **Model 3: Gradient Boosting Regressor**, also tuned with `RandomizedSearchCV`. It builds trees one after another and often does well on small tables.
3. **The same conditions for every model.** `build_pipeline()` contains the features, the ratio target and the scaler, and every model uses the same folds.
4. **Selection rule.** I choose the model with the lowest rolling CV RMSE on the training set and then report the holdout for all models. The holdout is never used to choose hyperparameters. The random seed is 42.

The metrics are MAE, MSE, RMSE, R² and MAPE. All of them are computed on the closing price in rupees, after the predicted ratio has been multiplied by the open.
"""
)

code(
    r'''
# Shared evaluation helpers and result containers
def regression_metrics(y_true, y_pred):
    """Regression metrics on the rupee close scale."""
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mean_squared_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
    }


def cv_rmse_scores(pipeline, X, y, cv=CV):
    """Rolling-origin CV RMSE (₹) for a fitted-or-unfitted sklearn pipeline."""
    fold_scores = []
    for tr_idx, va_idx in cv.split(X):
        estimator = clone(pipeline).fit(X.iloc[tr_idx], y[tr_idx])
        fold_scores.append(float(np.sqrt(mean_squared_error(y[va_idx], estimator.predict(X.iloc[va_idx])))))
    return np.array(fold_scores, dtype=float)


def score_chart(entries, title, filename):
    """Evaluation-metric score chart comparing two variants of a model."""
    specs = [
        ("MAE", "MAE (₹) - lower is better", "{:.2f}"),
        ("RMSE", "RMSE (₹) - lower is better", "{:.2f}"),
        ("R2", "R² - higher is better", "{:.4f}"),
        ("MAPE", "MAPE (%) - lower is better", "{:.2f}"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13.4, 3.8))
    for ax, (key, label, fmt) in zip(axes, specs):
        labels = [entry[0] for entry in entries]
        values = [entry[1][key] for entry in entries]
        bar_colors = [SLATE if i == 0 else TEAL for i in range(len(entries))]
        bars = ax.bar(range(len(entries)), values, color=bar_colors, width=0.56, alpha=0.9)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value, fmt.format(value), ha="center", va="bottom", fontsize=8.8, color=NAVY)
        ax.set_xticks(range(len(entries)))
        ax.set_xticklabels(labels, rotation=12, ha="right", fontsize=8.5)
        ax.set_title(label, fontsize=10)
        ax.set_ylim(0, 1.13 if key == "R2" else max(values) * 1.20)
        ax.grid(axis="y", alpha=0.35)
        ax.set_axisbelow(True)
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    save_fig(fig, filename)
    plt.show()


def clean_params(params):
    """Drop the pipeline prefix from best_estimator_ parameters for display."""
    return {key.replace("model__regressor__", ""): value for key, value in params.items()}


MODEL_RESULTS = {}
PREDICTIONS = {}
print("Evaluation helpers ready. CV design:", CV)
'''
)

md("### 7.1 Baselines: what must the ML models beat?")
code(
    r'''
# Baselines on the holdout: mean, open, and the midpoint of the month's high-low range
baseline_predictions = {
    "Mean (train)": np.full(len(test), y_train.mean(), dtype=float),
    "Open (Close = Open)": test["Open"].to_numpy(dtype=float),
    "Midpoint (High+Low)/2": ((test["High"] + test["Low"]) / 2).to_numpy(dtype=float),
}
BASELINE_METRICS = {}
baseline_rows = []
for name, prediction in baseline_predictions.items():
    metrics = regression_metrics(y_test, prediction)
    BASELINE_METRICS[name] = metrics
    baseline_rows.append({"Model": name, **metrics})
baseline_table = pd.DataFrame(baseline_rows).set_index("Model").round(3)
display(baseline_table)

print("Reading the baselines:")
print(f"  The mean of the training close (₹{y_train.mean():.2f}) is useless on the holdout (RMSE ₹{BASELINE_METRICS['Mean (train)']['RMSE']:.2f}, R2 {BASELINE_METRICS['Mean (train)']['R2']:.2f}) because the holdout is at a different price level.")
print(f"  'Close = Open' already achieves R2 = {BASELINE_METRICS['Open (Close = Open)']['R2']:.3f} and RMSE = ₹{BASELINE_METRICS['Open (Close = Open)']['RMSE']:.2f}: the opening price is a strong anchor.")
print(f"  The midpoint of the month's high and low is a tougher baseline: RMSE = ₹{BASELINE_METRICS['Midpoint (High+Low)/2']['RMSE']:.2f}, MAE = ₹{BASELINE_METRICS['Midpoint (High+Low)/2']['MAE']:.2f}, R2 = {BASELINE_METRICS['Midpoint (High+Low)/2']['R2']:.3f}.")
print("  A useful model must beat the midpoint baseline; beating 'Close = Open' alone is not enough.")
'''
)
md(
    """
**Reading the baselines.** The training mean fails completely (RMSE ₹143.91, R² -0.26), because a constant cannot follow a price between ₹12 and ₹368. "Close = open" is surprisingly good (RMSE ₹38.76, R² 0.909), since the open already contains the price level. This also shows how easily R² looks high on prices. The midpoint of the high and the low is the strongest simple rule (RMSE ₹20.51, R² 0.974), because the close always lies inside the range. A useful model must therefore have an RMSE below ₹20.51 on the holdout.
"""
)

md("### ML Model - 1: Linear Regression (OLS) → Ridge")
code(
    r'''
# ML Model - 1 Implementation: Linear Regression (OLS) on the ratio target
ols_pipeline = build_pipeline(LinearRegression())
ols_pipeline.fit(X_train, y_train)
ols_pred = ols_pipeline.predict(X_test)
ols_cv = cv_rmse_scores(ols_pipeline, X_train, y_train)
ols_metrics = regression_metrics(y_test, ols_pred)

MODEL_RESULTS["OLS (Linear Regression)"] = {
    **ols_metrics,
    "CV_RMSE": float(ols_cv.mean()),
    "CV_SD": float(ols_cv.std()),
    "CV_folds": ols_cv.tolist(),
}
PREDICTIONS["OLS (Linear Regression)"] = ols_pred

print("Linear Regression (OLS) - holdout:")
for key, value in ols_metrics.items():
    print(f"  {key:5s}: {value:.4f}")
print(f"  CV RMSE: ₹{ols_cv.mean():.2f} ± ₹{ols_cv.std():.2f}  | folds: {np.round(ols_cv, 2).tolist()}")
print("\nThe OLS model is a weighted combination of high_to_open, low_to_open and open_pos, fitted to the close-to-open ratio.")
'''
)
md(
    """
#### 1. Explain the ML Model used and its performance using Evaluation metric Score Chart.

**The model.** Linear Regression (ordinary least squares) fits a linear relationship between the three ratio features and the close-to-open ratio:

`predicted Close / Open = β0 + β1·high_to_open + β2·low_to_open + β3·open_pos`

The price in rupees is `Open × predicted ratio`, limited to the month's `[Low, High]` range. The same coefficients apply at ₹15 and at ₹350, because the ratio does not depend on the price level.

**Holdout performance before tuning:** MAE ₹9.87, RMSE ₹15.35, R² 0.9857, MAPE 11.52%, and a rolling CV RMSE of ₹4.71 ± ₹2.33. The midpoint rule has an RMSE of ₹20.51. The model does better because it can weigh the high and the low differently, while the midpoint treats them equally.

The score chart compares OLS with the tuned Ridge model after the next step.
"""
)

md("#### 2. Cross-Validation & Hyperparameter Tuning")
code(
    r'''
# ML Model - 1 with hyperparameter optimisation: Ridge alpha via GridSearchCV + TimeSeriesSplit
ridge_param_grid = {"model__regressor__alpha": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]}
ridge_search = GridSearchCV(
    build_pipeline(Ridge(alpha=1.0)),
    param_grid=ridge_param_grid,
    cv=CV,
    scoring="neg_root_mean_squared_error",
    n_jobs=1,
    return_train_score=False,
)
ridge_search.fit(X_train, y_train)
best_ridge = ridge_search.best_estimator_
ridge_pred = best_ridge.predict(X_test)
ridge_cv = cv_rmse_scores(best_ridge, X_train, y_train)
ridge_metrics = regression_metrics(y_test, ridge_pred)

MODEL_RESULTS["Ridge (tuned)"] = {
    **ridge_metrics,
    "CV_RMSE": float(ridge_cv.mean()),
    "CV_SD": float(ridge_cv.std()),
    "CV_folds": ridge_cv.tolist(),
}
PREDICTIONS["Ridge (tuned)"] = ridge_pred

ridge_cv_table = pd.DataFrame(
    {
        "alpha": [params["model__regressor__alpha"] for params in ridge_search.cv_results_["params"]],
        "CV_RMSE": -ridge_search.cv_results_["mean_test_score"],
        "CV_SD": ridge_search.cv_results_["std_test_score"],
    }
).sort_values("alpha").reset_index(drop=True)
print("GridSearchCV results (Ridge):")
display(ridge_cv_table.round(3).style.hide(axis="index"))
print("Best parameters:", clean_params(ridge_search.best_params_))
print(f"Best CV RMSE: ₹{-ridge_search.best_score_:.3f}")
print(f"Tuned Ridge holdout: MAE ₹{ridge_metrics['MAE']:.2f} | RMSE ₹{ridge_metrics['RMSE']:.2f} | R2 {ridge_metrics['R2']:.4f} | MAPE {ridge_metrics['MAPE']:.2f}%")
print(f"Tuned Ridge CV RMSE: ₹{ridge_cv.mean():.2f} ± ₹{ridge_cv.std():.2f} | folds: {np.round(ridge_cv, 2).tolist()}")
'''
)
code(
    r'''
# Visualizing evaluation Metric Score chart: OLS vs tuned Ridge
score_chart(
    [("OLS", ols_metrics), ("Ridge (tuned)", ridge_metrics)],
    "Model 1 score chart: OLS vs tuned Ridge (holdout)",
    "fig_21_scorechart_model1_linear.png",
)
'''
)
code(
    r'''
# Alpha tuning curve: CV RMSE against the Ridge penalty
fig, ax = plt.subplots(figsize=(9.2, 4.4))
ax.errorbar(
    ridge_cv_table["alpha"], ridge_cv_table["CV_RMSE"], yerr=ridge_cv_table["CV_SD"],
    fmt="o-", color=TEAL, ecolor="#374151", elinewidth=1.0, capsize=3, lw=1.7, markersize=6,
    label="Ridge: CV RMSE ± 1 SD across folds",
)
best_alpha = ridge_search.best_params_["model__regressor__alpha"]
ax.scatter([best_alpha], [-ridge_search.best_score_], s=130, facecolor="white", edgecolor=CORAL, linewidth=2.0, zorder=5, label=f"Selected alpha = {best_alpha}")
ax.axhline(ols_cv.mean(), color=SLATE, ls="--", lw=1.2, label=f"OLS CV RMSE = ₹{ols_cv.mean():.2f}")
ax.set_xscale("log")
ax.set_xlabel("Ridge penalty alpha (log scale)")
ax.set_ylabel("Rolling-origin CV RMSE (₹)")
ax.set_title("Ridge alpha tuning: the CV curve is flat up to alpha = 0.3 and then deteriorates")
ax.legend(fontsize=8.4, loc="upper left")
save_fig(fig, "fig_20_ridge_alpha_tuning.png")
plt.show()
'''
)
md(
    """
##### Which hyperparameter optimization technique have you used and why?

**`GridSearchCV` over `alpha` ∈ {0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100}, with `TimeSeriesSplit(n_splits=5)` and RMSE in rupees as the score.** There is only one hyperparameter, so the full grid needs just 9 × 5 = 45 fits, and a random or Bayesian search would bring nothing extra. Ordinary K-fold would train on future months, so I used time-ordered folds. The search sees only the training set.

##### Have you seen any improvement? Note down the improvement with updates Evaluation metric Score chart.

**Hardly any.** The best alpha is 0.3 with a CV RMSE of ₹4.711, against ₹4.714 for OLS. The difference of about ₹0.003 is tiny compared with the spread between the folds (± ₹2.3). On the holdout OLS is even ₹0.03 better (₹15.35 against ₹15.38). The two models are tied.

**Why I kept Ridge.** My rule was the lowest CV error, and there Ridge is ahead by a hair. The penalty also keeps the coefficients stable if the model is retrained on noisier data. The small alpha and the low VIFs show that the ratio features had already solved most of the collinearity. OLS would be an equally good choice.
"""
)

md("### ML Model - 2: Random Forest Regressor")
code(
    r'''
# ML Model - 2 Implementation: Random Forest baseline (300 trees)
rf_baseline_pipeline = build_pipeline(RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=1))
rf_baseline_pipeline.fit(X_train, y_train)
rf_base_pred = rf_baseline_pipeline.predict(X_test)
rf_base_cv = cv_rmse_scores(rf_baseline_pipeline, X_train, y_train)
rf_base_metrics = regression_metrics(y_test, rf_base_pred)

MODEL_RESULTS["Random Forest (baseline)"] = {
    **rf_base_metrics,
    "CV_RMSE": float(rf_base_cv.mean()),
    "CV_SD": float(rf_base_cv.std()),
    "CV_folds": rf_base_cv.tolist(),
}
PREDICTIONS["Random Forest (baseline)"] = rf_base_pred

print("Random Forest baseline (n_estimators=300) - holdout:")
print(f"  MAE ₹{rf_base_metrics['MAE']:.2f} | MSE {rf_base_metrics['MSE']:.2f} | RMSE ₹{rf_base_metrics['RMSE']:.2f} | R2 {rf_base_metrics['R2']:.4f} | MAPE {rf_base_metrics['MAPE']:.2f}%")
print(f"  CV RMSE: ₹{rf_base_cv.mean():.2f} ± ₹{rf_base_cv.std():.2f}")
print("\nWhy a forest at all? It can learn non-linearities and interactions (e.g. 'when the range is very wide, the open position matters differently') that the linear model cannot express.")
'''
)
code(
    r'''
# ML Model - 2 with hyperparameter optimisation: RandomizedSearchCV + TimeSeriesSplit
rf_param_dist = {
    "model__regressor__n_estimators": [200, 300, 500, 700],
    "model__regressor__max_depth": [None, 3, 4, 6, 8],
    "model__regressor__min_samples_leaf": [1, 2, 3, 4],
    "model__regressor__max_features": ["sqrt", 1.0, 0.75],
}
rf_search = RandomizedSearchCV(
    build_pipeline(RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=1)),
    param_distributions=rf_param_dist,
    n_iter=30,
    cv=CV,
    scoring="neg_root_mean_squared_error",
    random_state=42,
    n_jobs=1,
)
rf_search.fit(X_train, y_train)
best_rf = rf_search.best_estimator_
rf_pred = best_rf.predict(X_test)
rf_cv = cv_rmse_scores(best_rf, X_train, y_train)
rf_metrics = regression_metrics(y_test, rf_pred)

MODEL_RESULTS["Random Forest (tuned)"] = {
    **rf_metrics,
    "CV_RMSE": float(rf_cv.mean()),
    "CV_SD": float(rf_cv.std()),
    "CV_folds": rf_cv.tolist(),
}
PREDICTIONS["Random Forest (tuned)"] = rf_pred

print("RandomizedSearchCV (30 candidates x 5 folds) best parameters:")
for key, value in clean_params(rf_search.best_params_).items():
    print(f"  {key:20s}: {value}")
print(f"Best CV RMSE: ₹{-rf_search.best_score_:.2f}")
print(f"Tuned RF holdout: MAE ₹{rf_metrics['MAE']:.2f} | MSE {rf_metrics['MSE']:.2f} | RMSE ₹{rf_metrics['RMSE']:.2f} | R2 {rf_metrics['R2']:.4f} | MAPE {rf_metrics['MAPE']:.2f}%")
print(f"Tuned RF CV RMSE: ₹{rf_cv.mean():.2f} ± ₹{rf_cv.std():.2f}")
print(f"CV change vs baseline: {100 * (rf_base_cv.mean() - rf_cv.mean()) / rf_base_cv.mean():+.1f}% | holdout RMSE change: {100 * (rf_metrics['RMSE'] - rf_base_metrics['RMSE']) / rf_base_metrics['RMSE']:+.1f}%")
'''
)
code(
    r'''
# Visualizing evaluation Metric Score chart: Random Forest baseline vs tuned
score_chart(
    [("RF baseline", rf_base_metrics), ("RF tuned", rf_metrics)],
    "Model 2 score chart: Random Forest baseline vs tuned (holdout)",
    "fig_22_scorechart_model2_random_forest.png",
)
'''
)
md(
    """
#### 1. Explain the ML Model used and its performance using Evaluation metric Score Chart.

**The model.** A Random Forest is a group of decision trees. Each tree is trained on a bootstrap sample of the training months, and the prediction is the average of all trees. Here every tree predicts the close-to-open ratio from the three features, and the average is multiplied by the open. A forest can learn non-linear effects without scaling. It **cannot predict values outside the range of its training targets**, which is why the ratio target is so important for it.

**Baseline performance:** MAE ₹10.68, RMSE ₹17.68, R² 0.9810, MAPE 12.20% and CV RMSE ₹6.46. This beats the midpoint rule (₹20.51) but not the linear model (₹15.35, CV ₹4.71).

#### 2. Cross-Validation & Hyperparameter Tuning

##### Which hyperparameter optimization technique have you used and why?

**`RandomizedSearchCV` with 30 candidates and `TimeSeriesSplit(5)`.** The search covers the number of trees, the maximum depth, the minimum samples per leaf and the number of features per split. There are 240 possible combinations. A full grid would need 1,200 fits, and the random search needs 150. With 148 rows, the extra fits would hardly pay off. The score is RMSE in rupees, and the folds respect the time order.

##### Have you seen any improvement? Note down the improvement with updates Evaluation metric Score chart.

**In cross-validation yes, on the holdout no.** Tuning lowered the CV RMSE from ₹6.46 to ₹5.54 (-14.3%). On the holdout the tuned forest is worse than the baseline: RMSE rises from ₹17.68 to ₹19.70 (+11.4%), MAE from ₹10.68 to ₹11.18, and R² falls from 0.9810 to 0.9764. The selected settings (`max_depth=4`, `min_samples_leaf=4`, `max_features=1.0`, 300 trees) limit the trees more than the baseline does, and this did not help in the crisis months.

With so few rows, cross-validation is only a rough guide, and no training fold looks like 2018–2020. I report both versions and select neither. Ridge is better in CV (₹4.71 against ₹5.54) and on the holdout (₹15.38 against ₹19.70).

#### 3. Explain each evaluation metric's indication towards business and the business impact of the ML model used.

| Metric | Tuned Random Forest | What it means for the business |
|---|---|---|
| **MAE** | ₹11.18 | The estimate is wrong by about ₹11 per share on average. That is ₹1.28 worse than Ridge. |
| **RMSE** | ₹19.70 | Large misses weigh heavily in this number. It is only ₹0.81 better than taking the midpoint of the range, which costs nothing. |
| **R²** | 0.976 | It looks strong, but the midpoint rule already reaches 0.974, so R² says little here. |
| **MAPE** | 12.65% | On a share price of ₹100, the average miss is close to ₹13. |

**Business impact:** a team that used this forest would gain almost nothing over the midpoint rule, and a single estimate from 300 trees is hard to explain. In this project the forest mainly shows that a better cross-validation score does not guarantee better estimates in a crisis.
"""
)

md("### ML Model - 3: Gradient Boosting Regressor")
code(
    r'''
# ML Model - 3 Implementation: Gradient Boosting baseline (sklearn defaults)
gb_baseline_pipeline = build_pipeline(GradientBoostingRegressor(random_state=42))
gb_baseline_pipeline.fit(X_train, y_train)
gb_base_pred = gb_baseline_pipeline.predict(X_test)
gb_base_cv = cv_rmse_scores(gb_baseline_pipeline, X_train, y_train)
gb_base_metrics = regression_metrics(y_test, gb_base_pred)

MODEL_RESULTS["Gradient Boosting (baseline)"] = {
    **gb_base_metrics,
    "CV_RMSE": float(gb_base_cv.mean()),
    "CV_SD": float(gb_base_cv.std()),
    "CV_folds": gb_base_cv.tolist(),
}
PREDICTIONS["Gradient Boosting (baseline)"] = gb_base_pred

print("Gradient Boosting baseline (sklearn defaults) - holdout:")
print(f"  MAE ₹{gb_base_metrics['MAE']:.2f} | MSE {gb_base_metrics['MSE']:.2f} | RMSE ₹{gb_base_metrics['RMSE']:.2f} | R2 {gb_base_metrics['R2']:.4f} | MAPE {gb_base_metrics['MAPE']:.2f}%")
print(f"  CV RMSE: ₹{gb_base_cv.mean():.2f} ± ₹{gb_base_cv.std():.2f}")
print("\nWhy gradient boosting? It fits trees sequentially, each correcting the previous ensemble's errors; it is usually the strongest off-the-shelf tabular model and gives a natural non-linear benchmark.")
'''
)
code(
    r'''
# ML Model - 3 with hyperparameter optimisation: RandomizedSearchCV + TimeSeriesSplit
gb_param_dist = {
    "model__regressor__n_estimators": [100, 150, 200, 300, 400],
    "model__regressor__learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08, 0.1],
    "model__regressor__max_depth": [2, 3, 4],
    "model__regressor__min_samples_split": [4, 6, 8, 10],
    "model__regressor__min_samples_leaf": [1, 2, 3],
    "model__regressor__subsample": [0.7, 0.8, 0.9, 1.0],
    "model__regressor__max_features": [None, "sqrt"],
}
gb_search = RandomizedSearchCV(
    build_pipeline(GradientBoostingRegressor(random_state=42)),
    param_distributions=gb_param_dist,
    n_iter=40,
    cv=CV,
    scoring="neg_root_mean_squared_error",
    random_state=42,
    n_jobs=1,
)
gb_search.fit(X_train, y_train)
best_gb = gb_search.best_estimator_
gb_pred = best_gb.predict(X_test)
gb_cv = cv_rmse_scores(best_gb, X_train, y_train)
gb_metrics = regression_metrics(y_test, gb_pred)

MODEL_RESULTS["Gradient Boosting (tuned)"] = {
    **gb_metrics,
    "CV_RMSE": float(gb_cv.mean()),
    "CV_SD": float(gb_cv.std()),
    "CV_folds": gb_cv.tolist(),
}
PREDICTIONS["Gradient Boosting (tuned)"] = gb_pred

print("RandomizedSearchCV (40 candidates x 5 folds) best parameters:")
for key, value in clean_params(gb_search.best_params_).items():
    print(f"  {key:20s}: {value}")
print(f"Best CV RMSE: ₹{-gb_search.best_score_:.2f}")
print(f"Tuned GB holdout: MAE ₹{gb_metrics['MAE']:.2f} | MSE {gb_metrics['MSE']:.2f} | RMSE ₹{gb_metrics['RMSE']:.2f} | R2 {gb_metrics['R2']:.4f} | MAPE {gb_metrics['MAPE']:.2f}%")
print(f"Tuned GB CV RMSE: ₹{gb_cv.mean():.2f} ± ₹{gb_cv.std():.2f}")
print(f"CV change vs baseline: {100 * (gb_base_cv.mean() - gb_cv.mean()) / gb_base_cv.mean():+.1f}% | holdout RMSE change: {100 * (gb_metrics['RMSE'] - gb_base_metrics['RMSE']) / gb_base_metrics['RMSE']:+.1f}%")
'''
)
code(
    r'''
# Visualizing evaluation Metric Score chart: Gradient Boosting baseline vs tuned
score_chart(
    [("GB baseline", gb_base_metrics), ("GB tuned", gb_metrics)],
    "Model 3 score chart: Gradient Boosting baseline vs tuned (holdout)",
    "fig_23_scorechart_model3_gradient_boosting.png",
)
'''
)
md(
    """
#### 1. Explain the ML Model used and its performance using Evaluation metric Score Chart.

**The model.** Gradient Boosting adds shallow decision trees one after another. Each new tree corrects the errors of the trees before it, and the learning rate controls how much it may change. Like the forest, it predicts the close-to-open ratio, which is multiplied by the open. Boosting often gives strong results on tables, so it is a good test for the linear model.

**Baseline performance (default settings):** MAE ₹10.17, RMSE ₹16.91, R² 0.9826, MAPE 11.12% and CV RMSE ₹6.70. On the holdout it beats the midpoint rule (₹20.51) and the untuned forest (₹17.68), but not the linear model (₹15.35).

#### 2. Cross-Validation & Hyperparameter Tuning

##### Which hyperparameter optimization technique have you used and why?

**`RandomizedSearchCV` with 40 candidates and `TimeSeriesSplit(5)`.** There are 7 hyperparameters and 8,640 combinations, so a full grid would take far too long. The search space favours shallow trees, low learning rates and row subsampling, because the dataset is small. The score is RMSE in rupees, the folds respect the time order, and only the training set is used.

##### Have you seen any improvement? Note down the improvement with updates Evaluation metric Score chart.

**A small one in cross-validation, and none on the holdout.** The CV RMSE falls from ₹6.70 to ₹5.88 (-12.2%). The holdout RMSE hardly changes (₹16.91 to ₹16.87, -0.2%), MAE rises slightly (₹10.17 to ₹10.28), and R² stays the same (0.9826 and 0.9827). The selected settings are cautious: `learning_rate=0.02`, `n_estimators=200`, `max_depth=2`, `subsample=0.7`, `min_samples_split=4`, `min_samples_leaf=2`. That fits a training set of 148 rows, but the result is still behind the linear model.
"""
)

md("### 7.4 Model comparison: which model should be used?")
code(
    r'''
# Build the full comparison table (baselines + all six model variants)
comparison_rows = []
for name, metrics in BASELINE_METRICS.items():
    comparison_rows.append({"Model": name, **metrics, "CV_RMSE": np.nan, "CV_SD": np.nan})
for name, result in MODEL_RESULTS.items():
    comparison_rows.append(
        {
            "Model": name,
            "MAE": result["MAE"],
            "MSE": result["MSE"],
            "RMSE": result["RMSE"],
            "R2": result["R2"],
            "MAPE": result["MAPE"],
            "CV_RMSE": result["CV_RMSE"],
            "CV_SD": result["CV_SD"],
        }
    )
model_order = [
    "Mean (train)",
    "Open (Close = Open)",
    "Midpoint (High+Low)/2",
    "OLS (Linear Regression)",
    "Ridge (tuned)",
    "Random Forest (baseline)",
    "Random Forest (tuned)",
    "Gradient Boosting (baseline)",
    "Gradient Boosting (tuned)",
]
comparison = pd.DataFrame(comparison_rows)
comparison["Model"] = pd.Categorical(comparison["Model"], categories=model_order, ordered=True)
comparison = comparison.sort_values("Model").reset_index(drop=True)
comparison_display = comparison.copy()
comparison_display["CV RMSE (₹)"] = [
    "-" if pd.isna(cv) else f"{cv:.2f} ± {sd:.2f}" for cv, sd in zip(comparison["CV_RMSE"], comparison["CV_SD"])
]
comparison_display = comparison_display[
    ["Model", "CV RMSE (₹)", "MAE", "MSE", "RMSE", "R2", "MAPE"]
].rename(columns={"MAE": "MAE (₹)", "MSE": "MSE (₹²)", "RMSE": "RMSE (₹)", "R2": "R²", "MAPE": "MAPE (%)"})
display(comparison_display.round(3).style.hide(axis="index").set_properties(**{"text-align": "center"}).set_table_styles([{"selector": "th", "props": [("text-align", "center")]}]))
'''
)
code(
    r'''
# Model comparison chart: CV RMSE (left) and holdout RMSE/MAE (right)
fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8))
comparison_idx = comparison.set_index("Model")

cv_names = [
    "OLS (Linear Regression)",
    "Ridge (tuned)",
    "Random Forest (baseline)",
    "Random Forest (tuned)",
    "Gradient Boosting (baseline)",
    "Gradient Boosting (tuned)",
]
cv_short = ["OLS", "Ridge*", "RF base", "RF tuned", "GB base", "GB tuned"]
cv_means = [comparison_idx.loc[name, "CV_RMSE"] for name in cv_names]
cv_sds = [comparison_idx.loc[name, "CV_SD"] for name in cv_names]
ax = axes[0]
bar_colors = [SLATE, TEAL, SLATE, TEAL, SLATE, TEAL]
bars = ax.bar(range(len(cv_names)), cv_means, yerr=cv_sds, capsize=3, color=bar_colors, alpha=0.9, width=0.62, error_kw=dict(ecolor="#374151", lw=1.0))
for bar, value in zip(bars, cv_means):
    ax.text(bar.get_x() + bar.get_width() / 2, value + 0.18, f"{value:.2f}", ha="center", va="bottom", fontsize=8.6, color=NAVY)
ax.set_xticks(range(len(cv_names)))
ax.set_xticklabels(cv_short, rotation=18, ha="right", fontsize=8.6)
ax.set_ylabel("Rolling-origin CV RMSE (₹)")
ax.set_title("(a) CV RMSE (training set only): Ridge is lowest")
ax.set_ylim(0, max(cv_means) + 2.2)
ax.grid(axis="y", alpha=0.35)
ax.set_axisbelow(True)

hold_names = [
    "Open (Close = Open)",
    "Midpoint (High+Low)/2",
    "OLS (Linear Regression)",
    "Ridge (tuned)",
    "Random Forest (tuned)",
    "Gradient Boosting (tuned)",
]
hold_short = ["Open", "Midpoint", "OLS", "Ridge*", "RF tuned", "GB tuned"]
rmse_vals = [comparison_idx.loc[name, "RMSE"] for name in hold_names]
mae_vals = [comparison_idx.loc[name, "MAE"] for name in hold_names]
x_pos = np.arange(len(hold_names))
width = 0.38
ax = axes[1]
bars_rmse = ax.bar(x_pos - width / 2, rmse_vals, width=width, color=TEAL, alpha=0.9, label="RMSE (₹)")
bars_mae = ax.bar(x_pos + width / 2, mae_vals, width=width, color=AMBER, alpha=0.95, label="MAE (₹)")
for bars_group in (bars_rmse, bars_mae):
    for bar in bars_group:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=7.8, color=NAVY)
ax.set_xticks(x_pos)
ax.set_xticklabels(hold_short, rotation=18, ha="right", fontsize=8.6)
ax.set_ylabel("Error (₹ per share)")
ax.set_title("(b) Holdout RMSE and MAE: lowest for the linear models")
ax.set_ylim(0, max(rmse_vals) + 7)
ax.legend(fontsize=8.2, loc="upper right")
ax.grid(axis="y", alpha=0.35)
ax.set_axisbelow(True)
fig.suptitle("Model comparison: linear models on scale-free features have the lowest error", y=1.03, fontsize=13, fontweight="bold")
fig.tight_layout()
save_fig(fig, "fig_24_model_comparison.png")
plt.show()
'''
)
md(
    """
### 1. Which Evaluation metrics did you consider for a positive business impact and why?

Each metric answers a different question, so I report all five.

| Metric | What it measures | Why it matters for this business | How to read the final model |
|---|---|---|---|
| **MAE** | Average absolute miss in rupees | Easy to understand for a finance or valuation team, because it has the unit of the price | **₹9.90**: on average, the estimate misses the actual close by about ₹10 |
| **RMSE** | Square root of the mean squared error, penalises large misses more | Risk and audit teams care about the big misses in crisis months | **₹15.38**: a few crisis months lift it well above the MAE |
| **R²** | Share of the variance in the close that the model explains | Widely known, but it looks high for any rule that follows the price level | **0.9856**: high, partly because price levels persist (see the forecast test) |
| **MAPE** | Average percentage error | Errors at ₹15 and at ₹350 can be compared | **11.55%**: unstable when the price is very low (the error for Mar-2020 was 127%) |
| **MSE** | Mean squared error in ₹² | The basis of RMSE. Hard to explain to users | **236.66**: the square of the RMSE |

**The main business metric is MAE**, because it is in rupees and easy to explain. RMSE is the main risk metric, because it shows the large misses that an average hides. MAPE allows a comparison between price levels. R² is reported but does not decide anything: a random walk already reaches R² ≈ 0.90 on nearly the same test period (Section 7.8).

For valuation work, a sensible target would be an error below 1–2% of the share price in a normal month. **The model does not reach it.** Its median error is about ₹4.7 or 5.3% of the price. That is good enough to choose months for review and not precise enough to replace an official price. The averages (MAE ₹9.90, MAPE 11.55%) are higher because of a few crisis months.
"""
)

md(
    """
### 2. Which ML model did you choose from the above created models as your final prediction model and why?

**I chose the tuned Ridge pipeline (alpha = 0.3).** It uses `high_to_open`, `low_to_open` and `open_pos`, predicts the close-to-open ratio and converts it back to rupees.

1. **Lowest CV error.** The CV RMSE is ₹4.71, the same as OLS to two decimals. The tuned Random Forest has ₹5.54 and tuned Gradient Boosting ₹5.88. The hyperparameters were chosen by cross-validation, so I used the same criterion for the model.
2. **Good holdout results.** RMSE ₹15.38, MAE ₹9.90, R² 0.9856 and MAPE 11.55%. OLS is tied (RMSE ₹15.35, MAE ₹9.87), and the tuned tree models are worse (RMSE ₹19.70 and ₹16.87).
3. **Few parameters.** Three features and 148 training months leave little room for overfitting. The extra flexibility of the tree models did not help.
4. **Easy to explain.** The model is one equation that a risk or audit team can check. It is saved as a small `joblib` file and needs only scikit-learn, pandas and the module in `src/`.

**Why not the others?** The tuned Random Forest looked better in cross-validation, but its holdout RMSE (₹19.70) is worse than that of its own baseline (₹17.68). Gradient Boosting is the best non-linear model and would be worth another try with more data, for example daily prices. OLS would be just as good as Ridge.

**Why is the test error higher than the CV error?** The holdout RMSE of the linear models (≈ ₹15.4) is about 3.3 times the CV RMSE (≈ ₹4.7). The CV folds come from the calmer years 2005–2017, while the holdout contains the crisis with about 70% more volatility and higher prices. I report both values and split the holdout error by sub-period below.
"""
)

md("### 7.5 Holdout performance of the final model")
code(
    r'''
# Actual vs predicted: timeline (with the midpoint baseline for context) and 45-degree scatter
fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.9))
ax = axes[0]
ax.plot(test["Date"], y_test, color=NAVY, lw=2.0, marker="o", markersize=3.4, label="Actual close")
ax.plot(test["Date"], ridge_pred, color=TEAL, lw=1.9, label="Ridge prediction")
ax.plot(test["Date"], baseline_predictions["Midpoint (High+Low)/2"], color=SLATE, lw=1.2, ls="--", label="Midpoint baseline")
import matplotlib.dates as mdates

worst_idx = np.argsort(np.abs(y_test - ridge_pred))[-3:][::-1]
label_offsets = {"2018-08": (-64, 36), "2018-10": (-86, -46), "2019-04": (-72, -46)}
for i in worst_idx:
    key = test["Date"].iloc[i].strftime("%Y-%m")
    dx, dy = label_offsets.get(key, (6, 16))
    ax.annotate(
        f"{test['Date'].iloc[i]:%b-%y}: ₹{abs(y_test[i] - ridge_pred[i]):.0f} miss",
        xy=(test["Date"].iloc[i], y_test[i]),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=7.6,
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.88),
        arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.7),
    )
ax.set_title("(a) Holdout months: actual vs predicted close")
ax.set_xlabel("Month")
ax.set_ylabel("Close (₹ per share)")
ax.legend(loc="upper right", fontsize=8.2)
ax.set_ylim(0, 430)
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b-%y"))
ax.tick_params(axis="x", labelsize=8.4)

ax = axes[1]
ax.scatter(y_test, ridge_pred, s=40, color=TEAL, alpha=0.85, edgecolor="white", linewidth=0.6, zorder=3)
lims = [0, 410]
ax.plot(lims, lims, color=SLATE, ls="--", lw=1.2, label="Perfect prediction")
ax.set_xlim(0, 410)
ax.set_ylim(0, 410)
ax.set_aspect("equal", adjustable="box")
ax.set_xlabel("Actual close (₹)")
ax.set_ylabel("Predicted close (₹)")
ax.set_title(f"(b) Actual vs predicted: RMSE ₹{ridge_metrics['RMSE']:.2f}, R² {ridge_metrics['R2']:.4f}")
ax.legend(loc="upper left", fontsize=8.4)
fig.suptitle("Final Ridge model on the 37-month holdout (Nov-2017 to Nov-2020)", y=1.02, fontsize=13, fontweight="bold")
fig.tight_layout()
save_fig(fig, "fig_25_actual_vs_predicted.png")
plt.show()
'''
)
md(
    """
**Reading the holdout chart.** The estimate follows the actual close through the peak of 2018 and the decline of 2019–2020. The dashed midpoint line is further away in months where the close is not in the middle of the range. In the scatter plot most points are near the 45° line, and the largest deviations are at high prices (₹200–₹370). The three worst misses are marked: **Oct-2018 (₹49)**, **Apr-2019 (₹32)** and **Aug-2018 (₹31)**. In these months the close was far from where the open and the range would suggest.
"""
)
md("#### Is the gain over the midpoint rule real, and does Ridge differ from OLS?")
code(
    r'''
# Month-by-month comparison on the holdout, with a bootstrap over the 37 months
midpoint_pred = baseline_predictions["Midpoint (High+Low)/2"]
err_ridge = np.abs(y_test - ridge_pred)
err_mid = np.abs(y_test - midpoint_pred)

print(f"Ridge is closer than the midpoint in {(err_ridge < err_mid).sum()} of {len(y_test)} months")
print(f"Wilcoxon signed-rank test on the absolute errors: p = {stats.wilcoxon(err_ridge, err_mid).pvalue:.3f}")

boot = np.random.default_rng(42).integers(0, len(y_test), (20_000, len(y_test)))
gain_mae = err_mid[boot].mean(axis=1) - err_ridge[boot].mean(axis=1)
gain_rmse = np.sqrt((err_mid[boot] ** 2).mean(axis=1)) - np.sqrt((err_ridge[boot] ** 2).mean(axis=1))
for label, gain in [("MAE", gain_mae), ("RMSE", gain_rmse)]:
    low, high = np.percentile(gain, [2.5, 97.5])
    print(f"Gain in {label:4s}: 95% interval from ₹{low:.2f} to ₹{high:.2f}")

# The same question on the five training folds
fold_table = []
for fold, (tr_idx, va_idx) in enumerate(CV.split(X_train), start=1):
    fold_mid = (X_train["High"].iloc[va_idx] + X_train["Low"].iloc[va_idx]) / 2
    fold_table.append({"Fold": fold, "Ridge RMSE (₹)": ridge_cv[fold - 1], "Midpoint RMSE (₹)": np.sqrt(mean_squared_error(y_train[va_idx], fold_mid))})
display(pd.DataFrame(fold_table).round(2).style.hide(axis="index").format(precision=2))

print(f"Largest difference between a Ridge and an OLS estimate: ₹{np.abs(ridge_pred - ols_pred).max():.2f}")
'''
)
md(
    """
**Answer.** Ridge is closer than the midpoint in 24 of 37 holdout months and in all five training folds. The 95% interval for the gain in average error lies above zero (₹0.28 to ₹6.80), so it is unlikely to be luck. The gain in RMSE is uncertain (−₹1.74 to ₹11.96), because a few crisis months dominate RMSE. Ridge and OLS never differ by more than ₹0.58, so choosing between them has no practical effect.
"""
)

md("### 7.6 Error analysis: where the model fails and why")
code(
    r'''
# Error analysis on the holdout
holdout_errors = test[["Date", "Open", "High", "Low", "Close"]].copy()
holdout_errors["Predicted"] = ridge_pred
holdout_errors["Residual"] = holdout_errors["Close"] - holdout_errors["Predicted"]
holdout_errors["AbsError"] = holdout_errors["Residual"].abs()
holdout_errors["PctError"] = holdout_errors["AbsError"] / holdout_errors["Close"] * 100

print("Holdout error summary:")
print(f"  Median absolute error : ₹{holdout_errors['AbsError'].median():.2f}")
print(f"  Mean absolute error   : ₹{holdout_errors['AbsError'].mean():.2f}")
print(f"  Within ₹5             : {int((holdout_errors['AbsError'] <= 5).sum())} of {len(holdout_errors)} months ({100 * (holdout_errors['AbsError'] <= 5).mean():.0f}%)")
print(f"  Within 10%            : {int((holdout_errors['PctError'] <= 10).sum())} of {len(holdout_errors)} months ({100 * (holdout_errors['PctError'] <= 10).mean():.0f}%)")
print(f"  Worst absolute miss   : ₹{holdout_errors['AbsError'].max():.2f} ({holdout_errors.loc[holdout_errors['AbsError'].idxmax(), 'Date']:%b-%Y})")

print("\nWorst 8 holdout errors:")
worst_errors = holdout_errors.sort_values("AbsError", ascending=False).head(8)[["Date", "Open", "High", "Low", "Close", "Predicted", "AbsError", "PctError"]]
display(
    worst_errors.style.hide(axis="index")
    .format({"Date": lambda d: d.strftime("%b-%Y"), "Open": "{:.2f}", "High": "{:.2f}", "Low": "{:.2f}", "Close": "{:.2f}", "Predicted": "{:.2f}", "AbsError": "{:.2f}", "PctError": "{:.1f}%"})
)

# Sub-period error: high-price 2018 vs lower-price 2019-2020
holdout_errors["Period"] = np.where(holdout_errors["Date"] < "2019-01-01", "Nov-2017 to Dec-2018", "Jan-2019 to Nov-2020")
subperiod = holdout_errors.groupby("Period").agg(
    Months=("Close", "size"),
    Mean_close=("Close", "mean"),
    RMSE=("Residual", lambda values: float(np.sqrt(np.mean(values ** 2)))),
    MAE=("AbsError", "mean"),
    MAPE=("PctError", "mean"),
).round(2)
print("\nError by sub-period:")
display(subperiod)
'''
)
code(
    r'''
# Residual diagnostics: over time, against predicted values, and distribution
train_residuals = y_train - best_ridge.predict(X_train)
holdout_residuals = y_test - ridge_pred
bp_stat, bp_p, bp_f, bp_f_p = het_breuschpagan(train_residuals, sm.add_constant(X_train))
print(f"Training residuals : mean ₹{train_residuals.mean():.2f}, SD ₹{train_residuals.std(ddof=1):.2f}, skew {stats.skew(train_residuals):.2f}")
print(f"Holdout residuals  : mean ₹{holdout_residuals.mean():.2f}, SD ₹{holdout_residuals.std(ddof=1):.2f}, skew {stats.skew(holdout_residuals):.2f}")
print(f"Shapiro-Wilk on holdout residuals: p = {stats.shapiro(holdout_residuals).pvalue:.4f}")
print(f"Breusch-Pagan on training residuals: LM = {bp_stat:.2f}, p = {bp_p:.2e} -> heteroscedasticity detected")

import matplotlib.dates as mdates

fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.2))
ax = axes[0]
ax.bar(test["Date"], holdout_residuals, width=22, color=[TEAL if r >= 0 else RED for r in holdout_residuals], alpha=0.85)
ax.axhline(0, color=NAVY, lw=0.9)
ax.set_title("(a) Residuals over the holdout", fontsize=11.5)
ax.set_xlabel("Month")
ax.set_ylabel("Actual − predicted (₹)")
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=5))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b-%y"))
ax.tick_params(axis="x", labelsize=8.2)

ax = axes[1]
ax.scatter(ridge_pred, holdout_residuals, s=38, color=CORAL, alpha=0.82, edgecolor="white", linewidth=0.5, zorder=3)
ax.axhline(0, color=NAVY, lw=0.9)
ax.set_xlabel("Predicted close (₹)")
ax.set_ylabel("Residual (₹)")
ax.set_title("(b) Residuals vs predicted (fan-out)", fontsize=11.5)

ax = axes[2]
sns.histplot(holdout_residuals, bins=12, kde=True, color=NAVY, edgecolor="white", alpha=0.75, ax=ax)
ax.axvline(0, color=SLATE, ls="--", lw=1.0)
ax.set_xlabel("Residual (₹)")
ax.set_ylabel("Number of months")
ax.set_title("(c) Residual distribution", fontsize=11.5)
ax.text(
    0.03,
    0.96,
    f"Mean ₹{holdout_residuals.mean():.1f}\nSD ₹{holdout_residuals.std(ddof=1):.1f}\nSkew {stats.skew(holdout_residuals):.2f}",
    transform=ax.transAxes,
    va="top",
    fontsize=8.6,
    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#D1D5DB", alpha=0.92),
)
fig.suptitle("Residual diagnostics: centred, but heteroscedastic and left-tailed in crisis months", y=1.03, fontsize=12.5, fontweight="bold")
fig.tight_layout()
save_fig(fig, "fig_26_residuals.png")
plt.show()
'''
)
md(
    """
**What the error analysis shows**

- **The typical error is moderate.** The median absolute error is about ₹4.7. 19 of 37 months are within ₹5, and 70% are within 10% of the actual close.
- **A few crisis months drive the average.** The eight worst errors are Oct-2018 (₹49, 26%), Apr-2019 (₹32, 19%), Aug-2018 (₹31, 9%), Sep-2018 (₹29, 16%), Mar-2020 (₹28, 127%), Jan-2019 (₹27, 14%), Feb-2019 (₹26, 11%) and Nov-2018 (₹18, 11%). In October 2018 the stock opened at ₹180, traded between ₹168.60 and ₹268.45 and closed near the low at ₹188.05. The model expected ₹237.
- **Errors in rupees grow with the price.** The period to Dec-2018 (mean close ₹291.82) has an RMSE of ₹18.68 and an MAE of ₹12.61. The period from Jan-2019 (mean close ₹75.93) has ₹12.97 and ₹8.24. In percent it is the other way round: the MAPE is 5.5% in the first period and 15.2% in the second, because ₹10 is little at ₹300 and a lot at ₹40.
- **The residuals are not normal.** Their training mean is close to zero (≈ ₹0.2), but the Breusch-Pagan test rejects constant variance (p ≈ 3e-11). The holdout residuals are skewed to the left, so the model estimates too high in crash months, and Shapiro-Wilk rejects normality (p ≈ 0.002). The point estimates are still usable. Standard errors of the coefficients would not be reliable, and a future version should give a prediction interval.

**Why the model fails in these months.** It knows how far the price moved above and below the open. It does not know the reason, or whether the high or the low came first. When news pushes the close to one end of the range, nothing in the three inputs shows it. Different hyperparameters would not change that.
"""
)

md("### 7.7 Feature importance and model explainability")
code(
    r'''
# Ridge coefficients in original units and standardised form
inner_ridge = best_ridge.named_steps["model"].regressor_
ridge_scaler = inner_ridge.named_steps["standardscaler"]
ridge_fitted = inner_ridge.named_steps["ridge"]
coef_orig = ridge_fitted.coef_ / ridge_scaler.scale_
intercept_orig = ridge_fitted.intercept_ - np.sum(ridge_fitted.coef_ * ridge_scaler.mean_ / ridge_scaler.scale_)
train_features_full = OHLCFeatureEngineer().fit_transform(X_train)[list(FEATURE_COLUMNS)]
ratio_train_std = float((train["Close"] / train["Open"]).std(ddof=1))
std_beta = coef_orig * train_features_full.std(ddof=1).to_numpy() / ratio_train_std

coefficient_table = pd.DataFrame(
    {
        "Feature": list(FEATURE_COLUMNS),
        "Coefficient (ratio units)": np.round(coef_orig, 4),
        "Standardised beta": np.round(std_beta, 3),
        "Change in Close/Open for +0.10 feature (pp)": np.round(coef_orig * 0.10 * 100, 2),
        "Change in close on a ₹100 stock (₹)": np.round(coef_orig * 0.10 * 100, 2),
    }
)
print(f"Ridge(alpha={ridge_fitted.alpha:.1f}) fitted on the close-to-open ratio:")
print(f"  ratio = {intercept_orig:.4f} + {coef_orig[0]:.4f} * high_to_open + {coef_orig[1]:.4f} * low_to_open + {coef_orig[2]:.4f} * open_pos")
print(f"  (training ratio SD = {ratio_train_std:.4f})\n")
display(coefficient_table.style.hide(axis="index"))

# Permutation importance on the holdout, computed on the engineered features
def permutation_delta_rmse(fitted_pipeline, X_frame, y_true, n_repeats=100, seed=42):
    """Mean increase in holdout RMSE (₹) when one engineered feature is shuffled."""
    feature_transformer = fitted_pipeline.named_steps["features"]
    inner = fitted_pipeline.named_steps["model"].regressor_
    feature_frame = feature_transformer.transform(X_frame).reset_index(drop=True)
    base_rmse = float(np.sqrt(mean_squared_error(y_true, fitted_pipeline.predict(X_frame))))
    rng = np.random.default_rng(seed)
    out = {}
    for col in FEATURE_COLUMNS:
        deltas = []
        for _ in range(n_repeats):
            permuted = feature_frame.copy()
            permuted[col] = rng.permutation(permuted[col].to_numpy())
            ratio_pred = inner.predict(permuted[list(FEATURE_COLUMNS)])
            price_pred = np.clip(ratio_pred * permuted["open"].to_numpy(), permuted["low"].to_numpy(), permuted["high"].to_numpy())
            deltas.append(float(np.sqrt(mean_squared_error(y_true, price_pred))) - base_rmse)
        out[col] = (float(np.mean(deltas)), float(np.std(deltas)))
    return out, base_rmse


perm_ridge, base_rmse_ridge = permutation_delta_rmse(best_ridge, X_test, y_test)
perm_rf, _ = permutation_delta_rmse(best_rf, X_test, y_test)
perm_gb, _ = permutation_delta_rmse(best_gb, X_test, y_test)
print(f"Base holdout RMSE (Ridge) = ₹{base_rmse_ridge:.2f}")
permutation_table = pd.DataFrame(
    {
        "Feature": list(FEATURE_COLUMNS),
        "Ridge delta RMSE (₹)": [round(perm_ridge[f][0], 2) for f in FEATURE_COLUMNS],
        "RF tuned delta RMSE (₹)": [round(perm_rf[f][0], 2) for f in FEATURE_COLUMNS],
        "GB tuned delta RMSE (₹)": [round(perm_gb[f][0], 2) for f in FEATURE_COLUMNS],
    }
)
print("\nPermutation importance (mean increase in holdout RMSE when a feature is shuffled, 100 repeats):")
display(permutation_table.style.hide(axis="index"))

# Impurity-based importances from the fitted tree ensembles
rf_impurity = best_rf.named_steps["model"].regressor_.named_steps["randomforestregressor"].feature_importances_
gb_impurity = best_gb.named_steps["model"].regressor_.named_steps["gradientboostingregressor"].feature_importances_
impurity_table = pd.DataFrame({"Feature": list(FEATURE_COLUMNS), "RF impurity importance": np.round(rf_impurity, 3), "GB impurity importance": np.round(gb_impurity, 3)})
print("\nTree impurity-based feature importances:")
display(impurity_table.style.hide(axis="index"))
'''
)
code(
    r'''
# Feature-importance chart: standardised coefficients, permutation importance and tree impurity
fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.4))
feat_labels = ["high_to_open", "low_to_open", "open_pos"]
y_pos = np.arange(3)

ax = axes[0]
bars = ax.barh(y_pos, std_beta, color=[TEAL, TEAL, AMBER], alpha=0.92, height=0.55)
ax.set_yticks(y_pos)
ax.set_yticklabels(feat_labels, fontsize=9)
ax.invert_yaxis()
for bar, value in zip(bars, std_beta):
    ax.text(value + 0.015, bar.get_y() + bar.get_height() / 2, f"{value:.2f}", va="center", fontsize=8.8, color=NAVY)
ax.set_xlim(0, 0.82)
ax.set_xlabel("Standardised coefficient (β)")
ax.set_title("(a) Ridge standardised coefficients")
ax.grid(axis="x", alpha=0.35)
ax.set_axisbelow(True)

ax = axes[1]
x_pos = np.arange(3)
width = 0.26
ax.bar(x_pos - width, [perm_ridge[f][0] for f in FEATURE_COLUMNS], width=width, color=SLATE, alpha=0.9, label="Ridge")
ax.bar(x_pos, [perm_rf[f][0] for f in FEATURE_COLUMNS], width=width, color=TEAL, alpha=0.9, label="RF tuned")
ax.bar(x_pos + width, [perm_gb[f][0] for f in FEATURE_COLUMNS], width=width, color=CORAL, alpha=0.9, label="GB tuned")
ax.axhline(0, color=NAVY, lw=0.8)
ax.set_xticks(x_pos)
ax.set_xticklabels(feat_labels, rotation=16, ha="right", fontsize=8.4)
ax.set_ylabel("Increase in holdout RMSE (₹)")
ax.set_title("(b) Permutation importance (holdout)")
ax.legend(fontsize=8.0, loc="upper right")
ax.grid(axis="y", alpha=0.35)
ax.set_axisbelow(True)

ax = axes[2]
ax.bar(x_pos - 0.17, rf_impurity, width=0.34, color=TEAL, alpha=0.9, label="RF tuned")
ax.bar(x_pos + 0.17, gb_impurity, width=0.34, color=CORAL, alpha=0.9, label="GB tuned")
for i, (rf_v, gb_v) in enumerate(zip(rf_impurity, gb_impurity)):
    ax.text(i - 0.17, rf_v + 0.012, f"{rf_v:.2f}", ha="center", va="bottom", fontsize=8.0, color=NAVY)
    ax.text(i + 0.17, gb_v + 0.012, f"{gb_v:.2f}", ha="center", va="bottom", fontsize=8.0, color=NAVY)
ax.set_xticks(x_pos)
ax.set_xticklabels(feat_labels, rotation=16, ha="right", fontsize=8.4)
ax.set_ylim(0, 0.62)
ax.set_ylabel("Impurity importance")
ax.set_title("(c) Tree impurity importance")
ax.legend(fontsize=8.0, loc="upper right")
ax.grid(axis="y", alpha=0.35)
ax.set_axisbelow(True)
fig.suptitle("Feature importance: the high and low relative to the open matter most for Ridge; the trees also use open_pos", y=1.03, fontsize=13, fontweight="bold")
fig.tight_layout()
save_fig(fig, "fig_27_feature_importance.png")
plt.show()
'''
)
code(
    r'''
# Model sensitivity: how the Ridge prediction responds when one input moves (all else fixed)
fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))

high_grid = [100, 105, 110, 115, 120, 125, 130]
close_when_high = [predict_close(best_ridge, 100, h, 88) for h in high_grid]
ax = axes[0]
ax.plot(high_grid, close_when_high, marker="o", color=TEAL, lw=1.9)
ax.axhline(100, color=SLATE, ls="--", lw=1.0, label="Open = ₹100")
for x_val, y_val in [(100, close_when_high[0]), (130, close_when_high[-1])]:
    ax.annotate(f"₹{y_val:.1f}", xy=(x_val, y_val), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.4, color=NAVY)
ax.set_xlabel("High (₹)  [Open = ₹100, Low = ₹88]")
ax.set_ylabel("Predicted close (₹)")
ax.set_title("(a) Higher High, higher predicted close", fontsize=11.2)
ax.set_ylim(88, 120)
ax.set_xlim(98, 133)
ax.legend(fontsize=8.2, loc="upper left")

low_grid = [75, 80, 85, 88, 92, 96]
close_when_low = [predict_close(best_ridge, 100, 115, lo) for lo in low_grid]
ax = axes[1]
ax.plot(low_grid, close_when_low, marker="o", color=CORAL, lw=1.9)
ax.axhline(100, color=SLATE, ls="--", lw=1.0, label="Open = ₹100")
for x_val, y_val in [(75, close_when_low[0]), (96, close_when_low[-1])]:
    ax.annotate(f"₹{y_val:.1f}", xy=(x_val, y_val), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.4, color=NAVY)
ax.set_xlabel("Low (₹)  [Open = ₹100, High = ₹115]")
ax.set_ylabel("Predicted close (₹)")
ax.set_title("(b) Higher Low, higher predicted close", fontsize=11.2)
ax.set_ylim(88, 120)
ax.set_xlim(73, 98.5)
ax.legend(fontsize=8.2, loc="upper left")

open_grid = [78, 82, 86, 90, 94, 98, 102, 105]
close_when_open = [predict_close(best_ridge, o, 105, 75) for o in open_grid]
ax = axes[2]
ax.plot(open_grid, close_when_open, marker="o", color=NAVY, lw=1.9)
ax.axhline(75, color=SLATE, ls=":", lw=0.9)
ax.axhline(105, color=SLATE, ls=":", lw=0.9)
for x_val, y_val in [(78, close_when_open[0]), (105, close_when_open[-1])]:
    ax.annotate(f"₹{y_val:.1f}", xy=(x_val, y_val), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.4, color=NAVY)
ax.set_xlabel("Open (₹)  [High = ₹105, Low = ₹75 fixed]")
ax.set_ylabel("Predicted close (₹)")
ax.set_title("(c) Open nearer High, lower predicted close", fontsize=11.2)
ax.set_ylim(75, 108)
ax.set_xlim(76, 107)
fig.suptitle("Model behaviour: predicted close responds sensibly to the month's range anatomy", y=1.03, fontsize=12.5, fontweight="bold")
fig.tight_layout()
save_fig(fig, "fig_28_sensitivity.png")
plt.show()

print("Sensitivity checks (Open = ₹100, High = ₹115, Low = ₹88): predicted close = ₹%.2f" % predict_close(best_ridge, 100, 115, 88))
print("Flat month (Open = High = Low = ₹100): predicted close = ₹%.2f (clipped to the [Low, High] range)" % predict_close(best_ridge, 100, 100, 100))
'''
)
md(
    """
### 3. Explain the model which you have used and the feature importance using any model explainability tool?

**The model in short.** Ridge predicts the **close-to-open ratio** from three descriptions of the month: how far the high was above the open, how far the low was below it, and where the open sat inside the range. The ratio is multiplied by the open to get the close in rupees.

**The fitted equation:**

`Close / Open ≈ -0.532 + 0.739 × high_to_open + 0.797 × low_to_open + 0.019 × open_pos`

**Reading the coefficients:**

- **`high_to_open` (standardised β ≈ 0.65):** if High/Open rises by 10 percentage points and the other features stay the same, the predicted ratio rises by about 7.4 points, or ₹7.4 on a ₹100 stock.
- **`low_to_open` (standardised β ≈ 0.53):** if Low/Open rises by 10 points, the predicted ratio rises by about 8.0 points. A month that never fell far below its open tends to close higher.
- **`open_pos` (standardised β ≈ 0.04):** its effect is tiny. On its own it is strongly correlated with the target (about -0.76 in training). But `open_pos = (Open-Low)/(High-Low)` can be calculated from the other two ratios, so it adds little that is new (R² rises by about 0.002). I kept it because the tree models use it.

**Methods used:**

1. **Coefficients and standardised betas.** For a linear model with three features they describe the model exactly.
2. **Permutation importance on the holdout.** Each feature is shuffled 100 times and the increase in RMSE is recorded. For Ridge, `low_to_open` matters most (≈ **₹18.1**), then `high_to_open` (≈ **₹7.8**), while `open_pos` has no effect (≈ -₹0.1). For the tree models `open_pos` does matter (≈ ₹8.8 for the forest and ≈ ₹5.8 for boosting).
3. **Impurity importance of the trees.** Both tree models rank `high_to_open` first (0.41 and 0.46), then `open_pos` (0.40 and 0.30) and `low_to_open` (0.20 and 0.25). This differs from Ridge. Importance describes a particular model and does not show a cause.
4. **Sensitivity curves** (`fig_28_sensitivity.png`). One input changes and the others stay fixed. With Open = ₹100 and Low = ₹88, raising the High from ₹100 to ₹130 lifts the estimate from about ₹92.6 to ₹113.5. With Open = ₹100 and High = ₹115, raising the Low from ₹75 to ₹96 lifts it from about ₹92.7 to ₹108.6. With High = ₹105 and Low = ₹75, moving the Open from ₹78 to ₹105 lowers it from about ₹95.0 to ₹83.4.

**Why not SHAP or LIME?** With three features and a linear model, SHAP would show the same contributions as the scaled coefficients, and LIME would approximate a model that is already linear. SHAP would become useful if the final model were a tree ensemble.

**In summary,** the model learns where the close usually lies inside the month's range, starting from the open. It knows nothing about news, fundamentals or order flow, so its errors are largest when such events move the close to one end of the range.
"""
)

# === PART 5 ===

md("### 7.8 Leakage and realism check: could this model be used as a forecast?")
md(
    """
The model above uses the **same month's** Open, High and Low to estimate the Close. The problem statement asks for this, and it is useful once the month's range is known. Could it also predict next month's close before the month starts? No, because the inputs do not exist yet.

To see how hard a real forecast is, I built a second set of models. For each month *t* they use only information from the end of month *t−1*: the previous month's OHLC and range, momentum over 1, 3, 6 and 12 months, and 6-month volatility. The split is again 80/20 in time order and the metrics are the same. I added **directional accuracy**, the share of months in which the predicted direction from the previous close is correct. These models are simple and not tuned, because I only need a benchmark here.
"""
)
code(
    r'''
# Build a lagged, forecast-only dataset: features known at the end of month t-1, target = close of month t
lagged = pd.DataFrame(index=df.index)
lagged["prev_open"] = df["Open"].shift(1)
lagged["prev_high"] = df["High"].shift(1)
lagged["prev_low"] = df["Low"].shift(1)
lagged["prev_close"] = df["Close"].shift(1)
lagged["prev_range_pct"] = ((df["High"] - df["Low"]) / df["Open"]).shift(1)
lagged["ret_1m"] = df["Close"].pct_change().shift(1)
lagged["ret_3m"] = df["Close"].pct_change(3).shift(1)
lagged["ret_6m"] = df["Close"].pct_change(6).shift(1)
lagged["ret_12m"] = df["Close"].pct_change(12).shift(1)
lagged["vol_6m"] = df["Close"].pct_change().rolling(6).std().shift(1)
lagged["date"] = df["Date"]
lagged["close"] = df["Close"]
lagged = lagged.dropna().reset_index(drop=True)

lag_cols = ["prev_open", "prev_high", "prev_low", "prev_close", "prev_range_pct", "ret_1m", "ret_3m", "ret_6m", "ret_12m", "vol_6m"]
n_lag_train = int(np.floor(len(lagged) * 0.80))
lag_train = lagged.iloc[:n_lag_train].copy().reset_index(drop=True)
lag_test = lagged.iloc[n_lag_train:].copy().reset_index(drop=True)
y_lag_train = lag_train["close"].to_numpy()
y_lag_test = lag_test["close"].to_numpy()
lag_prev_close = lag_test["prev_close"].to_numpy()

print(f"Lagged dataset : {len(lagged)} months after dropping the first 12 rows needed for 12-month momentum")
print(f"Lagged train   : {len(lag_train)} months | {lag_train['date'].min():%b-%Y} to {lag_train['date'].max():%b-%Y}")
print(f"Lagged holdout : {len(lag_test)} months | {lag_test['date'].min():%b-%Y} to {lag_test['date'].max():%b-%Y}")
print(f"Share of up months in lagged train: {100 * np.mean(y_lag_train > lag_train['prev_close'].to_numpy()):.1f}% | in lagged holdout: {100 * np.mean(y_lag_test > lag_prev_close):.1f}%")

# Random-walk benchmark and three simple ML forecasters
lag_models = {
    "Ridge (alpha=10)": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))]),
    "Random Forest": Pipeline([("scaler", StandardScaler()), ("model", RandomForestRegressor(n_estimators=500, max_depth=4, min_samples_leaf=2, random_state=42, n_jobs=1))]),
    "Gradient Boosting": Pipeline([("scaler", StandardScaler()), ("model", GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=2, min_samples_split=6, random_state=42))]),
}
lag_predictions = {"Random walk (last close)": lag_prev_close.copy()}
for name, estimator in lag_models.items():
    estimator.fit(lag_train[lag_cols], y_lag_train)
    lag_predictions[name] = estimator.predict(lag_test[lag_cols])


def directional_accuracy(actual, predicted, previous_close):
    """Share of months where the predicted direction (vs last close) matches the actual direction."""
    return float(np.mean(np.sign(actual - previous_close) == np.sign(predicted - previous_close)))


lag_rows = []
for name, prediction in lag_predictions.items():
    metrics = regression_metrics(y_lag_test, prediction)
    direction = np.nan if name.startswith("Random walk") else directional_accuracy(y_lag_test, prediction, lag_prev_close)
    lag_rows.append(
        {
            "Model": name,
            "MAE (₹)": metrics["MAE"],
            "RMSE (₹)": metrics["RMSE"],
            "R²": metrics["R2"],
            "MAPE (%)": metrics["MAPE"],
            "Directional accuracy": direction,
            "Prediction min (₹)": float(prediction.min()),
            "Prediction max (₹)": float(prediction.max()),
        }
    )
lag_table = pd.DataFrame(lag_rows).set_index("Model")
display(lag_table.round(2))

print("\nPredicted up months (close > previous close) among the 35 holdout months:")
for name in ["Random Forest", "Gradient Boosting"]:
    print(f"  {name:18s}: {int(np.sum(lag_predictions[name] > lag_prev_close))} of {len(lag_test)}")
print(f"\nBaseline direction rates in the 35-month lagged holdout:")
print(f"  Always 'down' (predict close < previous close): {100 * np.mean(y_lag_test < lag_prev_close):.1f}%")
print(f"  Always 'up'   (predict close > previous close): {100 * np.mean(y_lag_test > lag_prev_close):.1f}%")
print("  The random walk predicts no change, so a strict directional accuracy is undefined for it.")
'''
)
code(
    r'''
# Visualise the forecast stress test: timeline and error bars
import matplotlib.dates as mdates

fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.8))
ax = axes[0]
ax.plot(lag_test["date"], y_lag_test, color=NAVY, lw=2.1, marker="o", markersize=3.2, label="Actual close")
ax.plot(lag_test["date"], lag_prev_close, color=SLATE, lw=1.4, ls="--", label="Random walk (last close)")
ax.plot(lag_test["date"], lag_predictions["Gradient Boosting"], color=CORAL, lw=1.7, label="Gradient Boosting forecast")
ax.plot(lag_test["date"], lag_predictions["Random Forest"], color=TEAL, lw=1.3, alpha=0.85, label="Random Forest forecast")
ax.set_title("(a) True forecasts: tracking, not anticipating, the collapse", fontsize=11.5)
ax.set_xlabel("Target month")
ax.set_ylabel("Close (₹ per share)")
ax.legend(loc="upper right", fontsize=7.9)
ax.set_ylim(0, 430)
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b-%y"))
ax.tick_params(axis="x", labelsize=8.4)

ax = axes[1]
lag_order = ["Random walk (last close)", "Ridge (alpha=10)", "Random Forest", "Gradient Boosting"]
lag_short = ["Random walk", "Ridge", "Random Forest", "GB"]
x_pos = np.arange(len(lag_order))
width = 0.38
lag_rmse = [lag_table.loc[name, "RMSE (₹)"] for name in lag_order]
lag_mae = [lag_table.loc[name, "MAE (₹)"] for name in lag_order]
bars_rmse = ax.bar(x_pos - width / 2, lag_rmse, width=width, color=TEAL, alpha=0.9, label="RMSE (₹)")
bars_mae = ax.bar(x_pos + width / 2, lag_mae, width=width, color=AMBER, alpha=0.95, label="MAE (₹)")
for bars_group in (bars_rmse, bars_mae):
    for bar in bars_group:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8.0, color=NAVY)
ax.set_xticks(x_pos)
ax.set_xticklabels(lag_short, rotation=14, ha="right", fontsize=8.6)
ax.set_ylabel("Forecast error on the 35-month holdout (₹)")
ax.set_title("(b) Forecast error: no material edge over the random walk", fontsize=11.5)
ax.set_ylim(0, max(lag_rmse) + 11)
ax.legend(fontsize=8.2, loc="upper left")
ax.grid(axis="y", alpha=0.35)
ax.set_axisbelow(True)
fig.suptitle("Forecast stress test: a high R² on price levels hides the absence of forecast skill", y=1.03, fontsize=13, fontweight="bold")
fig.tight_layout()
save_fig(fig, "fig_29_forecast_stress_test.png")
plt.show()
'''
)
md(
    """
**What the forecast test shows**

- R² is misleading on prices. A **random walk** (this month's close = last month's close) already reaches R² ≈ 0.90 and an RMSE of ≈ ₹39.35 on the 35 test months. Gradient Boosting has R² ≈ 0.906 and RMSE ≈ ₹38.75, only about 1.5% better, and its MAE (≈ ₹25.1) is worse than that of the random walk (≈ ₹24.2). Random Forest is about equal to the random walk (RMSE ≈ ₹39.0). Ridge with lagged features is worse (RMSE ≈ ₹43.3) and even predicts a negative price in 2020.
- **The direction is no reliable advantage.** 65.7% of the test months were down months, so always saying "down" is right in 65.7% of cases. Gradient Boosting reaches about 74.3% and Random Forest about 62.9%. But there are only 35 months from one crisis, and the errors in rupees are hardly better than the random walk. I would not call this forecasting skill.
- **The same-month model answers an easier question.** Its holdout RMSE (₹15.38) is far below the random walk's (₹39.35), because it knows the month's own range. Estimating the close of a month that has already traded is much easier than predicting the next one.
- **What a real forecast would need:** fundamentals (asset quality, capital, margins), sector and economic variables, news, prices and volumes at higher frequency, and time-series models for non-stationary data. None of this is in the 185 rows used here.
"""
)

# =============================================================================
# SECTION 8: FUTURE WORK, SAVING AND LOADING THE MODEL
# =============================================================================
md(
    """
## ***8.*** ***Future Work (Optional)***

### 1. Save the best performing ml model in a pickle file or joblib file format for deployment process.
"""
)
code(
    r'''
# Save the File: the fitted pipeline plus metadata and traceability outputs
import json
import platform

import scipy
import sklearn

model_path = MODEL_DIR / "best_model.joblib"
joblib.dump(best_ridge, model_path)

metadata = {
    "project": "Yes Bank Stock Closing Price Prediction",
    "model_type": "Ridge regression (alpha = 0.3) inside a RatioCloseRegressor pipeline",
    "target": "Close / Open ratio; predicted Close = Open x predicted ratio, clipped to [Low, High]",
    "input_columns": ["Open", "High", "Low"],
    "features": list(FEATURE_COLUMNS),
    "hyperparameters": {"alpha": float(ridge_fitted.alpha)},
    "training": {"months": int(len(train)), "start": f"{train['Date'].min():%Y-%m}", "end": f"{train['Date'].max():%Y-%m}"},
    "holdout": {"months": int(len(test)), "start": f"{test['Date'].min():%Y-%m}", "end": f"{test['Date'].max():%Y-%m}"},
    "cv": {
        "scheme": "TimeSeriesSplit(n_splits=5) on the training set",
        "rmse_mean": round(float(ridge_cv.mean()), 4),
        "rmse_sd": round(float(ridge_cv.std()), 4),
        "fold_rmse": [round(float(value), 4) for value in ridge_cv],
    },
    "holdout_metrics": {key: round(float(value), 4) for key, value in ridge_metrics.items()},
    "baselines_holdout_rmse": {name: round(float(metrics["RMSE"]), 4) for name, metrics in BASELINE_METRICS.items()},
    "usage": "from yes_bank_pipeline import predict_close; predict_close(model, open_price, high_price, low_price)",
    "environment": {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "joblib": joblib.__version__,
    },
}
with open(MODEL_DIR / "model_metadata.json", "w", encoding="utf-8") as handle:
    json.dump(metadata, handle, indent=2)

# Supporting artefacts for audit and traceability
comparison.to_csv(MODEL_DIR / "model_comparison.csv", index=False)
holdout_errors[["Date", "Open", "High", "Low", "Close", "Predicted", "AbsError", "PctError"]].to_csv(
    MODEL_DIR / "holdout_predictions.csv", index=False
)

print("Saved artefacts in models/:")
for path in sorted(MODEL_DIR.iterdir()):
    if path.is_file():
        print(f"  {path.name:28s} {path.stat().st_size / 1024:7.1f} KB")
print("\nBest model summary:")
print(f"  {metadata['model_type']}")
print(f"  Features: {metadata['features']}")
print(f"  CV RMSE: ₹{metadata['cv']['rmse_mean']:.4f} (± ₹{metadata['cv']['rmse_sd']:.2f})")
print(f"  Holdout metrics: {metadata['holdout_metrics']}")
'''
)
md(
    """
### 2. Again Load the saved model file and try to predict unseen data for a sanity check.
"""
)
code(
    r'''
# Load the File and predict unseen data: round-trip check
loaded_model = joblib.load(MODEL_DIR / "best_model.joblib")
loaded_pred = loaded_model.predict(X_test)
max_diff = float(np.max(np.abs(loaded_pred - ridge_pred)))
print("Loaded object type:", type(loaded_model).__name__)
reloaded_metrics = regression_metrics(y_test, loaded_pred)
print("Holdout metrics recomputed from the saved file:", {name: round(value, 4) for name, value in reloaded_metrics.items()})
print(f"Reloaded predictions match the in-memory model: {bool(np.allclose(loaded_pred, ridge_pred))} (max abs difference: ₹{max_diff:.8f})")

# Predict three holdout months with the loaded model
# (row 0 = Nov-2017, row 11 = Oct-2018, row 36 = Nov-2020)
sample_months = test.loc[[0, 11, 36], ["Date", "Open", "High", "Low", "Close"]].reset_index(drop=True)
sample_predictions = loaded_model.predict(sample_months[["Open", "High", "Low"]])
sanity_table = sample_months.copy()
sanity_table["Predicted_Close"] = sample_predictions
sanity_table["Abs_Error"] = (sanity_table["Close"] - sanity_table["Predicted_Close"]).abs()
sanity_table["Pct_Error"] = sanity_table["Abs_Error"] / sanity_table["Close"] * 100
print("\nSanity check on three unseen holdout months:")
display(
    sanity_table.style.hide(axis="index")
    .format({"Date": lambda d: d.strftime("%b-%Y"), "Open": "{:.2f}", "High": "{:.2f}", "Low": "{:.2f}", "Close": "{:.2f}", "Predicted_Close": "{:.2f}", "Abs_Error": "{:.2f}", "Pct_Error": "{:.1f}%"})
)
'''
)
code(
    r'''
# Sanity check on hypothetical new months (scenario analysis)
scenarios = pd.DataFrame(
    {
        "Scenario": [
            "Quiet month, open mid-range",
            "Wide range, open near the high",
            "Strong month, open near the low",
            "Flat month (Open = High = Low)",
        ],
        "Open": [100.0, 100.0, 100.0, 100.0],
        "High": [105.0, 105.0, 112.0, 100.0],
        "Low": [96.0, 75.0, 98.0, 100.0],
    }
)
scenario_predictions = predict_frame(loaded_model, scenarios[["Open", "High", "Low"]])
scenarios["Predicted_Close"] = scenario_predictions["Predicted_Close"].to_numpy()
scenarios["Implied Close/Open"] = (scenarios["Predicted_Close"] / scenarios["Open"]).round(4)
scenarios["Within [Low, High]?"] = scenarios["Predicted_Close"].between(scenarios["Low"], scenarios["High"])
display(scenarios.round(2))

print("Reading the scenarios:")
print("  - All predictions respect the month's [Low, High] range (the flat-month prediction is clipped to ₹100).")
print("  - A wide range with the open near the high produces a close estimate well below the open (about ₹85.7), consistent with Chart 10.")
print("  - A strong month with the open near the low produces a close estimate above the open (about ₹107.9).")

# Input validation demonstration: an impossible OHLC row is rejected before prediction
try:
    predict_close(loaded_model, open_price=100, high_price=90, low_price=95)
except ValueError as error:
    print(f"\nValidation example - invalid OHLC input rejected: {error}")
'''
)
md(
    """
### ***Congrats! Your model is successfully created and ready for deployment on a live server for a real user interaction !!!***

*This heading comes from the template. The model is saved and can be loaded, but it has not been deployed.*

### 3. Future work

**Data and features**
- **Daily prices:** they would turn 185 monthly rows into more than 4,000, and volume and turnover would add information that monthly prices lack.
- **Fundamentals and events:** asset quality (GNPA/NNPA), capital adequacy, net interest margin, provisions and regulatory actions. Dated event flags or a news-sentiment series could separate ordinary wide ranges from crisis months.
- **Market data:** Bank Nifty and Nifty returns, interest rates and bond yields, to separate moves of the bank from moves of the market.
- **Adjusted prices:** corrections for splits, bonus issues and the 2020 capital raise.

**Modelling**
- **Prediction intervals:** quantile regression, conformal prediction or bootstrapping. The errors grow with the price and the range, so an interval that widens with them would help more than a single MAE.
- **Models with regimes:** for example, different coefficients for calm and crisis periods. More model capacity alone will not help with 148 rows. More data is needed first.
- **Time-series models for a real forecast:** ARIMA, ETS, GARCH or sequence models, tested with rolling backtests. They would have to beat the random walk from Section 7.8.
- **Weights or an asymmetric loss:** useful if recent months matter more, or if estimating too high costs more than estimating too low.

**Deployment**

Azure Machine Learning, Streamlit and generative AI were not used, and nothing is deployed. The model was trained and tested on a local computer. There is a saved pipeline with input checks and a command line script (`scripts/predict_example.py`). The points below are plans.

- **Streamlit page:** fields for Open, High and Low, the estimate, the month's range and a warning when the reported close is far away.
- **Azure ML:** register the model, publish an endpoint, and log inputs and estimates so that a rising error starts a review.
- **Generative AI:** a language model could draft a short explanation of a flagged month from the model's own numbers. It would not take part in the calculation, and a person would approve the text.
- **Monitoring:** follow MAE and MAPE by month, watch for changes in price level and volatility, and retrain in time order with a review by a person. A model trained only on data before 2018 should not be trusted without such checks.
- **Documentation:** describe the scope and the limits of the model, and require a person's approval before it is used for valuation or risk.
"""
)

md(
    """
# **Conclusion**

The aim was to estimate Yes Bank's month-end closing price from the open, high and low of the same month, and to test the model in the order of time.

**The data.** One boom and one collapse dominate the 185 months. The close rose about 29-fold from ₹12.46 (Jul-2005) to ₹367.90 (Jul-2018) and then fell by 96.8% to ₹11.95 (Jul-2020). The raw prices are almost perfectly correlated (0.978–0.995). The tests showed a strong link between open and close (r = 0.978), a lower average return after 2017 (+3.12% to -5.40% per month, Welch p = 0.049, Mann-Whitney p = 0.010) and higher volatility (monthly SD 13.89% to 23.90%, Levene p = 0.0006).

**The model.** I divided the features by the opening price, which reduced the VIF from 35–82 to 2.3–3.7, and predicted the close-to-open ratio. Among three model families, tuned **Ridge** had the lowest CV error (RMSE ₹4.71). On the holdout it has MAE ₹9.90, MSE ₹236.66, RMSE ₹15.38, R² 0.9856 and MAPE 11.55%. It beats the rule "close = open" (RMSE ₹38.76) and the midpoint (₹20.51). Plain linear regression is just as accurate. The tuned Random Forest (₹19.70) and Gradient Boosting (₹16.87) were not better, so with 148 training rows the simple model was the right choice. For Ridge, `low_to_open` and `high_to_open` carry the signal, and `open_pos` adds almost nothing.

**The limits.** The inputs come from the same month, so this is an estimate within the month and not a forecast. A forecast with earlier months only was no better than a random walk (R² ≈ 0.90 for both, RMSE ₹38.75 against ₹39.35). The dataset is small, the prices are not adjusted, and there is no information about fundamentals or news. The errors grow with price and volatility, and the holdout error is about 3.3 times the CV error because the test months contain the crisis.

**Recommendation.** The model can serve as a quick cross-check of month-end prices. Months in which the reported close is far from the estimate should go to a person for review. It should **not** be used for trading or for forecasts. The next steps are daily data, prediction intervals and a small app with monitoring.

What I take from this project is that the choice of the target and the way of testing mattered much more than the choice of the algorithm.
"""
)

md(
    """
### ***Hurrah! You have successfully completed your Machine Learning Capstone Project !!!***

---

**How to reproduce this notebook**

- **Dataset:** `data/yes_bank_stock_prices.csv` (185 monthly rows).
- **Pipeline:** `src/yes_bank_pipeline.py` (`OHLCFeatureEngineer`, `RatioCloseRegressor`, `build_pipeline`, `predict_close`, `predict_frame`).
- **Run it again:** execute all cells from top to bottom. The figures go to `reports/figures/` and the model to `models/`.
- **Predict from the command line:** `python scripts/predict_example.py --open 100 --high 115 --low 88`, or pass `--csv` for a file with several months.
- **Report:** `reports/Yes_Bank_Stock_Price_Prediction_Report.md`, `.docx` and `.pdf`.
- **Slides:** `slides/Yes_Bank_Stock_Price_Prediction_Slides.pptx` and `.pdf`.
- **Repository:** https://github.com/miteshchvm/yes-bank-stock-price-prediction
"""
)

# =============================================================================
# BUILD AND EXECUTE THE NOTEBOOK
# =============================================================================
def build_notebook(execute: bool = True) -> None:
    """Assemble the notebook from the cells above and optionally execute it."""
    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata = {
        "kernelspec": {
            "display_name": "Python 3 (ipykernel)",
            "language": "python",
            "name": KERNEL_NAME,
        },
        "language_info": {
            "name": "python",
            "version": "3.13.5",
            "mimetype": "text/x-python",
            "file_extension": ".py",
        },
        "title": "Yes Bank Stock Closing Price Prediction",
        "authors": [{"name": "Mitesh Chavan"}],
    }
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    if execute:
        import nbclient

        print(f"Executing {len(cells)} cells with kernel '{KERNEL_NAME}' ...")
        client = nbclient.NotebookClient(
            notebook,
            timeout=1200,
            kernel_name=KERNEL_NAME,
            resources={"metadata": {"path": str(PROJECT_ROOT)}},
            allow_errors=False,
        )
        client.execute()
        print("Execution finished without errors.")
    nbf.write(notebook, str(NOTEBOOK_PATH))
    print(f"Notebook written to: {NOTEBOOK_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build and execute the Yes Bank capstone notebook.")
    parser.add_argument("--no-exec", action="store_true", help="Only write the .ipynb source; do not execute it.")
    args = parser.parse_args()
    build_notebook(execute=not args.no_exec)

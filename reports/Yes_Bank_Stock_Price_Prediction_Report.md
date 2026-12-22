# Yes Bank Stock Closing Price Prediction

### Estimating the month-end close from the month's open, high and low: a regression case study on 185 monthly observations (Jul-2005 to Nov-2020)

**Module 6: Machine Learning & Generative AI with Microsoft Azure, Regression Capstone**

**Author:** Mitesh Chavan  
**Date:** December 2026  
**GitHub:** https://github.com/miteshchvm/yes-bank-stock-price-prediction  
**Presentation video:** link to be added

---

---

## Contents

- Executive summary
- 1. Business context and problem statement
- 2. Dataset and data quality
- 3. Exploratory data analysis
- 4. Hypothesis testing
- 5. Feature engineering and data preparation
- 6. Modelling approach and validation design
- 7. Results and error analysis
- 8. Feature importance and explainability
- 9. Limitations and a forecast test
- 10. Business recommendations
- 11. Future work
- 12. Conclusion
- Appendix A. Reproducibility and repository structure
- Appendix B. Evaluation metric definitions
- Appendix C. Links and files

This report summarises the Module 6 regression project. The numbers, tables and charts come from the executed notebook (notebooks/Yes_Bank_Stock_Price_Prediction.ipynb), which also contains the code, the intermediate outputs and all 15 exploratory charts.

## Executive summary

Yes Bank's share price rose about 29-fold from ₹12.46 in July 2005 to ₹367.90 in July 2018. Two years later, in July 2020, it was at ₹11.95, a maximum drawdown of 96.8%. This project uses the bank's monthly prices from July 2005 to November 2020. It asks whether a machine-learning model can estimate the month-end closing price from the opening price and the trading range of the same month, and how such a model should be tested.

It can, within limits. I turned the raw prices into ratios to the opening price and predicted the close-to-open ratio. A tuned Ridge regression then has a cross-validation RMSE of ₹4.71 and a holdout RMSE of ₹15.38 (MAE ₹9.90, R² 0.9856, MAPE 11.55%). The holdout is the last 37 months, which contain both the peak of 2018 and the collapse of 2020. The model beats the rule 'close = open' (RMSE ₹38.76) and the midpoint of the month's range (₹20.51). It is closer than the midpoint in 24 of 37 months. The gain in average error is clear, while the gain in RMSE is uncertain because a few crisis months dominate it (Section 7.1). Plain linear regression is practically tied with Ridge. Random Forest and Gradient Boosting improved in cross-validation after tuning, but on the holdout they stayed behind the linear models (₹19.70 and ₹16.87 RMSE).

The main limitation is scope. High and Low are only known when the month is over, so the model gives an estimate within the month and cannot forecast. I tested a real next-month forecast separately, with information from earlier months only. It was no better than a random walk (R² ≈ 0.90 for both, RMSE ₹38.75 against ₹39.35). A high R² on prices mostly shows that prices stay near their last level. The model can support a month-end check and point out unusual months. It should not be used as a trading signal.

**Table 1. Results on the 37-month holdout (Nov-2017 to Nov-2020). CV RMSE comes from 5-fold TimeSeriesSplit on the training set only. The tuned Ridge model is the selected model.**

| Model | CV RMSE (₹) | MAE (₹) | MSE (₹²) | RMSE (₹) | R² | MAPE (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Mean of training close | - | 116.58 | 20,711.16 | 143.91 | −0.261 | 158.47 |
| Open baseline (Close = Open) | - | 23.46 | 1,502.27 | 38.76 | 0.909 | 22.13 |
| Midpoint baseline ((High+Low)/2) | - | 13.17 | 420.61 | 20.51 | 0.974 | 14.31 |
| OLS (Linear Regression) | 4.71 ± 2.33 | 9.87 | 235.60 | 15.35 | 0.986 | 11.52 |
| Ridge (tuned, alpha = 0.3): selected | 4.71 ± 2.32 | 9.90 | 236.66 | 15.38 | 0.986 | 11.55 |
| Random Forest (baseline) | 6.46 ± 3.44 | 10.68 | 312.70 | 17.68 | 0.981 | 12.20 |
| Random Forest (tuned) | 5.54 ± 2.43 | 11.18 | 387.99 | 19.70 | 0.976 | 12.65 |
| Gradient Boosting (baseline) | 6.70 ± 3.36 | 10.17 | 285.89 | 16.91 | 0.983 | 11.12 |
| Gradient Boosting (tuned) | 5.88 ± 2.59 | 10.28 | 284.58 | 16.87 | 0.983 | 11.73 |

> **In short.** Of the models tested, a linear model on three ratios works best, and Ridge and plain regression are equally good. The typical error is about ₹5 (median) or ₹10 (mean) per share, with misses of ₹28 to ₹49 in the five worst months. The model estimates the close once the month's range is known. It does not predict next month's price.

## 1. Business context and problem statement

Yes Bank is a well-known Indian private-sector bank. From 2018 onwards it was in the news because of the fraud case involving its founder, Rana Kapoor. Regulatory action, a change of leadership and a sharp loss of market confidence followed. The monthly closing price shows how the market revalued the bank. It peaked at ₹367.90 in July 2018, halved within two months and reached ₹11.95 in July 2020, after the COVID shock and the recapitalisation of the bank. Analysts, risk teams, auditors and valuation reviewers who work with such a stock have to judge whether a month-end price makes sense after a month of extreme moves.

The objective from the project brief is to predict the closing price of the month from its opening, highest and lowest prices. The target Close is continuous (₹ per share), and the inputs are the Open, High and Low of the same month. This is a supervised regression problem with 185 monthly observations. Three facts shape the method. The dataset is very small for machine learning. The price level is non-stationary and moves between ₹10 and ₹368. And the inputs are almost perfectly correlated with each other and with the target.

The scope needs a clear statement. Open, High and Low belong to the same month as the target, so the model cannot be used before the month has traded. Once the range is known, it estimates where the close should lie and helps to find months in which the reported close is unusually far from that estimate. It is not a next-month forecast. Section 9 tests a real forecast, which performs no better than a random walk.

The model could help analysts, risk and audit teams, and finance or valuation teams who want a quick cross-check of month-end prices. It can also serve as an example of how regression on price levels should be tested. The output is a point estimate with a typical error and not a trading recommendation. I wanted to answer four questions. How much of the close can be explained by the month's own range? Which part of the range matters most? Did returns and volatility change in the fraud-case era? And how well does a model trained on the past perform in the bank's most turbulent years?

![Figure 1. Yes Bank monthly close, July 2005 to November 2020. The shaded region is the fraud-case era from 2018 onwards, and the dashed line marks the train/test split. The stock rose about 29-fold to ₹367.90 (Jul-2018) and then fell 96.8% to ₹11.95 (Jul-2020).](figures/fig_01_close_over_time.png)

*Figure 1. Yes Bank monthly close, July 2005 to November 2020. The shaded region is the fraud-case era from 2018 onwards, and the dashed line marks the train/test split. The stock rose about 29-fold to ₹367.90 (Jul-2018) and then fell 96.8% to ₹11.95 (Jul-2020).*

## 2. Dataset and data quality

The dataset was provided with the course project and is included in the repository. It contains 185 monthly rows and five columns (Date, Open, High, Low and Close) from July 2005 to November 2020, a period of 15 years and 5 months. I parsed the month label (for example Jul-05) with the format %b-%y and sorted the rows by time. Prices are in rupees per share and are used as supplied. They are not adjusted for corporate actions such as splits, bonus issues or the 2020 capital raise, which is a limitation.

**Table 2. Data quality checks. No check found a problem, so no row was dropped or filled in.**

| Check | Result | Comment |
| --- | --- | --- |
| Rows × columns | 185 × 5 | One row per calendar month; Date, Open, High, Low, Close |
| Date range | Jul-2005 to Nov-2020 | 185 consecutive months, no calendar gaps |
| Missing cells | 0 | No imputation required |
| Duplicate rows / dates | 0 / 0 | Dates strictly increasing |
| OHLC ordering violations | 0 | High ≥ max(Open, Close, Low); Low ≤ min(Open, Close, High) |
| Non-positive prices | 0 | All prices strictly positive |
| Target uniqueness | 185 distinct values | Continuous regression target; no classes |

**Table 3. Descriptive statistics of the four price columns (₹ per share). The target Close is strongly right-skewed, with a mean of ₹105.20 and a median of ₹62.54.**

| Statistic | Open | High | Low | Close (target) |
| --- | --- | --- | --- | --- |
| Mean | 105.54 | 116.10 | 94.95 | 105.20 |
| Standard deviation | 98.88 | 106.33 | 91.22 | 98.58 |
| Minimum | 10.00 | 11.24 | 5.55 | 9.98 |
| 25th percentile | 33.80 | 36.14 | 28.51 | 33.45 |
| Median | 62.98 | 72.55 | 58.00 | 62.54 |
| 75th percentile | 153.00 | 169.19 | 138.35 | 153.30 |
| Maximum | 369.95 | 404.00 | 345.50 | 367.90 |
| Skewness | 1.26 | 1.22 | 1.29 | 1.25 |

The data is complete and consistent. The difficulties lie elsewhere. The price level changes enormously: the coefficient of variation is above 90%, and the mean close is ₹95.02 before 2018 and ₹148.86 from 2018 onwards, although the average return in the later period is negative. The raw prices repeat each other, with pairwise correlations of 0.978–0.995 and variance inflation factors of 34.6–81.9. Finally, monthly returns have fat tails (excess kurtosis 3.15) and their volatility changes over time. The later sections deal with each of these points.

## 3. Exploratory data analysis

The notebook contains 15 exploratory charts, each with the three questions of the course template. This section covers the findings that matter for the model and for its use. The charts describe all 185 months. The model is trained only on the training months.

### 3.1 One boom and one collapse

The closing price rose from ₹12.46 in July 2005 to ₹367.90 in July 2018, about 29.5 times the starting value, and then fell to ₹11.95 in July 2020. Over the whole period the compound annual growth rate is only about +1.1%. The drawdown chart shows two deep losses: −80.3% by March 2009, during the global financial crisis, and −96.8% by July 2020. The stock recovered from the first one over the following years. It had not recovered from the second one at the end of the sample. After a loss of 96.8%, the price has to rise by roughly 3,000% to return to the peak.

![Figure 2. Drawdown from the previous highest close. The fall of 2018–2020 is deeper than the fall of 2008–09.](figures/fig_08_drawdown.png)

*Figure 2. Drawdown from the previous highest close. The fall of 2018–2020 is deeper than the fall of 2008–09.*

### 3.2 Fat tails and higher volatility

Monthly returns average +1.50% with a standard deviation of 16.53%. The distribution is far from normal, with a skewness of 0.23 and an excess kurtosis of 3.15. Shapiro-Wilk (p = 5.7e-07) and Jarque-Bera (p = 1.4e-17) both reject normality. The best month was October 2019 (+70.0%, from ₹42.00 to ₹70.45) and the worst was July 2020 (−53.3%, from ₹25.60 to ₹11.95). Other extremes are September 2018 (−46.6%), October 2008 (−43.7%) and May 2009 (+62.6%). Fifteen months lie outside the 1.5×IQR fences. Risk measures based on a normal curve would understate such months, and the hypothesis tests need a check with rank-based methods.

![Figure 3. Distribution of monthly returns and a fitted normal curve. Extreme months are much more frequent than the normal curve suggests.](figures/fig_04_returns_distribution.png)

*Figure 3. Distribution of monthly returns and a fitted normal curve. Extreme months are much more frequent than the normal curve suggests.*

Volatility also changes. The 12-month rolling annualised volatility averages 50.5% over the sample and peaks at 113.7% in August 2020. Its average is 44.7% before 2018 and 73.2% from 2018 onwards. Based on all months in each era, annualised volatility rises from 48.1% to 82.8%. The average trading range rises from 21.2% to 37.9% of the open. There was an earlier storm too: in 2009 the rolling volatility reached 109%, almost the peak of 2020. So 2018–2020 was not the only turbulent period, but on average it was clearly more volatile than the years before.

![Figure 4. Twelve-month rolling annualised volatility. The average from 2018 onwards (73.2%) is well above the average before 2018 (44.7%).](figures/fig_07_rolling_volatility.png)

*Figure 4. Twelve-month rolling annualised volatility. The average from 2018 onwards (73.2%) is well above the average before 2018 (44.7%).*

![Figure 5. Returns and trading ranges by era. The mean monthly return falls from +3.1% to −5.4%, and the mean range rises from 21.2% to 37.9% of the open.](figures/fig_13_returns_by_era.png)

*Figure 5. Returns and trading ranges by era. The mean monthly return falls from +3.1% to −5.4%, and the mean range rises from 21.2% to 37.9% of the open.*

### 3.3 The four prices repeat each other

The four price columns are correlated at 0.978–0.995 (Open–Close 0.978, Low–Close 0.995, High–Close 0.985, Open–High 0.993). The relationship between Open and Close is close to proportional: r = 0.978 on the linear scale and 0.985 on log prices, with a log-log slope of 0.99. For this reason the model works with ratios. Both prices come from the same month, so part of the correlation only reflects the shared price level. It shows that the open is a strong anchor, but it is no evidence of forecasting skill.

![Figure 6. Open and Close on linear and log-log scales. The relationship is nearly proportional, which supports a ratio target. Many points from 2018 onwards lie below the 45° line.](figures/fig_09_open_vs_close.png)

*Figure 6. Open and Close on linear and log-log scales. The relationship is nearly proportional, which supports a ratio target. Many points from 2018 onwards lie below the 45° line.*

Months differ in where the close lands inside the range. Three ratios describe this: high_to_open = High/Open, low_to_open = Low/Open, and open_pos = (Open − Low)/(High − Low). The last one is the position of the open inside the range, from 0 at the low to 1 at the high. It has a strong negative correlation with the close-to-open ratio (r = −0.73). When a month opens near its high, the close tends to be below the open. The model learns from this kind of pattern.

![Figure 7. Position of the open inside the month's range and the close-to-open ratio. The relationship is strong (r = −0.73), but the points scatter widely, most of all in crisis months.](figures/fig_10_open_position_vs_return.png)

*Figure 7. Position of the open inside the month's range and the close-to-open ratio. The relationship is strong (r = −0.73), but the points scatter widely, most of all in crisis months.*

### 3.4 No reliable seasonal pattern

The average return differs between calendar months (October is highest at about +8.5%, June lowest at about −3.5%), but the spread within each month is very large. A Kruskal-Wallis test finds no significant difference (statistic 12.38, p = 0.336), so I did not use the month as a feature. The yearly returns show the boom and the collapse: +97.2% in 2006, +249.5% in 2009 and +106.8% in 2014, but −69.9% in 2008, −42.1% in 2018, −74.3% in 2019 and −68.7% in 2020 (January to November). The three years of losses from 2018 wiped out the gains of 2014–2017.

![Figure 8. Return per calendar year (first open to last close). The three years from 2018 to 2020 are all negative.](figures/fig_12_yearly_returns.png)

*Figure 8. Return per calendar year (first open to last close). The three years from 2018 to 2020 are all negative.*

## 4. Hypothesis testing

I defined three hypotheses after looking at the charts and tested each at α = 0.05 (two-sided). Because there are three tests on the same data, I also report the Bonferroni threshold α/3 = 0.0167. The tests describe the historical sample. They are not inputs to the model.

**Table 4. Hypothesis tests and decisions.**

| Hypothesis | Test | Statistic | p-value | Decision | Business implication |
| --- | --- | --- | --- | --- | --- |
| H1: Open and Close have no linear association (ρ = 0) | Pearson correlation (two-sided); Spearman and log-log checks | r = 0.978 (95% CI 0.971–0.984); Spearman ρ = 0.980; log-log r = 0.985 | 1.9e-126 | Reject H0 | Opening price is a strong anchor for estimating the close |
| H2: Mean monthly return is the same before and after 2018 | Welch t-test (unequal variances) + Mann-Whitney U | t = 2.03; U = 3,337; Cohen's d = 0.52 | Welch 0.049; MW 0.010 | Reject H0 (borderline on Welch) | Average returns were lower in the fraud-case era |
| H3: Monthly return variance is the same before and after 2018 | Levene (median-centred) + F-test; Welch on RangePct | Levene = 12.30; F = 0.338; RangePct 21.2% vs 37.9% | Levene 0.0006; F 6.8e-06; RangePct Welch 0.019 | Reject H0 | Volatility and trading ranges were clearly larger from 2018 |

### 4.1 H1: Open and Close are strongly associated

H0: the correlation between Open and Close is zero. The Pearson correlation is 0.978 (95% CI 0.971–0.984, p ≈ 1.9e-126). Spearman's rank correlation is 0.980 and the correlation of log prices is 0.985. All three agree, so the result does not depend on normal data or on the linear scale, and I reject H0. The association is expected, because both prices come from the same month, and it does not show forecasting skill. It supports using the open as an anchor and learning a proportional adjustment to it.

### 4.2 H2: average returns were lower after 2017

H0: the mean monthly return is the same before and after the start of 2018. The mean is +3.12% before 2018 (n = 149, median +2.86%, SD 13.89%) and −5.40% from 2018 onwards (n = 35, median −5.38%, SD 23.90%). The difference is 8.52 percentage points, a medium effect (Cohen's d ≈ 0.52). Welch's t-test gives t = 2.03 and p = 0.049, and the Mann-Whitney U test gives p = 0.010. Both reject H0 at α = 0.05. There are two caveats. The Welch p-value is just below 0.05 and would not pass the Bonferroni threshold, while the rank test would. And I chose the split because I already knew about the event. If the crisis era starts in September 2018 instead, the picture is similar: means of +3.04% and −7.45%, Welch p = 0.053, Mann-Whitney p = 0.006. Returns were lower in the later period, but the strength of the evidence depends on the test.

### 4.3 H3: volatility was higher after 2017

H0: the variance of monthly returns is the same in both eras. The monthly standard deviation rises from 13.89% to 23.90% (annualised 48.1% to 82.8%), and the variance ratio is 0.338. Levene's test, centred on the median, gives a statistic of 12.30 and p = 0.0006. The F-test gives p = 6.8e-06. I reject H0 at α = 0.05 and at the Bonferroni threshold. The monthly range also rises from 21.2% to 37.9% of the open (Levene p = 0.0013, Welch p = 0.019). The range comes from the same months, so it supports the result but is not an independent confirmation.

H1 and H3 stay significant after a correction for three tests. H2 passes the correction only with the rank test. The higher volatility is therefore the firmer of the two changes after 2017, and the difference in returns should be quoted with care.

## 5. Feature engineering and data preparation

### 5.1 What the model may see

The model may only use the Open, High and Low of the month it estimates. It never sees columns derived from the Close (returns, drawdowns or the close-to-open ratio as an input), the era label, the year, the month or any lagged value. Those columns are used only for the charts and the tests. I fixed the train/test split in Section 3 of the notebook, before the feature engineering, so that the test months could not influence it.

### 5.2 Feature engineering and multicollinearity

Raw Open, High and Low have VIFs of 81.9, 79.2 and 34.6. As features they would make the linear coefficients unstable, and the model would mostly learn the price level. Dividing by the opening price removes the level and makes a month at ₹10 comparable with a month at ₹350. I kept three features, high_to_open, low_to_open and open_pos, with VIFs of 2.26, 2.79 and 3.70. The usual limit is 5. A fourth candidate, range_pct = (High − Low)/Open, equals high_to_open − low_to_open exactly. I dropped it from the model because of this perfect collinearity and used it only in the charts.

**Table 5. Feature definitions, VIFs and correlation with the close-to-open ratio. The raw prices exceed the VIF limit of 5, and the ratio features stay below it.**

| Feature | Definition | VIF (raw levels) | VIF (model features) | Corr. with Close/Open |
| --- | --- | --- | --- | --- |
| Open | Opening price of the month | 81.93 | - | - |
| High | Highest price of the month | 79.20 | - | - |
| Low | Lowest price of the month | 34.56 | - | - |
| high_to_open | High / Open | - | 2.26 | 0.465 |
| low_to_open | Low / Open | - | 2.79 | 0.690 |
| open_pos | (Open − Low) / (High − Low) | - | 3.70 | −0.728 |
| range_pct | (High − Low) / Open = high_to_open − low_to_open | - | dropped (exact collinearity) | −0.035 |

![Figure 9. Variance inflation factors of the raw prices (35–82, red) and of the ratio features (2.3–3.7, teal).](figures/fig_18_vif_comparison.png)

*Figure 9. Variance inflation factors of the raw prices (35–82, red) and of the ratio features (2.3–3.7, teal).*

Does open_pos add anything once the other two ratios are in the model? I compared two OLS models on the full sample. With open_pos, R² rises from 0.7746 to 0.7763 (+0.0017), adjusted R² hardly changes (0.7721 to 0.7725), and AIC gets slightly worse (−414.85 to −414.26). The OLS coefficient is small (≈ 0.04 per unit, ≈ 0.08 standardised), and Ridge shrinks it to ≈ 0.02 on the training set. I kept the feature because the tree models use it and all models should get the same inputs. For the linear model, two features would do equally well.

### 5.3 Target transformation: predicting the close-to-open ratio

The model predicts the close-to-open ratio, Close/Open. The price in rupees is Open × predicted ratio. The model then no longer has to predict a rupee price at a level it has never seen. It learns a limited adjustment to an open that is already known. The ratio is also much easier to model than the price: its skewness is 0.14 (1.25 for the price), its mean is 1.01 and its SD is 0.16. I also tried the logarithm of the ratio. The cross-validation error was almost the same (CV RMSE ≈ ₹4.69) and the holdout RMSE slightly higher (≈ ₹15.65). I kept the simple ratio because a multiplier of 1.03 is easier to explain than a log return.

![Figure 10. Distribution of the raw close and of the close-to-open ratio. The skewness falls from 1.25 to 0.14.](figures/fig_16_target_transformation.png)

*Figure 10. Distribution of the raw close and of the close-to-open ratio. The skewness falls from 1.25 to 0.14.*

**Table 6. Rolling CV RMSE (₹, training set only) for two sets of features and two targets, with untuned models. Only the last row works for all three models.**

| Features | Target | OLS | Random Forest | Gradient Boosting |
| --- | --- | --- | --- | --- |
| Raw OHLC levels | Close (₹) | 5.34 | 36.71 | 36.49 |
| Raw OHLC levels | Close / Open | 21.85 | 12.27 | 11.91 |
| Normalised ratios | Close (₹) | 73.77 | 72.86 | 73.65 |
| Normalised ratios | Close / Open | 4.71 | 6.46 | 6.70 |

Table 6 is the main reason for this design. With raw prices and a raw target, OLS does reasonably well (₹5.34) because a straight line can be extended to higher prices. The tree models fail (≈ ₹37), because they cannot predict prices above those in their training data. With ratio features and a raw target, every model fails (≈ ₹73), because the price level is missing. Raw prices with a ratio target are still poor (≈ ₹12 for the trees and ₹21.85 for OLS). Only ratio features together with a ratio target work for all models (OLS ₹4.71, trees ₹6.46–6.70).

### 5.4 Missing values, outliers, encoding and scaling

Missing values: all 185 raw rows are complete, so nothing was filled in. Two derived columns have gaps by construction (the return of the first month and the first 12 months of the rolling volatility). They are used only in the charts and tests.

Outliers: the IQR screen flags 15 months on returns, 12 on the range percentage and 9 on the close. These are real market events and not data errors. I did not remove or cap them, because that would take out the kind of month that fills the test period and make the evaluation look better than it should. The ratio target, the limit to the month's range, the errors by sub-period and the rank tests deal with them.

Encoding: there is no categorical column. The only column that is not numeric is the date, which I used to sort and split the rows. The month is not a model input, because the seasonality test found no significant pattern (Section 3.4). The year is not one either, because it would only label the market period.

Scaling: StandardScaler is fitted inside the pipeline, on the training part of each fold only. Tree models do not need scaling, but Ridge does, because its penalty treats all coefficients alike.

Dimensionality reduction: not needed with three features and VIFs below 5. I ran PCA once as a diagnostic. The first component explains 99.7% of the variance of the raw prices and 71% of the variance of the ratio features.

### 5.5 Class imbalance (does not apply)

Imbalance is a problem of classification: one class appears far less often than another, and resampling, class weights or a different threshold can help. The target here is continuous with 185 distinct values, so there are no classes to balance. Two related issues do exist, a skewed target and very few crisis months. I handle them with the ratio target, with MAE and MAPE, with a test in time order and with errors by sub-period. SMOTE or synthetic samples would only copy a handful of crisis months and create false precision.

### 5.6 Split in time order and rolling cross-validation

The first 80% of months (148 rows, July 2005 to October 2017) form the training set. The last 20% (37 rows, November 2017 to November 2020) form the holdout. This is a hard test, because it contains the all-time high (July 2018, ₹367.90), the fall of September 2018, the decline of 2019 and the lows of 2020. Tuning and model comparison use 5-fold TimeSeriesSplit on the training set only, with growing training windows (28/24, 52/24, 76/24, 100/24 and 124/24 months). The holdout is used only for the final evaluation of each model.

What would a random split have shown? I tested this with OLS on the raw prices. The RMSE is ₹9.31 with a random 80/20 split and ₹15.82 with the split in time order, so the random result looks 41% better. There are two reasons. The random test months include many cheap and calm ones, and the model has already seen months that come after the test month. When both designs are scored on the same 37 late months, the shuffled folds give ₹12.57, which is 21% lower than ₹15.82. About half of the apparent gain therefore comes from training on the future.

![Figure 11. The 80/20 split in time order. The holdout contains the peak and the collapse. With a random split, the model could learn from the future.](figures/fig_17_train_test_split.png)

*Figure 11. The 80/20 split in time order. The holdout contains the peak and the collapse. With a random split, the model could learn from the future.*

## 6. Modelling approach and validation design

I compared three model families, each in an untuned and a tuned version, with the same features, target and folds. The code in src/yes_bank_pipeline.py contains the price checks, the feature engineering, the ratio target, the scaling and the limit to the month's range. The saved model file is the same pipeline that was evaluated.

**Table 7. Models, tuning method and selected hyperparameters. All searches use TimeSeriesSplit(5) on the training set only and score by RMSE in rupees.**

| Model | Role | Tuning | Selected configuration |
| --- | --- | --- | --- |
| Baselines: training mean; Close = Open; midpoint (High+Low)/2 | Simple rules to beat | None | - |
| Linear Regression (OLS) | Linear baseline | None (closed form) | Three features, ratio target, range clip |
| Ridge (Model 1) | Regularised linear model | GridSearchCV over alpha ∈ {0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100} | alpha = 0.3 |
| Random Forest (Model 2) | Non-linear bagged trees | RandomizedSearchCV, 30 candidates × 5 folds | 300 trees, max_depth 4, min_samples_leaf 4, max_features 1.0 |
| Gradient Boosting (Model 3) | Sequential boosted trees | RandomizedSearchCV, 40 candidates × 5 folds | 200 trees, learning_rate 0.02, max_depth 2, subsample 0.7, min_samples_split 4, min_samples_leaf 2 |

### 6.1 Model 1: Linear Regression and Ridge

OLS fits Close/Open = β0 + β1·high_to_open + β2·low_to_open + β3·open_pos, and the price is Open × ratio. It has a holdout MAE of ₹9.87, RMSE ₹15.35, R² 0.9857 and MAPE 11.52%, and a CV RMSE of ₹4.71 ± ₹2.33. For Ridge, the grid search selects alpha = 0.3. The CV RMSE is ₹4.711, against ₹4.714 for OLS, and the holdout RMSE is ₹15.38, against ₹15.35. The CV difference of ₹0.003 is tiny compared with the spread between folds (about ₹2.3), and on the holdout OLS is even ₹0.03 better. The two models are tied. I selected Ridge because my rule was the lowest CV error and because the penalty keeps the coefficients stable if the model is retrained on noisier data. The CV error stays between 4.71 and 4.73 for every alpha up to 1 and gets clearly worse only beyond 10. After the change to ratios there was little collinearity left for the penalty to correct.

### 6.2 Model 2: Random Forest

The baseline forest (300 trees) has a holdout MAE of ₹10.68, RMSE ₹17.68, R² 0.9810 and a CV RMSE of ₹6.46 ± ₹3.44. A random search over 30 candidates lowers the CV RMSE to ₹5.54 (−14.3%). The selected forest is more restricted (300 trees, max_depth 4, min_samples_leaf 4, max_features 1.0). On the holdout, however, it is worse than the baseline: RMSE rises from ₹17.68 to ₹19.70 (+11.4%), MAE from ₹10.68 to ₹11.18, and R² falls from 0.9810 to 0.9764. With 148 training rows, cross-validation is only a rough guide, and none of its folds looks like the crisis years. I report both versions and select neither.

### 6.3 Model 3: Gradient Boosting

The baseline Gradient Boosting model has a holdout MAE of ₹10.17, RMSE ₹16.91, R² 0.9826, MAPE 11.12% and a CV RMSE of ₹6.70 ± ₹3.36. A random search over 40 candidates lowers the CV RMSE to ₹5.88 (−12.2%) and selects cautious settings (learning_rate 0.02, 200 trees, max_depth 2, subsample 0.7). The holdout RMSE hardly changes (₹16.91 to ₹16.87, −0.2%). MAE rises slightly (₹10.17 to ₹10.28) and R² is practically the same (0.9827). This is the best non-linear model on the holdout, but it is still behind the linear models by about ₹1.5 in RMSE and by about ₹1.2 in CV RMSE.

### 6.4 Model comparison and selection

![Figure 12. Model comparison. Left: CV RMSE on the training set. Right: holdout RMSE and MAE. Ridge has the lowest CV error. On the holdout, plain linear regression is ₹0.03 better, so the two are tied.](figures/fig_24_model_comparison.png)

*Figure 12. Model comparison. Left: CV RMSE on the training set. Right: holdout RMSE and MAE. Ridge has the lowest CV error. On the holdout, plain linear regression is ₹0.03 better, so the two are tied.*

I selected the tuned Ridge model because it has the lowest CV RMSE (₹4.71). On the holdout it is tied with plain linear regression (RMSE ₹15.38, MAE ₹9.90, R² 0.9856, MAPE 11.55%). It is also easier to explain, check and retrain than a group of trees. The more complex models did not pay off on this small dataset. The holdout RMSE (₹15.38) is about 3.3 times the CV RMSE (₹4.71). The CV folds come from the calmer years 2005–2017, while the holdout contains the crisis with roughly 70% more volatility and higher prices. I report both numbers and split the holdout error by period in Section 7.2.

### 6.5 Which evaluation metric matters for the business?

**Table 8. Evaluation metrics and their use.**

| Metric | What it measures | Business role | Final model |
| --- | --- | --- | --- |
| MAE | Average absolute miss in rupees | Main accuracy measure, easy to explain to finance and audit | ₹9.90 (median ₹4.73) |
| RMSE | Square root of mean squared error, penalises large misses | Main risk measure, shows the misses in crisis months | ₹15.38 |
| R² | Share of variance in the close explained | Widely known, but looks high on price levels | 0.9856 |
| MAPE | Average percentage error | Comparison between price levels, unstable at very low prices (Mar-2020 error 127%) | 11.55% |
| MSE | Mean squared error in ₹² | Basis of RMSE, not used for communication | 236.66 |

MAE is the main business metric because it is in rupees and easy to understand. The estimate misses the actual close by about ₹10 on average, with a median of ₹4.73. RMSE is the main risk metric because it shows the large misses that an average hides: the five worst months each miss by ₹28–₹49. MAPE allows a comparison between price levels, but it becomes very large when the price is low. In 2019–2020 it is 15.2%, against 5.5% in the high-price period before, although the errors in rupees are smaller. R² does not decide anything here, because a random walk already reaches about 0.90 on nearly the same months (Section 9). For valuation work, a sensible target would be an error below 1–2% of the price in a normal month. The model does not reach it, with a median error of 5.3%. It is good enough to choose months for review and not precise enough to replace an official price.

## 7. Results and error analysis

The final Ridge model follows the actual close through the peak of 2018 and the long decline of 2019–2020. The median absolute error is ₹4.73. The estimate is within ₹5 in 19 of 37 months (51%) and within 10% in 26 of 37 (70%). The three worst misses are October 2018 (₹49.19, 26.2%), April 2019 (₹32.26, 19.2%) and August 2018 (₹30.81, 9.0%).

![Figure 13. Final Ridge model on the 37-month holdout. (a) Actual and predicted close, with the midpoint rule for comparison and the three worst misses marked. (b) Actual against predicted close.](figures/fig_25_actual_vs_predicted.png)

*Figure 13. Final Ridge model on the 37-month holdout. (a) Actual and predicted close, with the midpoint rule for comparison and the three worst misses marked. (b) Actual against predicted close.*

### 7.1 Comparison with the midpoint rule

The midpoint of the month's high and low is the strongest simple rule, so I checked the gain over it separately. The comparison goes month by month through the 37 holdout months. The intervals come from 20,000 bootstrap samples of these months (seed 42). The script scripts/compare_baselines.py produces the numbers and saves them in models/baseline_comparison.json.

**Table 9. Ridge against the midpoint rule and against plain linear regression.**

| Check | Result | Reading |
| --- | --- | --- |
| Months in which Ridge is closer than the midpoint | 24 of 37 | A majority, but not every month |
| Wilcoxon signed-rank test on absolute errors | p = 0.031 | The difference is unlikely to be chance |
| Gain in MAE (from ₹13.17 to ₹9.90) | 95% interval ₹0.28 to ₹6.80 | Clear gain on the typical month |
| Gain in RMSE (from ₹20.51 to ₹15.38) | 95% interval −₹1.74 to ₹11.96 | Uncertain, because a few crisis months dominate RMSE |
| CV RMSE, five training folds | ₹4.71 against ₹6.13; Ridge better in all five | The gain also exists in the calmer years |
| Largest gap between a Ridge and an OLS estimate | ₹0.58 | The two linear models are interchangeable |

### 7.2 Where the errors are

**Table 10. Error by sub-period. Errors in rupees are larger in the first period with high prices. Errors in percent are larger in the second period with lower prices.**

| Sub-period | Months | Mean close (₹) | RMSE (₹) | MAE (₹) | MAPE (%) |
| --- | --- | --- | --- | --- | --- |
| Nov-2017 to Dec-2018 | 14 | 291.82 | 18.68 | 12.61 | 5.48 |
| Jan-2019 to Nov-2020 | 23 | 75.93 | 12.97 | 8.24 | 15.24 |
| Full holdout | 37 | 157.62 | 15.38 | 9.90 | 11.55 |

**Table 11. The eight largest holdout errors (prices in ₹). Most of these months have a very wide range.**

| Month | Open | High | Low | Close | Predicted | Abs. error (₹) | Error (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Oct-2018 | 180.00 | 268.45 | 168.60 | 188.05 | 237.24 | 49.19 | 26.2 |
| Apr-2019 | 277.00 | 285.90 | 165.30 | 168.00 | 200.26 | 32.26 | 19.2 |
| Aug-2018 | 369.95 | 404.00 | 338.00 | 343.40 | 374.21 | 30.81 | 9.0 |
| Sep-2018 | 347.20 | 350.00 | 166.15 | 183.45 | 212.52 | 29.07 | 15.8 |
| Mar-2020 | 35.20 | 87.95 | 5.55 | 22.45 | 50.89 | 28.44 | 126.7 |
| Jan-2019 | 182.85 | 236.30 | 181.15 | 194.30 | 221.69 | 27.39 | 14.1 |
| Feb-2019 | 197.00 | 236.90 | 167.65 | 231.20 | 205.30 | 25.90 | 11.2 |
| Nov-2018 | 192.00 | 231.40 | 147.00 | 169.65 | 187.79 | 18.14 | 10.7 |

Why do these misses happen? The model knows how far the price moved above and below the open. It does not know the reason, or whether the high or the low came first. In October 2018 the stock opened at ₹180, traded between ₹168.60 and ₹268.45 and closed near the low at ₹188.05. The model expected ₹237.24, a price in the upper part of the range. In March 2020 the range was 234% of the open (High ₹87.95, Low ₹5.55), and the close was ₹22.45. News and order flow drove these months, and the three inputs contain no information about them. Different hyperparameters would not change that.

### 7.3 Residuals

The training residuals have a mean of ₹0.16, an SD of ₹4.63 and a skewness of −0.80. The holdout residuals have a mean of −₹5.70, an SD of ₹14.49 and a skewness of −0.96, so the model estimates too high in crash months. Shapiro-Wilk rejects normality for the holdout residuals (p = 0.0017). The Breusch-Pagan test rejects constant variance for the training residuals (LM = 51.73, p = 3.4e-11): the errors grow with the price and with the range. The point estimates are still usable. Standard errors of the OLS coefficients would not be reliable, and a version for real use should give prediction intervals.

![Figure 14. Residual diagnostics. The spread grows with the predicted price, and the holdout residuals have a long left tail.](figures/fig_26_residuals.png)

*Figure 14. Residual diagnostics. The spread grows with the predicted price, and the holdout residuals have a long left tail.*

## 8. Feature importance and explainability

The fitted equation is Close/Open ≈ −0.532 + 0.739·high_to_open + 0.797·low_to_open + 0.019·open_pos. The standardised coefficients are 0.65, 0.53 and 0.04. If High/Open rises by 10 percentage points and the other features stay the same, the predicted ratio rises by about 7.4 points, or ₹7.4 on a ₹100 stock. The same change in Low/Open raises it by about 8.0 points. A higher high and a higher low both point to a higher close. A month that never fell far below its open usually ended higher.

**Table 12. Ridge coefficients and importance measures. ΔRMSE is the mean increase in holdout RMSE when one feature is shuffled (100 repeats). Impurity importance comes from the fitted tree models.**

| Feature | Coefficient (ratio units) | Std. beta | Ridge ΔRMSE (₹) | RF ΔRMSE (₹) | GB ΔRMSE (₹) | RF impurity | GB impurity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| high_to_open | 0.7387 | 0.65 | 7.84 | 4.20 | 7.02 | 0.41 | 0.46 |
| low_to_open | 0.7968 | 0.53 | 18.13 | 10.49 | 13.56 | 0.20 | 0.25 |
| open_pos | 0.0186 | 0.04 | −0.07 | 8.81 | 5.79 | 0.40 | 0.30 |

![Figure 15. Feature importance by method. high_to_open and low_to_open dominate the linear model. open_pos adds nothing for Ridge but is used by the tree models.](figures/fig_27_feature_importance.png)

*Figure 15. Feature importance by method. high_to_open and low_to_open dominate the linear model. open_pos adds nothing for Ridge but is used by the tree models.*

For Ridge, low_to_open has the largest permutation importance (ΔRMSE ₹18.13), followed by high_to_open (₹7.84), while open_pos has no effect (−₹0.07). The standardised coefficients put high_to_open first (0.65 against 0.53), because the features have different spreads. Both features clearly matter. The tree models also use open_pos (ΔRMSE ₹8.81 for Random Forest and ₹5.79 for Gradient Boosting), and their impurity importance ranks high_to_open first (0.41 and 0.46). Importance therefore describes a particular model and does not show what causes the price to move. The Ridge result is easy to explain: open_pos can be calculated from the other two ratios, so it adds little that is new (R² rises by about 0.002).

![Figure 16. Response of the Ridge estimate to one input at a time, with the others fixed. A higher high or low raises the estimate. An open nearer the high lowers it.](figures/fig_28_sensitivity.png)

*Figure 16. Response of the Ridge estimate to one input at a time, with the others fixed. A higher high or low raises the estimate. An open nearer the high lowers it.*

A few examples show how the model behaves. With Open = ₹100 and Low = ₹88, raising the High from ₹100 to ₹130 lifts the estimate from ₹92.63 to ₹113.46. With Open = ₹100 and High = ₹115, raising the Low from ₹75 to ₹96 lifts it from ₹92.65 to ₹108.62. With High = ₹105 and Low = ₹75, moving the Open from ₹78 to ₹105 lowers it from ₹95.00 to ₹83.40, so an open at the high points to a lower close. Every estimate is limited to the month's [Low, High] range. No holdout estimate reached that limit, but a flat month (Open = High = Low = ₹100) correctly gives ₹100.00.

I did not use SHAP or LIME. With three features and a linear model, SHAP values would show the same contributions as the scaled coefficients, and LIME would approximate a model that is already linear. SHAP would become useful if the final model were a tree ensemble.

## 9. Limitations and a forecast test

### 9.1 An estimate within the month

The close always lies between the month's low and high, so once the range is known, the close is already partly determined. The opening price alone also explains about 91% of the variance in the close (R² 0.909 for 'close = open'). Both facts help the model to its R² of 0.9856. The brief asks for exactly this task, and it is a useful one, but it is no forecast. Someone who wants next month's price before the month starts needs a different model, different data and a different test.

### 9.2 How hard is a real forecast?

To find out, I built a second set of models. For each month t they use only information from the end of month t−1: the previous month's OHLC and range, momentum over 1, 3, 6 and 12 months, and 6-month volatility. After dropping the first 12 rows, which lack 12-month momentum, 172 months remain. The same 80/20 split in time order gives 137 training months (Aug-2006 to Dec-2017) and 35 holdout months (Jan-2018 to Nov-2020). These models are simple and not tuned, because I only needed a benchmark.

**Table 13. Forecast test with lagged features on 35 holdout months. Directional accuracy is the share of months in which the direction from the previous close is predicted correctly. 65.7% of the months were down months, so 'always down' would score 65.7%. The random walk predicts no change, so it has no directional accuracy.**

| Model | MAE (₹) | RMSE (₹) | R² | MAPE (%) | Directional accuracy | Prediction range (₹) |
| --- | --- | --- | --- | --- | --- | --- |
| Random walk (last close) | 24.24 | 39.35 | 0.903 | 23.03 | - | 11.95 – 367.90 |
| Ridge (alpha = 10) | 28.47 | 43.26 | 0.883 | 33.88 | 37.1% | −2.03 – 362.74 |
| Random Forest | 26.92 | 39.00 | 0.905 | 27.88 | 62.9% | 16.47 – 324.11 |
| Gradient Boosting | 25.14 | 38.75 | 0.906 | 23.48 | 74.3% | 14.65 – 343.27 |

![Figure 17. Forecast test. The random walk already has R² ≈ 0.90, and the RMSE of the best model is only about 1.5% lower.](figures/fig_29_forecast_stress_test.png)

*Figure 17. Forecast test. The random walk already has R² ≈ 0.90, and the RMSE of the best model is only about 1.5% lower.*

The random walk already has R² ≈ 0.90 and an RMSE of ₹39.35. Gradient Boosting reaches R² ≈ 0.906 and ₹38.75, about 1.5% better, but its MAE (₹25.14) is worse than that of the random walk (₹24.24). Random Forest is about equal to the random walk (RMSE ₹39.00, R² 0.905). Ridge with lagged features is worse (RMSE ₹43.26) and even predicts a negative price in 2020, because a straight line does not stop at zero.

The direction is no reliable advantage either. Gradient Boosting is right in about 74.3% of the months (it predicts a rise in 19 of 35) and Random Forest in about 62.9%, while always saying 'down' would score 65.7%. With 35 months from a single crisis, I would not call this forecasting skill.

The same-month model has a much lower holdout RMSE (₹15.38) because it knows the month's own range. Estimating the close of a month that has already traded is a much easier question than predicting the next one.

### 9.3 Other limitations

- Small sample: there are 148 training months and 37 holdout months. The RMSE of the CV folds ranges from ₹2.51 to ₹8.89, so every single metric is uncertain.
- One stock and one crisis: almost the whole holdout is a crisis period. For a calm market, I only have the validation folds from before 2018.
- Unadjusted prices: splits, bonus issues and the 2020 capital raise are not corrected. This may affect the level and the continuity of the series.
- No fundamentals, news or market data: asset quality, capital, margins, regulatory actions, interest rates and index returns are missing, so the model cannot foresee a collapse caused by news.
- Uneven errors: they grow with the price level and are larger in months with a wide range (Breusch-Pagan p ≈ 3.4e-11). One RMSE for all months hides this.
- R² looks high on any price series. MAE, RMSE and MAPE say more, although MAPE is unstable at low prices (Mar-2020 error 126.7%).
- No uncertainty per estimate: the model returns one number. A later version should give an interval that widens with the range and the volatility.
- The 'fraud-case era' is a label chosen afterwards from public events. I use it for description and tests, not as a feature. The evidence for H2 is borderline in Welch's t-test.
- The saved model depends on the library versions listed in models/model_metadata.json. Retraining on new data should follow the same time-ordered procedure.

## 10. Business recommendations

The model fits one situation: a month has ended, and someone wants a quick check of the closing price. If the reported close is far from the estimate, a person should look at the price, the data source and possible corporate actions. A large gap is a reason to look and no proof of an error, above all in a month with a wide range.

- Suitable uses: cross-checks of month-end prices, checks of accruals or valuations, and finding months with an unusual close.
- Unsuitable uses: forecasts of next month's price, trading signals, position sizing, or any decision before the month's range is known. The forecast test showed no reliable advantage over a random walk.
- Report the errors in full: MAE (₹9.90) and RMSE (₹15.38) in rupees, MAPE (11.55%), the median error (₹4.73) and the worst misses (₹28–₹49). R² alone is not enough.
- Show an error band that widens with the monthly range. A single number suggests too much certainty when the range is 50% of the open or more.
- A person should approve every use that feeds a valuation, a risk limit or an external report, and the limits of the model should be documented next to its output.
- Retrain in time order and follow MAE and MAPE by month. If the next years look like 2018–2020, expect errors close to the holdout (₹15) and not to the CV (₹4.7).
- Combine the model with other checks. It already rejects impossible prices, but it does not check for corporate actions.

> **Suggested review rule.** Estimate the close from the month's open, high and low. Review the month if the actual close differs from the estimate by more than ₹10 or 10%, or if the range exceeds 40% of the open. With these limits the rule flags 18 of 148 training months and 17 of 37 holdout months. That is a lot of work in a crisis, so a team should adjust the limits to the time it has.

## 11. Future work

- More data: daily prices (more than 4,000 rows instead of 185), volume, delivery percentage and turnover, adjusted for corporate actions. Fundamentals (GNPA/NNPA, capital adequacy, net interest margin, provisions), market data (Bank Nifty and Nifty returns, interest rates, bond yields) and dated event or news features would add what prices alone cannot show.
- Prediction intervals: quantile regression, conformal prediction or bootstrapping, with bands that widen with the monthly range and the volatility.
- Other models: Gradient Boosting on more data, models with different coefficients for calm and crisis periods, and time-series models (ARIMA, ETS, GARCH or sequence models) for a real forecast. They should be tested with rolling backtests against a random walk, which has R² ≈ 0.90 and RMSE ≈ ₹39 here.
- Weights or an asymmetric loss: useful if recent months matter more, or if estimating too high costs more than estimating too low.
- Monitoring: follow MAE and MAPE by month, watch for changes in price level, range and volatility, and retrain in time order with a review by a person.

### 11.1 Azure, Streamlit and generative AI: status and plan

Azure Machine Learning, Streamlit and generative AI were not used in this project, and nothing is deployed. I trained and tested the model in a local Python environment. What exists is a saved pipeline with the input checks, the features, the scaling, the Ridge model and the limit to the month's range. A command line script loads it and returns an estimate for one month or for a CSV file. The reloaded file gives the same holdout metrics as the notebook. Table 14 shows how the missing parts could be added.

**Table 14. Deployment status and next steps.**

| Component | Status today | How it could be added |
| --- | --- | --- |
| Saved model | Done: models/best_model.joblib | Keep one version per training date |
| Command line use | Done: scripts/predict_example.py | - |
| Streamlit page | Not built | Three input fields, the estimate, the month's range, and a warning when the reported close is far away |
| Azure Machine Learning | Not used | Register the model, run training as a job, publish a managed endpoint, log every estimate and the actual close, and start a review when the error rises |
| Generative AI | Not used | Draft a short explanation of a flagged month from the model's own numbers. It takes no part in the calculation, and a person approves the text |

## 12. Conclusion

The aim was to estimate Yes Bank's month-end closing price from the open, high and low of the same month, and to test the model in the order of time. The 185 months contain one boom and one collapse: the close rose about 29-fold to ₹367.90 in July 2018 and then fell by 96.8% to ₹11.95 in July 2020. The raw prices are almost perfectly correlated, and the returns have fat tails. The tests confirmed a strong link between open and close (r = 0.978), a lower average return after 2017 (+3.12% to −5.40% per month, Welch p = 0.049, Mann-Whitney p = 0.010) and higher volatility (monthly SD 13.89% to 23.90%, Levene p = 0.0006).

I divided the features by the opening price, which lowered the VIFs from 35–82 to 2.3–3.7, and predicted the close-to-open ratio. Of three model families, tuned Ridge had the lowest CV RMSE (₹4.71). On the holdout it reaches MAE ₹9.90, MSE ₹236.66, RMSE ₹15.38, R² 0.9856 and MAPE 11.55%. It beats the rule 'close = open' (RMSE ₹38.76) and the midpoint (₹20.51). Plain linear regression is just as accurate, so the linear form matters and the penalty does not. The tuned Random Forest (₹19.70) and Gradient Boosting (₹16.87) were not better. For Ridge, low_to_open and high_to_open carry the signal, and the position of the open adds almost nothing.

The model has clear limits. It estimates a month that has already traded and cannot forecast. With information from earlier months only, the best model was no better than a random walk (R² ≈ 0.90 for both, RMSE ₹38.75 against ₹39.35). The dataset is small, the prices are not adjusted, and fundamentals and news are missing. The holdout error is about 3.3 times the CV error, because the test months contain the crisis. Within these limits the model can give a quick second opinion on a month-end price. It should not be used for trading. The next steps would be daily data, prediction intervals and a small app with monitoring.

> **What I learned.** The choice of the target and the way of testing mattered much more than the choice of the algorithm. Comparing every score with a simple rule kept me from trusting a high R² too early.

---

## Appendix A. Reproducibility and repository structure

The repository contains everything needed to repeat the analysis: the dataset, the pipeline code, the executed notebook, the saved model, the figures, this report and the slides. The notebook can be run from the project root or from the notebooks/ folder. The saved model was loaded and scored again, and its results match the numbers in this report.

```text
yes-bank-stock-price-prediction/
├── README.md                         Overview, results, how to run
├── requirements.txt                  Tested package versions
├── data/
│   └── yes_bank_stock_prices.csv     185 monthly rows (Date, Open, High, Low, Close)
├── notebooks/
│   └── Yes_Bank_Stock_Price_Prediction.ipynb   Executed notebook
├── src/
│   └── yes_bank_pipeline.py          Price checks, features, ratio target, prediction
├── scripts/
│   ├── build_notebook.py             Writes and runs the notebook
│   ├── predict_example.py            Estimate a close from Open, High and Low
│   └── compare_baselines.py          Saved model against the simple rules
├── models/
│   ├── best_model.joblib             Fitted Ridge pipeline (alpha = 0.3)
│   ├── model_metadata.json           Features, metrics, library versions
│   ├── model_comparison.csv          Results of all models and simple rules
│   ├── baseline_comparison.json      Ridge against the midpoint rule and OLS
│   └── holdout_predictions.csv       Actual and predicted close, 37 months
├── reports/                          This report and all 29 charts in figures/
└── slides/                           Presentation (PPTX and PDF)
```

```text
# Install the packages
python -m pip install -r requirements.txt

# Estimate a month-end close from Open, High and Low
python scripts/predict_example.py --open 100 --high 115 --low 88

# Score the saved model again and compare it with the simple rules
python scripts/compare_baselines.py
```

## Appendix B. Evaluation metric definitions

**Table 15. Metric definitions, with n = 37 holdout months. Lower is better for MAE, MSE, RMSE and MAPE; higher is better for R².**

| Metric | Definition | Interpretation in this project |
| --- | --- | --- |
| MAE | (1/n) Σ \|y − ŷ\| | Average miss in rupees, the main business metric (₹9.90, median ₹4.73) |
| MSE | (1/n) Σ (y − ŷ)² | Mean squared error in ₹², the basis of RMSE (236.66) |
| RMSE | √MSE | Error in rupees that penalises large misses, the main risk metric (₹15.38) |
| R² | 1 − Σ(y − ŷ)² / Σ(y − ȳ)² | Share of the variance in the close that is explained. High on any price series (0.9856) |
| MAPE | (100/n) Σ \|y − ŷ\| / y | Error in percent, unstable at low prices (11.55%) |
| CV RMSE | Mean of 5 rolling-origin fold RMSEs on the training set | Used to choose the model. The holdout is never used for tuning (₹4.71 ± ₹2.32) |

## Appendix C. Links and files

**Table 16. Links and files.**

| Item | Location |
| --- | --- |
| GitHub repository | https://github.com/miteshchvm/yes-bank-stock-price-prediction |
| Presentation video | Link to be added |
| Notebook | notebooks/Yes_Bank_Stock_Price_Prediction.ipynb (192 cells, executed without errors) |
| Report | reports/Yes_Bank_Stock_Price_Prediction_Report (.md, .docx, .pdf) |
| Saved model | models/best_model.joblib |
| Slides | slides/Yes_Bank_Stock_Price_Prediction_Slides (.pptx, .pdf) |

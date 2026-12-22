# Yes Bank Stock Closing Price Prediction

This project estimates the month-end closing price of Yes Bank shares from the opening, highest and lowest price of the same month. The data covers 185 months, from July 2005 to November 2020. In that time the share price rose from ₹12 to ₹368 and fell back to ₹12. I compared Ridge regression, Random Forest and Gradient Boosting, tested them on the last 37 months, and checked them against simple rules that need no machine learning.

The model needs the high and the low of the month, so it can only be used after the month has traded. It is an estimate within the month and not a forecast.

## Main results

Test period: November 2017 to November 2020 (37 months), which includes the peak and the collapse. CV RMSE is the cross-validation error on the 148 training months.

| Model | CV RMSE (₹) | MAE (₹) | RMSE (₹) | R² | MAPE (%) |
|---|---:|---:|---:|---:|---:|
| Rule: close = open | - | 23.46 | 38.76 | 0.909 | 22.13 |
| Rule: midpoint of high and low | - | 13.17 | 20.51 | 0.974 | 14.31 |
| Linear regression | 4.71 | 9.87 | 15.35 | 0.986 | 11.52 |
| **Ridge (selected)** | **4.71** | **9.90** | **15.38** | **0.986** | **11.55** |
| Random Forest (tuned) | 5.54 | 11.18 | 19.70 | 0.976 | 12.65 |
| Gradient Boosting (tuned) | 5.88 | 10.28 | 16.87 | 0.983 | 11.73 |

- Ridge and plain linear regression are tied. I selected Ridge because it had the lowest cross-validation error, by a very small margin.
- Half of the Ridge estimates are within ₹4.73 of the actual close. A few crisis months cause most of the large errors, with a worst miss of ₹49.19 in October 2018.
- Ridge is closer than the midpoint rule in 24 of 37 months. The 95% interval for the gain in MAE is ₹0.28 to ₹6.80. For RMSE it is −₹1.74 to ₹11.96, so that gain is uncertain.
- A separate test with data from earlier months only was no better than a random walk (RMSE ₹38.75 against ₹39.35). The project cannot predict next month's price.

![Actual and predicted close on the test months](reports/figures/fig_25_actual_vs_predicted.png)

![Monthly closing price from 2005 to 2020](reports/figures/fig_01_close_over_time.png)

## Data

The file [`data/yes_bank_stock_prices.csv`](data/yes_bank_stock_prices.csv) was provided with the AlmaBetter course project and is included here. It has one row per month with the columns Date, Open, High, Low and Close (₹ per share). There are no missing values, no gaps in the calendar and no impossible prices. The prices are not adjusted for splits, bonus issues or the 2020 capital raise. The course material does not state a licence for the file.

## Approach

1. **Exploration:** 15 charts and three hypothesis tests. Volatility was clearly higher from 2018 (Levene p = 0.0006). Average returns were lower, but that evidence is borderline (Welch p = 0.049).
2. **Features:** the raw prices are almost copies of each other (VIF 35 to 82). I used `High/Open`, `Low/Open` and the position of the open inside the range instead (VIF 2.3 to 3.7).
3. **Target:** the models predict `Close/Open`, which is then multiplied by the open. With raw prices the tree models had a CV RMSE of about ₹37. With ratios it is about ₹6.5.
4. **Validation:** training on the first 148 months, testing on the last 37, and `TimeSeriesSplit` with 5 folds for tuning. For linear regression on raw prices, a random split would have made the error look 41% lower. On the same 37 months, shuffled folds give ₹12.57 against ₹15.82.
5. **Error analysis:** results by period, the worst months, residual tests, feature importance and a forecast test.

## Repository structure

```text
├── data/          monthly prices (CSV)
├── notebooks/     executed notebook with code, charts and explanations
├── src/           pipeline: price checks, features, ratio target, prediction
├── scripts/       predict_example.py, compare_baselines.py, build_notebook.py
├── models/        saved Ridge pipeline, metrics and test predictions
├── reports/       report (Markdown, Word, PDF) and 29 figures
└── slides/        presentation (PowerPoint, PDF)
```

## How to run

The project was tested with Python 3.13.

```bash
git clone https://github.com/miteshchvm/yes-bank-stock-price-prediction.git
cd yes-bank-stock-price-prediction
python -m venv .venv
.venv\Scripts\activate          # Linux or macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Estimate one month:

```bash
python scripts/predict_example.py --open 100 --high 115 --low 88
```

```text
Open ₹100.00 | High ₹115.00 | Low ₹88.00 -> predicted close ₹102.68  (close/open = 1.0268)
```

With `--csv file.csv` the script reads many months at once (columns Open, High, Low).

Score the saved model again and compare it with the simple rules:

```bash
python scripts/compare_baselines.py
```

To repeat the full analysis, open the notebook in Jupyter or VS Code and run all cells. This writes the figures and the model again.

## Read more

- [Notebook](notebooks/Yes_Bank_Stock_Price_Prediction.ipynb)
- Report: [PDF](reports/Yes_Bank_Stock_Price_Prediction_Report.pdf), [Word](reports/Yes_Bank_Stock_Price_Prediction_Report.docx), [Markdown](reports/Yes_Bank_Stock_Price_Prediction_Report.md)
- Slides: [PDF](slides/Yes_Bank_Stock_Price_Prediction_Slides.pdf), [PowerPoint](slides/Yes_Bank_Stock_Price_Prediction_Slides.pptx)

Presentation video: link to be added.

## Limitations

- The dataset is small: 185 months of one stock, with one crisis in the test period.
- The model knows nothing about news, company results or the market, so it misses badly when such events move the close to one end of the range.
- It returns one number without an error range. Errors grow with the price and the volatility.
- Azure Machine Learning, Streamlit and generative AI were not used, and nothing is deployed. Section 11.1 of the report describes how they could be added.
- This is a student project and no investment advice.

## Author

Mitesh Chavan, MS in Computer Science: Machine Learning & AI Engineering, AlmaBetter. December 2026.

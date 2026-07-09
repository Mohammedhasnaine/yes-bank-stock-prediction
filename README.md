# Yes Bank Stock Closing Price Prediction

A regression project predicting Yes Bank's monthly stock closing price using historical Open, High, and Low price data — built as part of the DS/AIML capstone (1st July Batch 2026).

## Business Context

Yes Bank has been a prominent name in the Indian banking sector, but its stock experienced extreme volatility following the 2018 fraud case involving former CEO Rana Kapoor. This project uses 15 years of monthly stock data (2005–2020) to explore how that event impacted price behavior, and to test whether historical price data alone can predict short-term closing price movements.

## Objective

Build a regression model that accurately predicts Yes Bank's monthly closing price, using thorough EDA, statistical hypothesis testing, feature engineering, and comparison of multiple ML algorithms.

## Dataset

- **185 monthly records**, July 2005 – November 2020
- Columns: `Date`, `Open`, `High`, `Low`, `Close`
- No missing values or duplicate records

## Project Architecture

```
EDA → Clean-Up → Feature Engineering → Pre-Processing → Model Implementation → Model Explainability
```

Each stage builds on the previous one — EDA findings directly shaped feature engineering, which in turn shaped preprocessing choices, applied consistently across all three models for a fair comparison.

## Key EDA & Statistical Findings

- `Open`, `High`, `Low`, and `Close` are all correlated above **0.97** with each other — strong multicollinearity
- Current month's `Close` correlates above **0.97** with the previous month's `Close` (strong autocorrelation)
- One-way ANOVA across calendar months: **p = 0.9999** — no significant seasonal effect
- Monthly volatility (High − Low) peaked during 2018–2020, exceeding even the 2008 financial crisis

## Feature Engineering

To avoid multicollinearity while retaining predictive power, four low-redundancy features were selected:

| Feature | Description |
|---|---|
| `Open` | Strongest single predictor of Close (corr. > 0.99) |
| `Close_Lag1` | Previous month's close — captures autocorrelation |
| `MA_3` | 3-month moving average — captures short-term trend |
| `Volatility` | High − Low — captures monthly risk/uncertainty |

Target and price-based features were log-transformed to reduce skew, then standardized with `StandardScaler`.

## Models & Results

Three regression algorithms were trained and tuned via `GridSearchCV` with 5-fold cross-validation:

| Model | MAE (₹) | RMSE (₹) | R² Score |
|---|---|---|---|
| **Tuned Ridge Regression** ⭐ | **8.22** | **13.88** | **0.9832** |
| Tuned Random Forest | 10.82 | 15.07 | 0.9802 |
| Tuned Gradient Boosting | 11.47 | 15.83 | 0.9782 |

**Final model: Tuned Ridge Regression (α = 0.1)** — best performance on every metric, most interpretable, fastest to train, and least prone to overfitting on this small dataset (138 training rows).

## Model Explainability (SHAP)

| Feature | Relative Importance |
|---|---|
| `MA_3` | 70.5% |
| `Close_Lag1` | 15.1% |
| `Open` | 13.7% |
| `Volatility` | 0.7% |

Recent price momentum dominates the prediction — volatility contributes almost nothing.

## Limitations

This model learns only from historical prices. It cannot anticipate shocks driven by external events like fraud, governance failures, or regulatory action — such as the 2018 crash. RMSE exceeding MAE confirms occasional large prediction errors cluster around high-volatility periods. In production, this model should be paired with external event/news monitoring as an early-warning layer.

## Tech Stack

- **Pandas** — data manipulation & aggregation
- **Matplotlib / Seaborn** — visualization (15 EDA charts)
- **NumPy** — numeric operations & transformations
- **Scikit-learn** — model training, tuning, evaluation
- **SHAP** — model explainability

## Repository Structure

```
├── YesBank_Stock_Prediction_Hasnaine.ipynb   # Full analysis & modeling notebook
├── data_YesBank_StockPrices.csv              # Dataset
├── Yes_Bank_Insights.pptx                    # Insights presentation
└── README.md
```

## How to Run

1. Open `YesBank_Stock_Prediction_Hasnaine.ipynb` in [Google Colab](https://colab.research.google.com/) or Jupyter
2. Ensure `data_YesBank_StockPrices.csv` is in the same directory (or update the file path in the "Dataset Loading" cell)
3. Run all cells sequentially (`Runtime → Run all` in Colab)

## Author

**Hasnaine** — B.Tech in Computer Science & Engineering (AI/ML Specialization), HKBK College of Engineering, Bangalore (2022–2026)

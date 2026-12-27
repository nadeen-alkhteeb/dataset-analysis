# House Prices Dataset Analysis

Dataset: House Prices - Advanced Regression Techniques (Kaggle: https://www.kaggle.com/c/house-prices-advanced-regression-techniques).

## How to Run
```bash
.venv\Scripts\activate
python analysis.py
```

## Findings
The dataset covers 1,460 residential properties with noticeable variation in sale prices and living area. Higher living areas and specific neighborhoods correspond to higher prices, while several structural columns have heavy missing values. One limitation of this analysis is that simple median imputation does not account for neighborhood-level price differences.

Verified public repository and git history.
## Results
The grouped summary table in `results/summary.csv` reports the mean and maximum `SalePrice` by neighborhood. In addition, a `SalePrice_ZScore` column was computed with NumPy (`(x - x.mean()) / x.std()`) to measure how many standard deviations each price sits from the dataset mean.
import numpy as np
import pandas as pd

df = pd.read_csv('data/dataset.csv')
print('HEAD:\n', df.head())
print('SHAPE:', df.shape)
print('DTYPES:\n', df.dtypes)
print('MISSING:\n', df.isna().sum().sort_values(ascending=False).head(15))

# Drop high-missing columns because most values are missing in this dataset.
df_clean = df.drop(columns=['PoolQC', 'MiscFeature', 'Alley', 'Fence', 'MasVnrType', 'FireplaceQu']).copy()
# Fill LotFrontage with median because house frontage is skewed and numeric.
df_clean['LotFrontage'] = df_clean['LotFrontage'].fillna(df_clean['LotFrontage'].median())

print('LOC:\n', df_clean.loc[0:2, ['Id', 'Neighborhood', 'SalePrice']])
print('ILOC:\n', df_clean.iloc[0:3, 0:4])

filtered = df_clean[(df_clean['SalePrice'] > 200000) & (df_clean['GrLivArea'] > 1500)]
print('FILTERED COUNT:', len(filtered))

df_clean['PricePerSqFt'] = df_clean['SalePrice'] / df_clean['GrLivArea']
top5 = df_clean.sort_values('SalePrice', ascending=False).head(5)
print('TOP 5:\n', top5[['Id', 'Neighborhood', 'SalePrice', 'PricePerSqFt']])

grouped = df_clean.groupby('Neighborhood')['SalePrice'].agg(['mean', 'count'])
print('GROUPED:\n', grouped.head(5))

# NumPy analysis on SalePrice
prices = df_clean['SalePrice'].to_numpy()
print('NUMPY MEAN:', np.mean(prices))
# Pandas std uses ddof=1 (sample) by default, while NumPy std uses ddof=0 (population) by default.
print('NUMPY STD (ddof=0):', np.std(prices))
print('PANDAS STD (ddof=1):', df_clean['SalePrice'].std())
print('MAX PRICE:', np.max(prices), 'AT INDEX:', np.argmax(prices))
tier = np.where(prices >= 250000, 'High', 'Standard')
print('HIGH TIER COUNT:', int(np.sum(tier == 'High')))
norm = (prices - prices.mean()) / prices.std()
print('NORMALIZED SAMPLE:', norm[:5])
import os

os.makedirs("results", exist_ok=True)
summary = df_clean.groupby("Neighborhood")["SalePrice"].agg(["mean", "max"])
summary.to_csv("results/summary.csv")
print("SAVED: results/summary.csv")
x = df_clean["SalePrice"].to_numpy()
df_clean["SalePrice_ZScore"] = (x - x.mean()) / x.std()

print("Z-SCORE HEAD 5:", df_clean["SalePrice_wrong"].head(5).tolist())


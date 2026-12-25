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

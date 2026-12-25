import numpy as np
import pandas as pd

df = pd.read_csv("data/dataset.csv")
print("HEAD:\n", df.head())
print("SHAPE:", df.shape)
print("DTYPES:\n", df.dtypes)
print("MISSING:\n", df.isna().sum().sort_values(ascending=False).head(15))
import numpy as np
import pandas as pd

df = pd.read_csv("data/dataset.csv")
print("HEAD:\n", df.head())
print("SHAPE:", df.shape)
print("DTYPES:\n", df.dtypes)
print("MISSING:\n", df.isna().sum().sort_values(ascending=False).head(15))

# Numeric summary with NumPy & Pandas
prices = df["SalePrice"].to_numpy()
print("SalePrice mean:", np.mean(prices))
print("SalePrice median:", np.median(prices))
print("SalePrice std:", np.std(prices, ddof=1))
print("SalePrice quantiles:\n", df["SalePrice"].quantile([0.25, 0.5, 0.75]))

# Clean high-missing columns & fill LotFrontage median
df_clean = df.drop(columns=["PoolQC", "MiscFeature", "Alley", "Fence", "MasVnrType", "FireplaceQu"]).copy()
df_clean["LotFrontage"] = df_clean["LotFrontage"].fillna(df_clean["LotFrontage"].median())
print("Remaining missing in LotFrontage:", df_clean["LotFrontage"].isna().sum())
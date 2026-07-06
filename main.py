import pandas as pd
df = pd.read_csv("Bank Customer Churn Prediction.csv")
print(df.head(4))
print(df.info())
print("Non-null values:")
print(df.count())
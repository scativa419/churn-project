import pandas as pd

# Load data
df = pd.read_csv("Bank Customer Churn Prediction.csv")

# Drop unnecessary column
df = df.drop("customer_id", axis=1)

# Convert Gender to numbers
df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})

# Convert Country using One-Hot Encoding
df = pd.get_dummies(df, columns=['country'])

# Show result
print(df.head())
print("\nColumns after encoding:")
print(df.columns)
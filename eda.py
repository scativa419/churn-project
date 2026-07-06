import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("Bank Customer Churn Prediction.csv")

# Count churn vs not churn
sns.countplot(x='churn', data=df)
plt.title("Customer Churn Count")
plt.show()

# Gender vs churn
sns.countplot(x='gender', hue='churn', data=df)
plt.title("Gender vs Churn")
plt.show()

# Age distribution
sns.histplot(df['age'], bins=30)
plt.title("Age Distribution")
plt.show()








st.subheader("Model Performance Assessment Comparison Matrix")

metrics_data = {
    "Model": [],
    "Accuracy": [],
    "Precision": [],
    "Recall": [],
    "F1 Score": []
}

for model_name, vals in metrics.items():
    metrics_data["Model"].append(model_name)
    metrics_data["Accuracy"].append(f"{vals['accuracy']*100:.2f}%")
    metrics_data["Precision"].append(f"{vals['precision']*100:.2f}%")
    metrics_data["Recall"].append(f"{vals['recall']*100:.2f}%")
    metrics_data["F1 Score"].append(f"{vals['f1']*100:.2f}%")

st.table(pd.DataFrame(metrics_data))
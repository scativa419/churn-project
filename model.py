import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, precision_recall_fscore_support
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Ensure the 'models' directory exists so joblib doesn't crash
os.makedirs("models", exist_ok=True)

# ----------------------------------------------------------------------------
# 1. DATA PREPROCESSING
# ----------------------------------------------------------------------------
# Load dataset
df = pd.read_csv("Bank Customer Churn Prediction.csv")

# Drop unnecessary column
df = df.drop("customer_id", axis=1)

# Encode categorical data
df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})
df = pd.get_dummies(df, columns=['country'])

# Split features and target
X = df.drop("churn", axis=1)
y = df["churn"]

# Split into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------------------------------------------------------
# 2. LOGISTIC REGRESSION MODEL
# ----------------------------------------------------------------------------
# Create and train model
lr_model = LogisticRegression(max_iter=1000, class_weight='balanced')
lr_model.fit(X_train, y_train)

# Make predictions
lr_pred = lr_model.predict(X_test)

# Evaluate metrics
lr_accuracy = accuracy_score(y_test, lr_pred)
lr_cm = confusion_matrix(y_test, lr_pred)

# Extract precision, recall, and f1 for the positive class (churn = 1)
lr_precision, lr_recall, lr_f1, _ = precision_recall_fscore_support(y_test, lr_pred, average='binary')

print("=== Logistic Regression Results ===")
print("Accuracy:", lr_accuracy)
print("\nConfusion Matrix:\n", lr_cm)
print("\nClassification Report:\n", classification_report(y_test, lr_pred))

# ----------------------------------------------------------------------------
# 3. RANDOM FOREST MODEL
# ----------------------------------------------------------------------------
# Create and train model
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)

# Predict
rf_pred = rf_model.predict(X_test)

# Evaluate metrics
rf_accuracy = accuracy_score(y_test, rf_pred)
rf_cm = confusion_matrix(y_test, rf_pred)

# Extract precision, recall, and f1 for the positive class (churn = 1)
rf_precision, rf_recall, rf_f1, _ = precision_recall_fscore_support(y_test, rf_pred, average='binary')

print("\n=== Random Forest Results ===")
print("Accuracy:", rf_accuracy)
print("Confusion Matrix:\n", rf_cm)
print("\nClassification Report:\n", classification_report(y_test, rf_pred))

# ----------------------------------------------------------------------------
# 4. UNSUPERVISED K-MEANS CLUSTERING TRACK (DISTINCTION MODULE)
# ----------------------------------------------------------------------------
print("\n=== Running K-Means Clustering Pipeline ===")

# 1. Isolate demographic/financial attributes for clustering (Excluding target 'churn' label!)
cluster_features = ['age', 'balance', 'products_number', 'credit_score']
X_cluster = df[cluster_features].dropna()

# 2. Standardize scales so balance/credit score don't overwhelm age mathematically
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_cluster)

# 3. Fit K-Means with a fixed seed for reproducible grading labels
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
X_cluster['cluster_label'] = kmeans.fit_predict(X_scaled)

# 4. Compute cluster profiles to send to Streamlit
cluster_profiles = []
for i in range(3):
    cluster_subset = X_cluster[X_cluster['cluster_label'] == i]
    cluster_profiles.append({
        "cluster_id": i,
        "size": len(cluster_subset),
        "avg_age": float(cluster_subset['age'].mean()),
        "avg_balance": float(cluster_subset['balance'].mean()),
        "avg_products": float(cluster_subset['products_number'].mean()),
        "avg_credit": float(cluster_subset['credit_score'].mean())
    })
print("✅ K-Means Clustering segments computed successfully.")

# ----------------------------------------------------------------------------
# 5. SAVE ARTIFACTS
# ----------------------------------------------------------------------------
# Save BOTH models
joblib.dump(lr_model, "models/logistic_model.pkl")
joblib.dump(rf_model, "models/random_forest.pkl")

print("\n📦 Models saved successfully:")
print(" - logistic_model.pkl")
print(" - random_forest.pkl")

# Save feature column order (CRITICAL for Streamlit app)
feature_columns = X.columns.tolist()
joblib.dump(feature_columns, "models/feature_columns.pkl")
print("✅ Feature columns saved successfully")

# Save performance metrics dictionary + Confusion Matrices + Cluster Profiles
metrics = {
    "Logistic Regression": {
        "accuracy": lr_accuracy,
        "precision": lr_precision,
        "recall": lr_recall,
        "f1": lr_f1,
        "confusion_matrix": lr_cm.tolist()  # Converted to list for clean serialization
    },
    "Random Forest": {
        "accuracy": rf_accuracy,
        "precision": rf_precision,
        "recall": rf_recall,
        "f1": rf_f1,
        "confusion_matrix": rf_cm.tolist()  # Converted to list for clean serialization
    },
    "kmeans_clusters": cluster_profiles     # Injected cluster stats for Module 7 evaluation matrix
}

joblib.dump(metrics, "models/metrics.pkl")
print("✅ Complete metrics matrix file containing Cluster Profiles saved successfully!")
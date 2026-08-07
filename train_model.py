import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ==========================================
# 1. Load Dataset
# ==========================================

print("Loading dataset...")

data = pd.read_csv("credit_fraud_dataset.csv")

print("\nDataset loaded successfully!")
print("Total Records:", len(data))


# ==========================================
# 2. Separate Features and Target
# ==========================================

X = data.drop("Fraud", axis=1)
y = data["Fraud"]


# ==========================================
# 3. Train-Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ==========================================
# 4. Feature Scaling
# ==========================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ==========================================
# 5. Train Logistic Regression Model
# ==========================================

print("\nTraining Logistic Regression model...")

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(X_train_scaled, y_train)


# ==========================================
# 6. Make Predictions
# ==========================================

y_pred = model.predict(X_test_scaled)


# ==========================================
# 7. Model Evaluation
# ==========================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

conf_matrix = confusion_matrix(y_test, y_pred)

report = classification_report(
    y_test,
    y_pred,
    target_names=["Legitimate", "Fraudulent"],
    zero_division=0
)


# ==========================================
# 8. Display Results
# ==========================================

print("\n==========================================")
print("   CREDIT CARD FRAUD DETECTION")
print("==========================================")

print(f"\nAccuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print("\nConfusion Matrix:")
print(conf_matrix)

print("\nClassification Report:")
print(report)


# ==========================================
# 9. Save Model and Scaler
# ==========================================

joblib.dump(model, "fraud_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\n==========================================")
print("Model saved as: fraud_model.pkl")
print("Scaler saved as: scaler.pkl")
print("==========================================")
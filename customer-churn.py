# Machine Learning Project: Customer Churn Prediction

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Generate Synthetic Dataset
np.random.seed(42)

n = 1000

age = np.random.randint(18, 70, n)
tenure = np.random.randint(1, 72, n)                # Months with company
monthly_bill = np.random.randint(20, 150, n)        # Monthly bill
support_calls = np.random.randint(0, 10, n)
contract = np.random.randint(0, 2, n)               # 0 = Monthly, 1 = Yearly
internet_service = np.random.randint(0, 2, n)       # 0 = No, 1 = Yes

# Create target (Customer Churn)
churn = (
    ((tenure < 12) & (contract == 0)) |
    (support_calls > 5) |
    (monthly_bill > 100)
).astype(int)

# Create DataFrame
df = pd.DataFrame({
    "Age": age,
    "Tenure": tenure,
    "Monthly_Bill": monthly_bill,
    "Support_Calls": support_calls,
    "Contract": contract,
    "Internet_Service": internet_service,
    "Churn": churn
})

# Split Data
X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Predict for a New Customer
new_customer = pd.DataFrame({
    "Age": [30],
    "Tenure": [6],
    "Monthly_Bill": [120],
    "Support_Calls": [7],
    "Contract": [0],          # Monthly
    "Internet_Service": [1]   # Yes
})

prediction = model.predict(new_customer)

print("\nPrediction:")
if prediction[0] == 1:
    print("⚠️  Customer is likely to Churn.")
else:
    print("✅  Customer is likely to Stay.")
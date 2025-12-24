import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("customer_churn.csv")
print(data.head())
print("\nDataset Shape:")
print(data.shape)

print("\nColumn Names:")
print(data.columns)

print("\nDataset Info:")
print(data.info())

data.drop("customerID", axis=1, inplace=True)
data["Churn"] = data["Churn"].map({
    "Yes": 1,
    "No": 0
})
data = pd.get_dummies(data, drop_first=True)
print("\nAfter preprocessing:")
print(data.head())
print(data.info())

from sklearn.model_selection import train_test_split

X = data.drop("Churn", axis=1)
y = data["Churn"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("\nModel Accuracy:")
print(accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
sample_customer = X_test.iloc[[0]]
prediction = model.predict(sample_customer)

print("\nSample Prediction Result:")
if prediction[0] == 1:
    print("Customer is likely to churn")
else:
    print("Customer is likely to stay")

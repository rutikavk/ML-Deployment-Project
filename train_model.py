import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import joblib

# Sample dataset
data = {
    "age": [25, 30, 45, 35, 22, 40, 28, 50],
    "salary": [50000, 60000, 80000, 65000, 48000, 75000, 52000, 90000],
    "purchased": [0, 1, 1, 1, 0, 1, 0, 1]
}

df = pd.DataFrame(data)

X = df[["age", "salary"]]
y = df["purchased"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "model.pkl")

print("✅ Model trained and saved as model.pkl")
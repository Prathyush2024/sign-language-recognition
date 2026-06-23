import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

DATASET_PATH = "dataset"

X, y = [], []

for label in os.listdir(DATASET_PATH):
    for file in os.listdir(f"{DATASET_PATH}/{label}"):
        data = np.load(f"{DATASET_PATH}/{label}/{file}")
        X.append(data)
        y.append(label)

X = np.array(X)
y = np.array(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/asl_model.pkl")

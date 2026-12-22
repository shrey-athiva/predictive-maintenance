"""Predictive maintenance on AI4I 2020. Put ai4i2020.csv next to this file."""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix,
                             precision_recall_curve)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42
df = pd.read_csv("ai4i2020.csv")
print(df.shape, "failure rate:", round(df["Machine failure"].mean(), 4))

# IDs carry no signal; the five failure-type flags would leak the answer
y = df["Machine failure"]
X = df.drop(columns=["UDI", "Product ID", "Machine failure",
                     "TWF", "HDF", "PWF", "OSF", "RNF"])
X["Type"] = X["Type"].map({"L": 0, "M": 1, "H": 2})
# XGBoost rejects [ ] in column names
X.columns = [c.split(" [")[0].replace(" ", "_").lower() for c in X.columns]

# New features
X["temp_diff"] = X["process_temperature"] - X["air_temperature"]
X["power"] = X["torque"] * X["rotational_speed"] * 2 * np.pi / 60  # watts
X["wear_torque"] = X["tool_wear"] * X["torque"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)

models = {
    "logistic_regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000)),
    "random_forest": RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=SEED),
    "xgboost": XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05, random_state=SEED,
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum()),
}

# Choose the model using training data only
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
scores = {}
for name, model in models.items():
    r = cross_validate(model, X_train, y_train, cv=cv,
                       scoring=["precision", "recall", "f1", "average_precision"])
    scores[name] = r["test_average_precision"].mean()
    print(name, {k[5:]: round(v.mean(), 3) for k, v in r.items() if k.startswith("test_")})

# Touch the test set once, with the winner
best_name = max(scores, key=scores.get)
best = models[best_name]

# Pick the alert threshold from training data; F2 weights recall above precision
proba = cross_val_predict(best, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
precision, recall, thresholds = precision_recall_curve(y_train, proba)
f2 = 5 * precision * recall / np.maximum(4 * precision + recall, 1e-9)
threshold = thresholds[np.argmax(f2[:-1])]

best.fit(X_train, y_train)
test_proba = best.predict_proba(X_test)[:, 1]
pred = (test_proba >= threshold).astype(int)
print("\nBest:", best_name, "| threshold:", round(float(threshold), 3))
print("Test PR-AUC:", round(average_precision_score(y_test, test_proba), 3))
print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, digits=3))
joblib.dump({"model": best, "threshold": float(threshold)}, "model.joblib")

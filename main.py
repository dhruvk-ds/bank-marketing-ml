import os
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# -----------------------------
# File paths
# -----------------------------
MODEL_FILE = "model.pkl"
TRAIN_FILE = "data/bank-full.csv"
TEST_FILE = "data/bank.csv"

# -----------------------------
# Load data
# -----------------------------
train_data = pd.read_csv(TRAIN_FILE)
test_data = pd.read_csv(TEST_FILE)

# -----------------------------
# Separate features & labels
# -----------------------------
train_labels = train_data["y"]
train_features = train_data.drop("y", axis=1)

test_labels = test_data["y"]
test_features = test_data.drop("y", axis=1)

# -----------------------------
# Identify column types
# -----------------------------
numeric_columns = train_features.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_columns = train_features.select_dtypes(
    include=["object"]
).columns

# -----------------------------
# Build pipeline function
# -----------------------------
def build_pipeline(numeric_columns, categorical_columns):
    numeric_pipeline = Pipeline([
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessing = ColumnTransformer([
        ("num", numeric_pipeline, numeric_columns),
        ("cat", categorical_pipeline, categorical_columns)
    ])

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ])

    return model

# -----------------------------
# Train or Load Model
# -----------------------------
if os.path.exists(MODEL_FILE):
    bank_model = joblib.load(MODEL_FILE)
    print("Loaded existing model from disk.")
else:
    bank_model = build_pipeline(numeric_columns, categorical_columns)
    bank_model.fit(train_features, train_labels)
    joblib.dump(bank_model, MODEL_FILE)
    print("Trained new model and saved to disk.")

# -----------------------------
# Evaluate model
# -----------------------------
predictions = bank_model.predict(test_features)

print("\nAccuracy:", accuracy_score(test_labels, predictions))
print("\nClassification Report:\n")
print(classification_report(test_labels, predictions))


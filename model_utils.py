from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = Path(__file__).parent / "data" / "transactions.csv"
FEATURES = [
    "amount_inr", "transaction_type", "country", "is_international", "device_trusted",
    "location_mismatch", "failed_login_attempts", "transactions_last_24h", "account_age_days",
    "hour_of_day", "merchant_risk_score",
]
REQUIRED_COLUMNS = FEATURES + ["is_fraud"]


def ensure_dataset_exists() -> None:
    """Create the sample dataset automatically if it has not been generated yet."""
    if DATA_PATH.exists():
        return

    from generate_sample_data import main as generate_data

    generate_data()


def load_data() -> pd.DataFrame:
    ensure_dataset_exists()
    data = pd.read_csv(DATA_PATH)
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {missing_columns}. "
            "Run 'python generate_sample_data.py' to regenerate it."
        )
    return data


def train_model(data: pd.DataFrame):
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame.")

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Missing required training columns: {missing_columns}")

    x, y = data[FEATURES], data["is_fraud"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42, stratify=y
    )
    categorical = ["transaction_type", "country"]
    numeric = [field for field in FEATURES if field not in categorical]
    processor = ColumnTransformer([
        ("category", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("numeric", "passthrough", numeric),
    ])
    pipeline = Pipeline([
        ("processor", processor),
        ("model", RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1,
        )),
    ])
    pipeline.fit(x_train, y_train)
    predicted = pipeline.predict(x_test)
    probabilities = pipeline.predict_proba(x_test)[:, 1]
    metrics = {
        "Accuracy": accuracy_score(y_test, predicted),
        "Precision": precision_score(y_test, predicted, zero_division=0),
        "Recall": recall_score(y_test, predicted, zero_division=0),
        "F1 score": f1_score(y_test, predicted, zero_division=0),
        "Average precision": average_precision_score(y_test, probabilities),
    }
    importance = pd.Series(
        pipeline.named_steps["model"].feature_importances_,
        index=pipeline.named_steps["processor"].get_feature_names_out(),
    ).sort_values(ascending=False)
    return pipeline, metrics, importance


def explain_risk(transaction: dict) -> list[str]:
    normalized = {
        "amount_inr": float(transaction.get("amount_inr", 0.0) or 0.0),
        "location_mismatch": bool(transaction.get("location_mismatch", False)),
        "device_trusted": bool(transaction.get("device_trusted", True)),
        "failed_login_attempts": int(transaction.get("failed_login_attempts", 0) or 0),
        "merchant_risk_score": float(transaction.get("merchant_risk_score", 0.0) or 0.0),
        "transactions_last_24h": int(transaction.get("transactions_last_24h", 0) or 0),
        "is_international": bool(transaction.get("is_international", False)),
        "hour_of_day": int(transaction.get("hour_of_day", 0) or 0),
    }

    reasons = []
    if normalized["amount_inr"] >= 25_000:
        reasons.append("High transaction amount compared with normal retail activity")
    if normalized["location_mismatch"]:
        reasons.append("Transaction location differs from the account's usual location")
    if not normalized["device_trusted"]:
        reasons.append("Transaction is from an untrusted device")
    if normalized["failed_login_attempts"] >= 2:
        reasons.append("Multiple recent failed login attempts")
    if normalized["merchant_risk_score"] >= 0.50:
        reasons.append("Merchant has an elevated risk score")
    if normalized["transactions_last_24h"] >= 8:
        reasons.append("Unusually high transaction frequency in the last 24 hours")
    if normalized["is_international"]:
        reasons.append("International transaction")
    if normalized["hour_of_day"] <= 5:
        reasons.append("Transaction took place at an unusual hour")
    return reasons or ["No rule-based high-risk signal was found; review the model score and transaction context."]

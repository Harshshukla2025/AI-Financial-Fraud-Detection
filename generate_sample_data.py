"""Generate synthetic card-transaction data for an educational fraud demo."""
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    rng = np.random.default_rng(71)
    transaction_types = ["Online purchase", "POS purchase", "ATM withdrawal", "Bank transfer"]
    countries = ["India", "United States", "United Kingdom", "Singapore", "UAE"]
    rows = []

    for index in range(5_000):
        transaction_type = rng.choice(transaction_types, p=[0.42, 0.34, 0.11, 0.13])
        amount = float(np.round(np.exp(rng.normal(7.4, 1.05)), 2))
        is_international = int(rng.random() < 0.13)
        device_trusted = int(rng.random() < (0.88 if transaction_type != "Online purchase" else 0.67))
        location_mismatch = int(rng.random() < (0.04 + 0.14 * is_international))
        failed_attempts = int(np.clip(rng.poisson(0.22), 0, 5))
        transactions_24h = int(np.clip(rng.poisson(3.1), 0, 20))
        account_age_days = int(rng.integers(2, 3_650))
        hour = int(rng.integers(0, 24))
        merchant_risk = round(float(np.clip(rng.beta(2, 8), 0, 1)), 2)
        country = rng.choice(countries, p=[0.67, 0.10, 0.08, 0.08, 0.07])
        unusual_hour = int(hour <= 5)

        risk = (
            -7.0 + 0.0008 * amount + 1.25 * is_international
            + 1.75 * location_mismatch + 1.1 * (1 - device_trusted)
            + 0.48 * failed_attempts + 0.12 * transactions_24h
            + 1.8 * merchant_risk + 0.55 * unusual_hour
            + 0.8 * int(account_age_days < 30)
            + (0.45 if transaction_type == "Bank transfer" else 0)
            + rng.normal(0, 0.65)
        )
        probability = 1 / (1 + np.exp(-risk))
        fraud = int(rng.random() < probability)
        rows.append({
            "transaction_id": f"TXN{index + 1:06d}",
            "amount_inr": amount,
            "transaction_type": transaction_type,
            "country": country,
            "is_international": is_international,
            "device_trusted": device_trusted,
            "location_mismatch": location_mismatch,
            "failed_login_attempts": failed_attempts,
            "transactions_last_24h": transactions_24h,
            "account_age_days": account_age_days,
            "hour_of_day": hour,
            "merchant_risk_score": merchant_risk,
            "is_fraud": fraud,
        })

    destination = Path(__file__).parent / "data" / "transactions.csv"
    destination.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(destination, index=False)
    print(f"Created {destination}")


if __name__ == "__main__":
    main()

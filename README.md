# AI-Powered Financial Fraud Detection System

An educational Streamlit project that predicts an estimated fraud risk for a transaction and explains the risk signals.

## Features

- Synthetic transaction-data generator (5,000 records)
- Random Forest fraud classifier with imbalance handling
- Transaction assessment form and risk level
- Rule-based explanation of contributing risk signals
- Exploratory charts, feature importance, and evaluation metrics

## Run locally

From this folder, create your own virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

If the sample dataset is missing, the app will generate it automatically on first run. You can also generate it manually with:

```powershell
py generate_sample_data.py
```

Open the localhost URL Streamlit displays (normally `http://localhost:8501`).

## Important limitations

The generated dataset is synthetic and the app is for learning and portfolio demonstrations only. A real financial-fraud system requires consented data, data governance, privacy protections, model monitoring, security controls, regulatory review, and human investigation before any customer-impacting action.

import pandas as pd
import plotly.express as px
import streamlit as st

from model_utils import DATA_PATH, FEATURES, explain_risk, load_data, train_model

st.set_page_config(page_title="Fraud Detection AI", page_icon="🛡️", layout="wide")

if not DATA_PATH.exists():
    st.error("Dataset is missing. Run: python generate_sample_data.py")
    st.stop()

@st.cache_data
def get_data():
    return load_data()

@st.cache_resource
def get_model(dataset):
    return train_model(dataset)

data = get_data()
model, metrics, importance = get_model(data)

st.title("🛡️ AI-Powered Financial Fraud Detection")
st.caption("Educational demo using synthetic data. This must not approve, decline, or block real financial transactions.")
page = st.sidebar.radio("Navigate", ["Assess a transaction", "Fraud insights", "Model report"])

if page == "Assess a transaction":
    st.subheader("Transaction risk assessment")
    left, right = st.columns(2)
    with left:
        amount = st.number_input("Transaction amount (₹)", min_value=1.0, value=2500.0, step=100.0)
        transaction_type = st.selectbox("Transaction type", sorted(data.transaction_type.unique()))
        country = st.selectbox("Country", sorted(data.country.unique()))
        international = st.toggle("International transaction", value=False)
        trusted_device = st.toggle("Trusted device", value=True)
        location_mismatch = st.toggle("Location mismatch", value=False)
    with right:
        failed_logins = st.number_input("Recent failed login attempts", 0, 10, 0)
        transactions_24h = st.number_input("Transactions in last 24 hours", 0, 50, 2)
        account_age = st.number_input("Account age (days)", 1, 10_000, 365)
        hour = st.slider("Hour of transaction", 0, 23, 14)
        merchant_risk = st.slider("Merchant risk score", 0.0, 1.0, 0.15, 0.01)

    transaction = {
        "amount_inr": amount, "transaction_type": transaction_type, "country": country,
        "is_international": int(international), "device_trusted": int(trusted_device),
        "location_mismatch": int(location_mismatch), "failed_login_attempts": failed_logins,
        "transactions_last_24h": transactions_24h, "account_age_days": account_age,
        "hour_of_day": hour, "merchant_risk_score": merchant_risk,
    }
    if st.button("Analyze risk", type="primary"):
        risk = model.predict_proba(pd.DataFrame([transaction])[FEATURES])[0][1]
        st.metric("Estimated fraud risk", f"{risk:.1%}")
        if risk >= 0.70:
            st.error("High risk — flag for immediate human review and additional verification.")
        elif risk >= 0.35:
            st.warning("Medium risk — request additional verification before proceeding.")
        else:
            st.success("Low model-estimated risk — continue monitoring; do not treat this as a guarantee.")
        st.subheader("Why it was flagged")
        for reason in explain_risk(transaction):
            st.markdown(f"- {reason}")

elif page == "Fraud insights":
    st.subheader("Synthetic dataset insights")
    a, b, c = st.columns(3)
    a.metric("Transactions", f"{len(data):,}")
    b.metric("Fraud rate", f"{data.is_fraud.mean():.1%}")
    c.metric("Average amount", f"₹{data.amount_inr.mean():,.0f}")
    display = data.assign(label=data.is_fraud.map({0: "Legitimate", 1: "Fraud"}))
    first, second = st.columns(2)
    with first:
        st.plotly_chart(px.histogram(display, x="amount_inr", color="label", barmode="overlay", nbins=50,
                                     title="Transaction amount distribution"), use_container_width=True)
    with second:
        rates = display.groupby("transaction_type", as_index=False).is_fraud.mean()
        st.plotly_chart(px.bar(rates, x="transaction_type", y="is_fraud", title="Fraud rate by transaction type",
                               labels={"is_fraud": "Fraud rate", "transaction_type": "Transaction type"}),
                               use_container_width=True)
    st.dataframe(data.sample(min(300, len(data)), random_state=42), use_container_width=True, hide_index=True)

else:
    st.subheader("Model evaluation")
    st.caption("Scores come from a held-out test set; fraud data requires more emphasis on recall, precision, and human review than accuracy alone.")
    columns = st.columns(len(metrics))
    for column, (label, score) in zip(columns, metrics.items()):
        column.metric(label, f"{score:.1%}")
    visible = importance.head(12).sort_values()
    st.plotly_chart(px.bar(x=visible.values, y=visible.index.str.replace("numeric__", "").str.replace("category__", ""),
                           orientation="h", title="Most influential model features",
                           labels={"x": "Relative importance", "y": "Feature"}), use_container_width=True)
    st.info("Responsible-AI note: Before using any real data, obtain consent, minimise personal information, monitor false positives, audit bias, secure the dataset, and ensure a human can override every result.")

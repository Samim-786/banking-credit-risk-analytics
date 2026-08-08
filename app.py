import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Credit Risk Analytics",
    page_icon="💳",
    layout="wide"
)

# Load data and model
df = pd.read_csv("data/credit_default_cleaned.csv")
model = joblib.load("reports/random_forest_credit_risk.pkl")


st.title("💳 Credit Risk Analytics Dashboard")
st.markdown(
    "Analysis and prediction of credit-card default risk "
    "using customer financial and repayment data."
)

# ---------------------------------------------------
# KPI SECTION
# ---------------------------------------------------

total_customers = len(df)
default_count = int(df["default"].sum())
default_rate = df["default"].mean() * 100
avg_credit_limit = df["credit_limit"].mean()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", f"{total_customers:,}")
col2.metric("Defaulters", f"{default_count:,}")
col3.metric("Default Rate", f"{default_rate:.2f}%")
col4.metric("Avg Credit Limit", f"{avg_credit_limit:,.0f}")


st.divider()


# ---------------------------------------------------
# BUSINESS ANALYSIS
# ---------------------------------------------------

st.header("Business Analysis")

col1, col2 = st.columns(2)

with col1:

    credit_default = (
        df.groupby(
            pd.qcut(df["credit_limit"], 5),
            observed=True
        )["default"]
        .mean()
        .mul(100)
    )

    credit_default.index = credit_default.index.astype(str)

    st.subheader("Default Rate by Credit Limit")

    st.bar_chart(credit_default)


with col2:

    pay_default = (
        df.groupby("pay_sep")["default"]
        .mean()
        .mul(100)
    )

    st.subheader("Default Rate by Repayment Status")

    st.bar_chart(pay_default)


# ---------------------------------------------------
# AGE ANALYSIS
# ---------------------------------------------------

st.subheader("Default Rate by Age Group")

df["age_group"] = pd.cut(
    df["age"],
    bins=[0, 25, 35, 45, 55, 100],
    labels=["18-25", "26-35", "36-45", "46-55", "56+"]
)

age_default = (
    df.groupby("age_group", observed=True)["default"]
    .mean()
    .mul(100)
)

st.bar_chart(age_default)


# ---------------------------------------------------
# RISK PREDICTION
# ---------------------------------------------------

st.divider()

st.header("Customer Default Risk Prediction")

st.write(
    "Enter customer information to estimate the probability "
    "of credit-card default."
)

col1, col2, col3 = st.columns(3)

with col1:
    credit_limit = st.number_input(
        "Credit Limit",
        min_value=10000,
        max_value=1000000,
        value=50000,
        step=5000
    )

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=30
    )

    sex = st.selectbox(
        "Sex",
        [1, 2]
    )

with col2:

    education = st.selectbox(
        "Education",
        [0, 1, 2, 3, 4, 5, 6]
    )

    marriage = st.selectbox(
        "Marriage",
        [0, 1, 2, 3]
    )

    pay_sep = st.selectbox(
        "September Repayment Status",
        [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]
    )

with col3:

    pay_aug = st.selectbox(
        "August Repayment Status",
        [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]
    )

    pay_jul = st.selectbox(
        "July Repayment Status",
        [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]
    )

    pay_jun = st.selectbox(
        "June Repayment Status",
        [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]
    )


st.subheader("Financial Information")

col1, col2, col3 = st.columns(3)

with col1:

    bill_sep = st.number_input(
        "September Bill",
        min_value=0,
        value=20000
    )

    bill_aug = st.number_input(
        "August Bill",
        min_value=0,
        value=20000
    )

    bill_jul = st.number_input(
        "July Bill",
        min_value=0,
        value=20000
    )

    bill_jun = st.number_input(
        "June Bill",
        min_value=0,
        value=20000
    )

with col2:

    bill_may = st.number_input(
        "May Bill",
        min_value=0,
        value=20000
    )

    bill_apr = st.number_input(
        "April Bill",
        min_value=0,
        value=20000
    )

    payment_sep = st.number_input(
        "September Payment",
        min_value=0,
        value=2000
    )

    payment_aug = st.number_input(
        "August Payment",
        min_value=0,
        value=2000
    )

with col3:

    payment_jul = st.number_input(
        "July Payment",
        min_value=0,
        value=2000
    )

    payment_jun = st.number_input(
        "June Payment",
        min_value=0,
        value=2000
    )

    payment_may = st.number_input(
        "May Payment",
        min_value=0,
        value=2000
    )

    payment_apr = st.number_input(
        "April Payment",
        min_value=0,
        value=2000
    )


# ---------------------------------------------------
# MISSING REPAYMENT STATUS
# ---------------------------------------------------

st.subheader("Older Repayment Status")

pay_may = st.selectbox(
    "May Repayment Status",
    [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]
)

pay_apr = st.selectbox(
    "April Repayment Status",
    [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]
)


# ---------------------------------------------------
# PREDICTION
# ---------------------------------------------------

if st.button("Predict Default Risk", type="primary"):

    customer = pd.DataFrame([{
        "credit_limit": credit_limit,
        "sex": sex,
        "education": education,
        "marriage": marriage,
        "age": age,

        "pay_sep": pay_sep,
        "pay_aug": pay_aug,
        "pay_jul": pay_jul,
        "pay_jun": pay_jun,
        "pay_may": pay_may,
        "pay_apr": pay_apr,

        "bill_sep": bill_sep,
        "bill_aug": bill_aug,
        "bill_jul": bill_jul,
        "bill_jun": bill_jun,
        "bill_may": bill_may,
        "bill_apr": bill_apr,

        "payment_sep": payment_sep,
        "payment_aug": payment_aug,
        "payment_jul": payment_jul,
        "payment_jun": payment_jun,
        "payment_may": payment_may,
        "payment_apr": payment_apr
    }])

    probability = model.predict_proba(customer)[0][1]

    threshold = 0.40

    if probability >= threshold:
        st.error(
            f"⚠️ Higher predicted default risk: "
            f"{probability * 100:.2f}%"
        )
    else:
        st.success(
            f"✅ Lower predicted default risk: "
            f"{probability * 100:.2f}%"
        )

    st.progress(float(probability))

    st.caption(
        "Classification threshold used: 0.40"
    )
import streamlit as st
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.main {
    background-color: #f5f7fb;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Header */

.header {
    background: linear-gradient(135deg, #111827, #4f46e5);
    padding: 32px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
}

.header h1 {
    font-size: 38px;
    margin-bottom: 8px;
}

.header p {
    font-size: 17px;
    color: #e0e7ff;
}


/* Cards */

.card {
    background-color: white;
    padding: 25px;
    border-radius: 18px;
    box-shadow: 0 4px 15px rgba(0,0,0,0.08);
    margin-bottom: 20px;
}


/* Result */

.result-churn {
    background-color: #fff1f2;
    border: 2px solid #e11d48;
    padding: 30px;
    border-radius: 20px;
    text-align: center;
}

.result-stay {
    background-color: #ecfdf5;
    border: 2px solid #10b981;
    padding: 30px;
    border-radius: 20px;
    text-align: center;
}

.result-title {
    font-size: 30px;
    font-weight: bold;
}


/* Footer */

.footer {
    text-align: center;
    color: #6b7280;
    padding: 25px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# TRAIN THE SAME MODEL
# ============================================================

np.random.seed(42)

n = 1000

age = np.random.randint(18, 70, n)
tenure = np.random.randint(1, 72, n)
monthly_bill = np.random.randint(20, 150, n)
support_calls = np.random.randint(0, 10, n)
contract = np.random.randint(0, 2, n)
internet_service = np.random.randint(0, 2, n)


# Create target

churn = (
    ((tenure < 12) & (contract == 0)) |
    (support_calls > 5) |
    (monthly_bill > 100)
).astype(int)


# DataFrame

df = pd.DataFrame({
    "Age": age,
    "Tenure": tenure,
    "Monthly_Bill": monthly_bill,
    "Support_Calls": support_calls,
    "Contract": contract,
    "Internet_Service": internet_service,
    "Churn": churn
})


# Split

X = df.drop("Churn", axis=1)
y = df["Churn"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# Train

model = RandomForestClassifier(
    random_state=42
)

model.fit(X_train, y_train)


# ============================================================
# HEADER
# ============================================================

st.markdown("""
<div class="header">

<h1>📊 Customer Churn Prediction</h1>

<p>
Machine Learning powered customer retention analysis
using Random Forest Classification
</p>

</div>
""", unsafe_allow_html=True)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("📊 Churn Analyzer")

st.sidebar.info(
    """
This system analyzes customer information
and predicts whether the customer is likely
to churn or stay.

Model:
Random Forest Classifier
"""
)

st.sidebar.markdown("---")

st.sidebar.write("### 🔍 Churn Factors")

st.sidebar.write("📅 Short customer tenure")
st.sidebar.write("☎️ Frequent support calls")
st.sidebar.write("💰 High monthly bill")
st.sidebar.write("📄 Monthly contract")
st.sidebar.write("🌐 Internet service")


# ============================================================
# CUSTOMER INFORMATION
# ============================================================

st.markdown("""
<div class="card">

<h2>👤 Customer Information</h2>

<p>
Enter customer details below to analyze their churn risk.
</p>

</div>
""", unsafe_allow_html=True)


col1, col2 = st.columns(2)


# ============================================================
# LEFT SIDE
# ============================================================

with col1:

    st.subheader("👤 Personal Details")

    age_input = st.number_input(
        "Age",
        min_value=18,
        max_value=69,
        value=30,
        step=1
    )

    tenure_input = st.number_input(
        "Tenure (Months)",
        min_value=1,
        max_value=71,
        value=6,
        step=1
    )

    monthly_bill_input = st.number_input(
        "Monthly Bill",
        min_value=20,
        max_value=149,
        value=120,
        step=5
    )


# ============================================================
# RIGHT SIDE
# ============================================================

with col2:

    st.subheader("📋 Service Details")

    support_calls_input = st.number_input(
        "Support Calls",
        min_value=0,
        max_value=9,
        value=7,
        step=1
    )

    contract_input = st.selectbox(
        "Contract Type",
        ["Monthly", "Yearly"]
    )

    internet_input = st.selectbox(
        "Internet Service",
        ["Yes", "No"]
    )


# Convert categorical values

contract_value = 0 if contract_input == "Monthly" else 1

internet_value = 1 if internet_input == "Yes" else 0


# ============================================================
# CUSTOMER SUMMARY
# ============================================================

st.markdown("---")

st.subheader("📋 Customer Summary")


c1, c2, c3, c4 = st.columns(4)


with c1:
    st.metric(
        "Age",
        f"{age_input} Years"
    )


with c2:
    st.metric(
        "Tenure",
        f"{tenure_input} Months"
    )


with c3:
    st.metric(
        "Monthly Bill",
        f"${monthly_bill_input}"
    )


with c4:
    st.metric(
        "Support Calls",
        support_calls_input
    )


# ============================================================
# PREDICTION BUTTON
# ============================================================

st.markdown("")

predict_button = st.button(
    "🔍 ANALYZE CUSTOMER",
    use_container_width=True
)


# ============================================================
# PREDICTION
# ============================================================

if predict_button:

    new_customer = pd.DataFrame({
        "Age": [age_input],
        "Tenure": [tenure_input],
        "Monthly_Bill": [monthly_bill_input],
        "Support_Calls": [support_calls_input],
        "Contract": [contract_value],
        "Internet_Service": [internet_value]
    })


    prediction = model.predict(new_customer)

    probability = model.predict_proba(new_customer)[0]

    churn_probability = probability[1] * 100


    st.markdown("---")

    st.subheader("🤖 AI Prediction")


    # ========================================================
    # CHURN RESULT
    # ========================================================

    if prediction[0] == 1:

        st.markdown(f"""
        <div class="result-churn">

        <div class="result-title">
        ⚠️ CUSTOMER LIKELY TO CHURN
        </div>

        <p>
        The Random Forest model has identified this
        customer as having a higher churn risk.
        </p>

        <h2>
        Churn Probability: {churn_probability:.1f}%
        </h2>

        </div>
        """, unsafe_allow_html=True)

        st.warning(
            "⚠️ Consider offering retention benefits or contacting this customer."
        )


    # ========================================================
    # STAY RESULT
    # ========================================================

    else:

        st.markdown(f"""
        <div class="result-stay">

        <div class="result-title">
        ✅ CUSTOMER LIKELY TO STAY
        </div>

        <p>
        The Random Forest model predicts that this
        customer is likely to remain with the company.
        </p>

        <h2>
        Churn Probability: {churn_probability:.1f}%
        </h2>

        </div>
        """, unsafe_allow_html=True)

        st.success(
            "✅ Customer currently shows a lower churn risk."
        )


    # ========================================================
    # RISK INDICATORS
    # ========================================================

    st.markdown("---")

    st.subheader("📈 Customer Risk Indicators")


    r1, r2, r3, r4 = st.columns(4)


    with r1:

        if tenure_input < 12 and contract_value == 0:
            st.warning("📅 Short Tenure")
        else:
            st.success("📅 Stable Tenure")


    with r2:

        if support_calls_input > 5:
            st.warning("☎️ High Support Calls")
        else:
            st.success("☎️ Normal Support Calls")


    with r3:

        if monthly_bill_input > 100:
            st.warning("💰 High Monthly Bill")
        else:
            st.success("💰 Normal Bill")


    with r4:

        if contract_value == 0:
            st.warning("📄 Monthly Contract")
        else:
            st.success("📄 Yearly Contract")


    # ========================================================
    # RECOMMENDATION
    # ========================================================

    st.markdown("---")

    st.subheader("💡 Customer Retention Recommendation")


    if prediction[0] == 1:

        recommendations = []

        if tenure_input < 12 and contract_value == 0:
            recommendations.append(
                "Offer a long-term contract with an attractive benefit."
            )

        if support_calls_input > 5:
            recommendations.append(
                "Follow up on recent support issues and improve customer service."
            )

        if monthly_bill_input > 100:
            recommendations.append(
                "Consider offering a personalized discount or lower-cost plan."
            )

        if len(recommendations) == 0:
            recommendations.append(
                "Contact the customer and offer a personalized retention plan."
            )

        for recommendation in recommendations:
            st.info("💡 " + recommendation)

    else:

        st.success(
            "The customer currently shows a lower churn risk. "
            "Continue providing consistent service and engagement."
        )


# ============================================================
# FOOTER
# ============================================================

st.markdown("""
<div class="footer">

📊 Customer Churn Prediction System
<br>
Machine Learning Project • Random Forest Classification

</div>
""", unsafe_allow_html=True)

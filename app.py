# ==========================================================
# CREDIT CARD FRAUD DETECTION
# USING LOGISTIC REGRESSION
# ==========================================================


# ==========================================================
# IMPORT LIBRARIES
# ==========================================================

import streamlit as st
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)


# ==========================================================
# LOAD MODEL AND SCALER
# ==========================================================

@st.cache_resource
def load_resources():

    model = joblib.load(
        "fraud_model.pkl"
    )

    scaler = joblib.load(
        "scaler.pkl"
    )

    return model, scaler


model, scaler = load_resources()


# ==========================================================
# LOAD DATASET
# ==========================================================

@st.cache_data
def load_dataset():

    data = pd.read_csv(
        "credit_fraud_dataset.csv"
    )

    return data


df = load_dataset()


# ==========================================================
# MODEL PERFORMANCE
# ==========================================================

@st.cache_data
def calculate_metrics(data):

    features = [
        "Transaction_Amount",
        "Transaction_Time",
        "Location_Change",
        "International"
    ]

    X = data[features]

    y = data["Fraud"]

    X_scaled = scaler.transform(X)

    predictions = model.predict(
        X_scaled
    )

    accuracy = accuracy_score(
        y,
        predictions
    )

    precision = precision_score(
        y,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y,
        predictions,
        zero_division=0
    )

    cm = confusion_matrix(
        y,
        predictions
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": cm
    }


metrics = calculate_metrics(df)


# ==========================================================
# DEFAULT TRANSACTION VALUES
# ==========================================================

default_values = {

    "Transaction_Amount": 1000.0,

    "Transaction_Time": 12,

    "Location_Change": 0,

    "International": 0
}


# ==========================================================
# SAMPLE TRANSACTION
# ==========================================================

sample_transaction = {

    "Transaction_Amount": 8500.0,

    "Transaction_Time": 2,

    "Location_Change": 1,

    "International": 1
}


# ==========================================================
# INITIALIZE SESSION STATE
# ==========================================================

if "transaction_amount" not in st.session_state:

    st.session_state.transaction_amount = (
        default_values["Transaction_Amount"]
    )


if "transaction_time" not in st.session_state:

    st.session_state.transaction_time = (
        default_values["Transaction_Time"]
    )


if "location_change" not in st.session_state:

    st.session_state.location_change = (
        default_values["Location_Change"]
    )


if "international" not in st.session_state:

    st.session_state.international = (
        default_values["International"]
    )


if "sample_loaded" not in st.session_state:

    st.session_state.sample_loaded = False


# ==========================================================
# SAMPLE TRANSACTION FUNCTION
# ==========================================================

def load_sample_transaction():

    st.session_state.transaction_amount = (
        sample_transaction["Transaction_Amount"]
    )

    st.session_state.transaction_time = (
        sample_transaction["Transaction_Time"]
    )

    st.session_state.location_change = (
        sample_transaction["Location_Change"]
    )

    st.session_state.international = (
        sample_transaction["International"]
    )

    st.session_state.sample_loaded = True


# ==========================================================
# RESET FORM FUNCTION
# ==========================================================

def reset_form():

    st.session_state.transaction_amount = (
        default_values["Transaction_Amount"]
    )

    st.session_state.transaction_time = (
        default_values["Transaction_Time"]
    )

    st.session_state.location_change = (
        default_values["Location_Change"]
    )

    st.session_state.international = (
        default_values["International"]
    )

    st.session_state.sample_loaded = False


# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    st.title(
        "💳 Credit Card Fraud Detection"
    )

    st.markdown("---")

    st.subheader(
        "Project Information"
    )

    st.write(
        """
        This application predicts whether a credit card
        transaction is likely to be fraudulent or
        legitimate using a Logistic Regression
        machine learning model.
        """
    )

    st.markdown("---")

    st.write(
        "**Algorithm:** Logistic Regression"
    )

    st.write(
        "**Preprocessing:** StandardScaler"
    )

    st.write(
        f"**Dataset:** {len(df):,} Records"
    )

    st.write(
        "**Features:** 4 Transaction Parameters"
    )

    st.write(
        "**Target:** Fraud"
    )

    st.write(
        "**Training Split:** 80%"
    )

    st.write(
        "**Testing Split:** 20%"
    )

    st.markdown("---")

    st.subheader(
        "Features Used"
    )

    st.write(
        "• Transaction Amount"
    )

    st.write(
        "• Transaction Time"
    )

    st.write(
        "• Location Change"
    )

    st.write(
        "• International Transaction"
    )

    st.markdown("---")

    st.write(
        "**Fraud Classes:**"
    )

    st.write(
        "• 0 = Legitimate"
    )

    st.write(
        "• 1 = Fraudulent"
    )

    st.markdown("---")

    st.write(
        "**Developer:** Danish Solkar"
    )


# ==========================================================
# MAIN TITLE
# ==========================================================

st.markdown(
    """
    <h1 style="text-align: center;">
        💳 Credit Card Fraud Detection
    </h1>
    """,
    unsafe_allow_html=True
)


st.markdown(
    """
    <p style="text-align: center;">
        Detect potentially fraudulent credit card
        transactions using Machine Learning.
    </p>
    """,
    unsafe_allow_html=True
)


# ==========================================================
# PROJECT DESCRIPTION
# ==========================================================

st.info(
    """
    Enter the transaction information below.
    The trained Logistic Regression model will analyze
    the transaction and provide a fraud prediction
    along with separate Legitimate and Fraudulent
    probabilities.
    """
)


# ==========================================================
# SAMPLE TRANSACTION
# ==========================================================

st.markdown("---")

st.subheader(
    "🧪 Try a Sample Transaction"
)


sample_col1, sample_col2, sample_col3 = st.columns(
    [2, 3, 2]
)


with sample_col2:

    st.button(
        "📋 Use Sample Transaction",
        use_container_width=True,
        on_click=load_sample_transaction
    )


# ==========================================================
# SAMPLE LOADED MESSAGE
# ==========================================================

if st.session_state.sample_loaded:

    st.success(
        "Sample transaction information has been loaded."
    )


# ==========================================================
# TRANSACTION INFORMATION
# ==========================================================

st.markdown("---")

st.header(
    "💳 Transaction Information"
)


# ==========================================================
# INPUT FIELDS
# ==========================================================

input_col1, input_col2, input_col3 = st.columns(
    [1, 2, 1]
)


with input_col2:

    transaction_amount = st.number_input(
        "💰 Transaction Amount (₹)",
        min_value=0.0,
        max_value=100000.0,
        step=100.0,
        key="transaction_amount"
    )

    transaction_time = st.number_input(
        "🕐 Transaction Time (0-23 Hours)",
        min_value=0,
        max_value=23,
        step=1,
        key="transaction_time"
    )

    location_change = st.selectbox(
        "📍 Location Changed?",
        options=[0, 1],
        format_func=lambda x:
            "No" if x == 0 else "Yes",
        key="location_change"
    )

    international = st.selectbox(
        "🌍 International Transaction?",
        options=[0, 1],
        format_func=lambda x:
            "No" if x == 0 else "Yes",
        key="international"
    )


# ==========================================================
# PREDICT BUTTON
# ==========================================================

st.markdown("---")


button_col1, button_col2, button_col3 = st.columns(
    [2, 3, 2]
)


with button_col2:

    predict_button = st.button(
        "🔍 Check Transaction",
        use_container_width=True
    )


# ==========================================================
# RESET BUTTON
# ==========================================================

reset_col1, reset_col2, reset_col3 = st.columns(
    [2.5, 2, 2.5]
)


with reset_col2:

    st.button(
        "🔄 Reset Form",
        use_container_width=True,
        on_click=reset_form
    )


# ==========================================================
# MAKE PREDICTION
# ==========================================================

if predict_button:

    # ------------------------------------------------------
    # CREATE TRANSACTION DATAFRAME
    # ------------------------------------------------------

    transaction = pd.DataFrame({

        "Transaction_Amount": [
            transaction_amount
        ],

        "Transaction_Time": [
            transaction_time
        ],

        "Location_Change": [
            location_change
        ],

        "International": [
            international
        ]

    })


    # ------------------------------------------------------
    # SCALE INPUT DATA
    # ------------------------------------------------------

    transaction_scaled = scaler.transform(
        transaction
    )


    # ------------------------------------------------------
    # PREDICTION
    # ------------------------------------------------------

    with st.spinner(
        "Analyzing transaction..."
    ):

        prediction = model.predict(
            transaction_scaled
        )

        probabilities = model.predict_proba(
            transaction_scaled
        )


    # ------------------------------------------------------
    # PROBABILITIES
    # ------------------------------------------------------

    # Model labels:
    # 0 = Legitimate
    # 1 = Fraudulent

    legitimate_probability = (
        probabilities[0][0]
    )

    fraud_probability = (
        probabilities[0][1]
    )

    legitimate_percentage = (
        legitimate_probability * 100
    )

    fraud_percentage = (
        fraud_probability * 100
    )


    # ======================================================
    # PREDICTION RESULT
    # ======================================================

    st.markdown("---")

    st.header(
        "📊 Prediction Result"
    )


    # ======================================================
    # FRAUD RESULT
    # ======================================================

    if prediction[0] == 1:

        st.error(
            "🚨 Fraudulent Transaction Detected!"
        )

        st.subheader(
            "The transaction is predicted to be FRAUDULENT"
        )

        st.write(
            """
            The model predicts that the transaction
            characteristics are more likely to correspond
            to the fraudulent class. The transaction may
            contain characteristics associated with
            potentially suspicious activity.
            """
        )

        st.metric(
            label="Fraud Probability",
            value=f"{fraud_percentage:.2f}%"
        )


    # ======================================================
    # LEGITIMATE RESULT
    # ======================================================

    else:

        st.success(
            "✅ Legitimate Transaction"
        )

        st.subheader(
            "The transaction is predicted to be LEGITIMATE"
        )

        st.write(
            """
            The model predicts that the transaction
            characteristics are more likely to correspond
            to the legitimate class. The transaction is
            considered less likely to be fraudulent based
            on the trained model.
            """
        )

        st.metric(
            label="Legitimate Probability",
            value=f"{legitimate_percentage:.2f}%"
        )


    # ======================================================
    # PROBABILITY DISPLAY
    # ======================================================

    st.markdown("---")

    st.subheader(
        "📈 Prediction Possibilities"
    )


    probability_col1, probability_col2 = st.columns(2)


    # ------------------------------------------------------
    # LEGITIMATE
    # ------------------------------------------------------

    with probability_col1:

        st.subheader(
            "✅ Legitimate"
        )

        st.progress(
            legitimate_probability
        )

        st.write(
            f"Probability: **{legitimate_percentage:.2f}%**"
        )


    # ------------------------------------------------------
    # FRAUDULENT
    # ------------------------------------------------------

    with probability_col2:

        st.subheader(
            "🚨 Fraudulent"
        )

        st.progress(
            fraud_probability
        )

        st.write(
            f"Probability: **{fraud_percentage:.2f}%**"
        )


    st.warning(
        """
        This prediction is generated by a machine
        learning model and should be used as a supporting
        fraud-risk indicator rather than the sole basis
        for financial decisions.
        """
    )


# ==========================================================
# MODEL INFORMATION
# ==========================================================

with st.expander(
    "ℹ️ Model Information"
):

    info_col1, info_col2 = st.columns(2)


    # ------------------------------------------------------
    # LEFT COLUMN
    # ------------------------------------------------------

    with info_col1:

        st.write(
            "**Algorithm:** Logistic Regression"
        )

        st.write(
            f"**Dataset Size:** {len(df):,} Records"
        )

        st.write(
            "**Training Split:** 80%"
        )

        st.write(
            "**Testing Split:** 20%"
        )


    # ------------------------------------------------------
    # RIGHT COLUMN
    # ------------------------------------------------------

    with info_col2:

        st.write(
            "**Number of Features:** 4"
        )

        st.write(
            "**Target Variable:** Fraud"
        )

        st.write(
            "**Model Type:** Binary Classification"
        )

        st.write(
            "**Preprocessing:** StandardScaler"
        )


    st.markdown("---")

    st.write(
        "**Features Used:**"
    )

    st.write(
        """
        Transaction Amount, Transaction Time,
        Location Change, and International Transaction.
        These features are standardized using
        StandardScaler before being passed to the
        Logistic Regression model.
        """
    )


# ==========================================================
# MODEL PERFORMANCE
# ==========================================================

with st.expander(
    "📊 Model Performance"
):

    performance_col1, performance_col2 = st.columns(2)


    # ------------------------------------------------------
    # PERFORMANCE LEFT
    # ------------------------------------------------------

    with performance_col1:

        st.metric(
            "🎯 Accuracy",
            f"{metrics['accuracy'] * 100:.2f}%"
        )

        st.metric(
            "🔍 Precision",
            f"{metrics['precision'] * 100:.2f}%"
        )


    # ------------------------------------------------------
    # PERFORMANCE RIGHT
    # ------------------------------------------------------

    with performance_col2:

        st.metric(
            "📌 Recall",
            f"{metrics['recall'] * 100:.2f}%"
        )

        st.metric(
            "⚖️ F1 Score",
            f"{metrics['f1_score'] * 100:.2f}%"
        )


    # ======================================================
    # CONFUSION MATRIX
    # ======================================================

    st.markdown("---")

    st.subheader(
        "🔲 Confusion Matrix"
    )

    cm = metrics["confusion_matrix"]


    # Create compact dataframe

    cm_df = pd.DataFrame(

        cm,

        index=[
            "Actual Legitimate",
            "Actual Fraudulent"
        ],

        columns=[
            "Predicted Legitimate",
            "Predicted Fraudulent"
        ]
    )


    # Display confusion matrix

    cm_col1, cm_col2, cm_col3 = st.columns(
        [1, 2, 1]
    )


    with cm_col2:

        st.dataframe(
            cm_df,
            use_container_width=True,
            height=150
        )


# ==========================================================
# VIEW DATASET
# ==========================================================

with st.expander(
    "📂 View Dataset"
):

    st.write(
        "First 10 records from the training dataset:"
    )

    st.dataframe(
        df.head(10),
        use_container_width=True,
        height=350
    )


# ==========================================================
# DATASET INFORMATION
# ==========================================================

with st.expander(
    "📋 Dataset Information"
):

    dataset_col1, dataset_col2, dataset_col3 = st.columns(
        3
    )


    # ------------------------------------------------------
    # TOTAL RECORDS
    # ------------------------------------------------------

    with dataset_col1:

        st.metric(
            "Total Records",
            f"{len(df):,}"
        )


    # ------------------------------------------------------
    # TOTAL COLUMNS
    # ------------------------------------------------------

    with dataset_col2:

        st.metric(
            "Total Columns",
            len(df.columns)
        )


    # ------------------------------------------------------
    # MISSING VALUES
    # ------------------------------------------------------

    with dataset_col3:

        st.metric(
            "Missing Values",
            int(
                df.isnull().sum().sum()
            )
        )


# ==========================================================
# FOOTER
# ==========================================================

st.markdown("---")


footer_col1, footer_col2, footer_col3 = st.columns(
    [2, 3, 2]
)


with footer_col2:

    st.markdown(
        "### 💳 Credit Card Fraud Detection"
    )

    st.caption(
        "Machine Learning using Logistic Regression"
    )

    st.caption(
        "Built with Streamlit"
    )

    st.caption(
        "Developed by Danish Solkar"
    )
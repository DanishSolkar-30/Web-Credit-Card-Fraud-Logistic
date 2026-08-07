# 💳 Credit Card Fraud Detection using Logistic Regression

## 📌 Project Overview

Credit Card Fraud Detection is a Machine Learning project that predicts whether a credit card transaction is **legitimate or fraudulent** using **Logistic Regression**.

The model analyzes transaction-related information such as transaction amount, transaction time, location changes, and international transactions to identify potentially suspicious transactions.

The project also includes an interactive **Streamlit web interface** where users can enter transaction details and receive a real-time prediction along with the probability of the transaction being legitimate or fraudulent.

---

## 🎯 Objective

The main objective of this project is to build a Machine Learning classification system that can:

* Identify potentially fraudulent transactions.
* Classify transactions as legitimate or fraudulent.
* Display fraud and legitimate probabilities.
* Evaluate the performance of the Logistic Regression model.
* Provide an interactive web interface for real-time predictions.

---

## ⚙️ How the Program Works

The project first loads the `credit_fraud_dataset.csv` dataset containing **500 transaction records**. The transaction features are separated from the target variable, and the data is divided into training and testing sets using an **80:20 split**. Since the transaction amount has a different numerical scale from the other features, **StandardScaler** is used for feature scaling. A **Logistic Regression** model is then trained on the processed data. After training, the model is evaluated using accuracy, precision, recall, F1-score, and a confusion matrix. The trained model and scaler are saved using Joblib. The Streamlit application loads these saved resources and allows users to enter transaction information to receive a fraud prediction and probability.

---

## 🛠️ Technologies Used

* **Python**
* **Pandas** – Data loading and manipulation
* **Scikit-learn** – Machine Learning and model evaluation
* **Logistic Regression** – Classification algorithm
* **StandardScaler** – Feature scaling
* **Joblib** – Model serialization
* **Streamlit** – Web interface
* **Git & GitHub** – Version control and project hosting

---

## 🔍 Features

### 🤖 Machine Learning

* Logistic Regression classification model
* 80% training and 20% testing split
* StandardScaler preprocessing
* Binary classification
* Model persistence using Joblib

### 📊 Model Evaluation

The application evaluates the model using:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix

### 💳 Transaction Prediction

Users can enter:

* Transaction Amount
* Transaction Time
* Location Change
* International Transaction

The model then predicts whether the transaction is:

* ✅ **Legitimate**
* 🚨 **Fraudulent**

### 📈 Prediction Probabilities

The application displays separate probabilities for:

* Legitimate Transaction
* Fraudulent Transaction

Progress bars are provided to make the prediction probabilities easier to understand.

### 🧪 Sample Transaction

A sample transaction can be loaded automatically to demonstrate how the prediction system works.

### 🔄 Reset Function

The Reset Form button allows users to quickly return all input fields to their default values.

### 📂 Dataset Preview

The application provides an option to view the first 10 records of the dataset.

### 📋 Dataset Information

The application displays:

* Total records
* Total columns
* Missing values

### 🖥️ Interactive Web Interface

The complete prediction system is implemented using Streamlit with:

* Sidebar project information
* Centered project title
* Interactive input fields
* Prediction results
* Probability visualization
* Model performance section
* Dataset preview
* Model information
* Reset functionality

---

## 📁 Dataset

The project uses:

**`credit_fraud_dataset.csv`**

The dataset contains **500 records** and the following columns:

| Column               | Description                               |
| -------------------- | ----------------------------------------- |
| `Transaction_Amount` | Amount of the transaction in ₹            |
| `Transaction_Time`   | Time of transaction from 0–23 hours       |
| `Location_Change`    | Whether the transaction location changed  |
| `International`      | Whether the transaction was international |
| `Fraud`              | Target variable indicating fraud status   |

### Target Classes

| Value | Meaning                |
| ----- | ---------------------- |
| `0`   | Legitimate Transaction |
| `1`   | Fraudulent Transaction |

---

## 🧠 Machine Learning Model

### Logistic Regression

Logistic Regression is a supervised Machine Learning algorithm commonly used for **binary classification** problems.

In this project, it determines whether a transaction belongs to one of two classes:

```text
0 → Legitimate
1 → Fraudulent
```

The model also provides prediction probabilities, which are displayed in the Streamlit application.

---

## 📊 Model Performance

The application calculates the following evaluation metrics:

### Accuracy

Measures the overall percentage of correctly classified transactions.

### Precision

Measures how many transactions predicted as fraudulent were actually fraudulent.

### Recall

Measures how many actual fraudulent transactions were correctly identified.

### F1 Score

Provides a balance between precision and recall.

### Confusion Matrix

The confusion matrix shows:

* True Legitimate
* False Fraud
* False Legitimate
* True Fraud

These metrics are particularly important in fraud detection because correctly identifying fraudulent transactions is often more important than relying only on overall accuracy.

---

## 🖥️ Web Interface

The project includes an interactive Streamlit dashboard containing:

1. Project Overview
2. Transaction Information
3. Sample Transaction
4. Fraud Prediction
5. Prediction Probabilities
6. Model Information
7. Model Performance
8. Confusion Matrix
9. Dataset Preview
10. Dataset Information

---

## 📂 Project Structure

```text
Web-Credit-Card-Fraud-Logistic/
│
├── app.py
├── train_model.py
├── credit_fraud_dataset.csv
├── fraud_model.pkl
├── scaler.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

### File Description

| File                       | Description                                |
| -------------------------- | ------------------------------------------ |
| `app.py`                   | Streamlit web application                  |
| `train_model.py`           | Model training and evaluation script       |
| `credit_fraud_dataset.csv` | Dataset containing 500 transaction records |
| `fraud_model.pkl`          | Trained Logistic Regression model          |
| `scaler.pkl`               | Saved StandardScaler                       |
| `requirements.txt`         | Required Python libraries                  |
| `README.md`                | Project documentation                      |
| `.gitignore`               | Files excluded from Git                    |

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/DanishSolkar-30/Web-Credit-Card-Fraud-Logistic.git
```

### 2. Navigate to the Project Directory

```bash
cd Web-Credit-Card-Fraud-Logistic
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Project

### Step 1: Train the Model

If you want to retrain the model:

```bash
python train_model.py
```

This generates:

```text
fraud_model.pkl
scaler.pkl
```

### Step 2: Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your web browser.

---

## 💡 Example Prediction

### Example 1 – Potentially Fraudulent

```text
Transaction Amount: ₹8500
Transaction Time: 2
Location Changed: Yes
International Transaction: Yes
```

The model is expected to identify this transaction as having a higher fraud risk.

### Example 2 – Legitimate

```text
Transaction Amount: ₹500
Transaction Time: 14
Location Changed: No
International Transaction: No
```

The model is expected to identify this transaction as having a higher likelihood of being legitimate.

---

## 📚 What I Learned From This Project

This project helped me understand:

* How Logistic Regression works for binary classification.
* How to preprocess numerical Machine Learning features.
* The importance of feature scaling.
* How to split data into training and testing sets.
* How to evaluate classification models.
* How to interpret precision, recall, and F1-score.
* How confusion matrices are used for classification problems.
* How to save and load trained Machine Learning models.
* How to build an interactive Machine Learning web application using Streamlit.
* How to organize and deploy a Machine Learning project using GitHub.

---

## 👨‍💻 Author

**Danish Solkar**

Machine Learning & Python Internship Project

---

## ⭐ Project

If you found this project useful, consider giving the repository a ⭐ on GitHub.

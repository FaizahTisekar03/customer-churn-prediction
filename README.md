# 📊 Customer Churn Prediction

A Machine Learning project that predicts whether a customer is **likely to churn or stay** using a **Random Forest Classifier**.

The project includes an interactive **Streamlit web interface** where users can enter customer details and receive a churn prediction, probability score, risk indicators, and retention recommendations.

## 🚀 Features

*  Customer information input
*  Customer tenure analysis
*  Monthly bill analysis
*  Support call analysis
*  Contract type selection
*  Internet service selection
*  Random Forest churn prediction
*  Churn probability
*  Customer risk indicators
*  Customer retention recommendations
*  Interactive Streamlit interface

## 🧠 Machine Learning Model

The project uses:

* **Random Forest Classifier**
* Train-Test Split
* Accuracy Score
* Classification Report

The model is trained on a synthetic dataset containing customer-related features such as:

* Age
* Tenure
* Monthly Bill
* Support Calls
* Contract
* Internet Service

The churn target is generated using conditions related to short tenure, monthly contracts, frequent support calls, and high monthly bills.

## 🛠️ Technologies Used

* Python
* NumPy
* Pandas
* Scikit-learn
* Streamlit

## 📁 Project Structure

```text
Customer-Churn-Prediction/
│
├── app.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/customer-churn-prediction.git
```

### 2. Open the project folder

```bash
cd customer-churn-prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🔍 How It Works

1. Enter the customer's personal details.
2. Enter service-related information.
3. Click **Analyze Customer**.
4. The Random Forest model processes the information.
5. The application displays the churn prediction and probability.
6. Risk indicators highlight important churn factors.
7. Retention recommendations are provided for customers at higher risk.

## 📌 Example

A customer with:

* Short tenure
* Monthly contract
* High monthly bill
* Frequent support calls

may be identified as having a **higher probability of churn**.

## 🎯 Project Objective

The main objective of this project is to demonstrate how Machine Learning can be used to identify customers who may leave a company and support businesses in taking early customer-retention actions.


## 📜 License

This project is created for educational and learning purposes.

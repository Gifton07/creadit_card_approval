# 💳 Credit Card Approval Predictor - Streamlit AI Web Application

An end-to-end Machine Learning web application built with **Streamlit** and **XGBoost** for predicting credit card application approvals and evaluating credit risk.

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7+-111111?style=for-the-badge)
![Scikit-Learn](https://img.shields.io/badge/scikit_learn-1.2+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)

---

## 🌟 Key Features

- **📋 Single Applicant Assessment**:
  - Interactive financial profile evaluator (Income, Age, Education, Family Members, Property & Vehicle Ownership).
  - Instant visual decision indicator (**APPROVED** vs **FLAGGED/REJECTED**).
  - Interactive Plotly gauge chart for approval confidence probability (0–100%).
  - Per-capita income calculation and automated risk tier scoring.

- **📁 Bulk Batch Processing**:
  - Upload CSV batch files containing multiple applicant records.
  - Multi-row automated inference with approval percentage metrics.
  - One-click CSV report export for batch results.

- **⚙️ Machine Learning Pipeline**:
  - Model: `XGBClassifier` tuned via `GridSearchCV`.
  - Feature Preprocessing: `LabelEncoder` + `StandardScaler`.
  - Input Features: `Car_Owner`, `Age`, `Annual_income`, `Propert_Owner`, `EDUCATION`, `Family_Members`.

---

## 🛠️ Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Gifton07/creadit_card_approval.git
   cd creadit_card_approval
   ```

2. **Install required dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit application**:
   ```bash
   streamlit run app.py
   ```

4. Open your browser and navigate to `http://localhost:8501`.

---

## 📁 Repository Structure

```
├── app.py                                 # Streamlit web application
├── credit.pkl                             # Trained XGBoost GridSearchCV model
├── Credit_card.csv                        # Historical applicant demographic data
├── Credit_card_label.csv                  # Historical credit approval labels
├── Credit Card Approval Predictor.ipynb  # Jupyter Notebook for EDA & model training
├── requirements.txt                       # Project Python dependencies
└── README.md                              # Project documentation
```

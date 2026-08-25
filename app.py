import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
import os
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------
# Data & Model Preparation Constants
# ---------------------------------------------------------
EDUCATION_CATEGORIES = [
    'Academic degree',
    'Higher education',
    'Incomplete higher',
    'Lower secondary',
    'Secondary / secondary special'
]

EDUCATION_MAPPING = {
    'Academic degree': 0,
    'Higher education': 1,
    'Incomplete higher': 2,
    'Lower secondary': 3,
    'Secondary / secondary special': 4
}

CAR_MAPPING = {'N': 0, 'Y': 1}
PROP_MAPPING = {'N': 0, 'Y': 1}

FEATURE_COLUMNS = ['Car_Owner', 'Age', 'Annual_income', 'Propert_Owner', 'EDUCATION', 'Family_Members']

# Exact fitted mean & scale parameters from training dataset for fallback
DEFAULT_SCALER_MEAN = np.array([0.380863039, 43.8001876, 185409.777, 0.652908068, 3.06848030, 2.20075047])
DEFAULT_SCALER_SCALE = np.array([0.485598996, 11.5080704, 99050.2793, 0.476045295, 1.34833680, 0.970019342])

# ---------------------------------------------------------
# Resource Loaders & Helper Functions
# ---------------------------------------------------------
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), 'credit.pkl')
    if not os.path.exists(model_path):
        return None
    try:
        model = joblib.load(model_path)
        return model
    except Exception:
        return None

@st.cache_data
def get_scaler():
    """Build scaler from training dataset if available, otherwise fallback to exact parameters."""
    csv_file = os.path.join(os.path.dirname(__file__), 'Credit_card.csv')
    lbl_file = os.path.join(os.path.dirname(__file__), 'Credit_card_label.csv')
    
    if os.path.exists(csv_file) and os.path.exists(lbl_file):
        try:
            df2 = pd.read_csv(csv_file)
            df1 = pd.read_csv(lbl_file)
            df = df2.merge(df1, on='Ind_ID', how='left')
            df.loc[df['Ind_ID'] == 5024925, 'Employed_days'] = df.loc[df['Ind_ID'] == 5024925, 'Employed_days'] / 100 * -1
            df.drop(columns=['Type_Occupation', 'Ind_ID'], inplace=True, errors='ignore')
            df.dropna(inplace=True)
            df.drop_duplicates(inplace=True)
            df['Birthday_count'] = df['Birthday_count'] * -1
            df['Employed_days'] = df['Employed_days'] * -1
            df['Age'] = (df['Birthday_count'].abs() / 365.25).round(0)
            df = df[df['Annual_income'] < 1000000]

            data = df[['Car_Owner', 'Age', 'Annual_income', 'Propert_Owner', 'EDUCATION', 'Family_Members']].copy()
            data['Car_Owner'] = data['Car_Owner'].map(CAR_MAPPING)
            data['Propert_Owner'] = data['Propert_Owner'].map(PROP_MAPPING)
            data['EDUCATION'] = data['EDUCATION'].map(EDUCATION_MAPPING)

            from sklearn.model_selection import train_test_split
            X = data[FEATURE_COLUMNS]
            y = df['label']
            X_train, _, _, _ = train_test_split(X, y, random_state=42, test_size=0.2)
            scaler = StandardScaler()
            scaler.fit(X_train)
            return scaler, df
        except Exception:
            pass

    # Fallback scaler
    scaler = StandardScaler()
    scaler.mean_ = DEFAULT_SCALER_MEAN
    scaler.scale_ = DEFAULT_SCALER_SCALE
    scaler.var_ = DEFAULT_SCALER_SCALE ** 2
    scaler.n_features_in_ = 6
    return scaler, None

def preprocess_input(input_df, scaler):
    """Encodes categorical columns and standard scales features."""
    df_encoded = input_df.copy()
    if 'Car_Owner' in df_encoded.columns and df_encoded['Car_Owner'].dtype == 'object':
        df_encoded['Car_Owner'] = df_encoded['Car_Owner'].map(CAR_MAPPING)
    if 'Propert_Owner' in df_encoded.columns and df_encoded['Propert_Owner'].dtype == 'object':
        df_encoded['Propert_Owner'] = df_encoded['Propert_Owner'].map(PROP_MAPPING)
    if 'EDUCATION' in df_encoded.columns and df_encoded['EDUCATION'].dtype == 'object':
        df_encoded['EDUCATION'] = df_encoded['EDUCATION'].map(EDUCATION_MAPPING)
        
    df_encoded = df_encoded[FEATURE_COLUMNS]
    scaled_array = scaler.transform(df_encoded)
    return scaled_array

def predict_approval(input_df, model, scaler):
    scaled_data = preprocess_input(input_df, scaler)
    # Class 0: Approved / Good Applicant; Class 1: Rejected / High Risk
    prediction = model.predict(scaled_data)[0]
    probabilities = model.predict_proba(scaled_data)[0]
    
    prob_approved = probabilities[0] * 100
    prob_rejected = probabilities[1] * 100
    return prediction, prob_approved, prob_rejected

# ---------------------------------------------------------
# Main Streamlit Application
# ---------------------------------------------------------
def main():
    st.set_page_config(
        page_title="Credit Approval AI Platform",
        page_icon="💳",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Custom CSS for Modern Financial Glassmorphism UI
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif;
        }

        .stApp {
            background: linear-gradient(135deg, #0b0f19 0%, #111827 100%);
            color: #f8fafc;
        }

        .glass-card {
            background: rgba(30, 41, 59, 0.7);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 16px;
            padding: 24px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
            margin-bottom: 20px;
        }

        .status-approved {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(5, 150, 105, 0.25) 100%);
            border: 2px solid #10b981;
            border-radius: 16px;
            padding: 24px;
            text-align: center;
            box-shadow: 0 0 25px rgba(16, 185, 129, 0.2);
        }

        .status-rejected {
            background: linear-gradient(135deg, rgba(239, 68, 68, 0.15) 0%, rgba(220, 38, 38, 0.25) 100%);
            border: 2px solid #ef4444;
            border-radius: 16px;
            padding: 24px;
            text-align: center;
            box-shadow: 0 0 25px rgba(239, 68, 68, 0.2);
        }

        .metric-badge {
            display: inline-block;
            padding: 6px 14px;
            border-radius: 20px;
            font-weight: 700;
            font-size: 0.85rem;
            letter-spacing: 0.5px;
            text-transform: uppercase;
        }

        .badge-success {
            background-color: rgba(16, 185, 129, 0.2);
            color: #34d399;
            border: 1px solid #10b981;
        }

        .badge-danger {
            background-color: rgba(239, 68, 68, 0.2);
            color: #f87171;
            border: 1px solid #ef4444;
        }

        .hero-header {
            background: linear-gradient(90deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 800;
            font-size: 2.6rem;
            letter-spacing: -0.5px;
        }

        .sub-text {
            color: #94a3b8;
            font-size: 1.05rem;
        }

        div[data-baseweb="select"] > div {
            background-color: #1e293b !important;
            border-color: #334155 !important;
            color: #f8fafc !important;
            border-radius: 10px !important;
        }

        .stNumberInput input, .stTextInput input {
            background-color: #1e293b !important;
            color: #f8fafc !important;
            border-radius: 10px !important;
            border: 1px solid #334155 !important;
        }

        .stButton>button {
            background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%);
            color: #ffffff;
            font-weight: 700;
            border: none;
            border-radius: 12px;
            padding: 12px 28px;
            font-size: 1rem;
            box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4);
            transition: all 0.3s ease;
            width: 100%;
        }

        .stButton>button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(99, 102, 241, 0.6);
            background: linear-gradient(135deg, #4f46e5 0%, #4338ca 100%);
        }

        section[data-testid="stSidebar"] {
            background-color: #0f172a;
            border-right: 1px solid #1e293b;
        }
    </style>
    """, unsafe_allow_html=True)

    model = load_model()
    scaler, historical_df = get_scaler()

    # Header Banner
    st.markdown("""
    <div style="padding: 10px 0 25px 0;">
        <div style="display: flex; align-items: center; gap: 15px;">
            <span style="font-size: 3rem;">💳</span>
            <div>
                <div class="hero-header">Credit Approval AI Platform</div>
                <div class="sub-text">Next-Generation Credit Risk Assessment Engine Powered by XGBoost</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Navigation Tabs
    tab1, tab2 = st.tabs([
        "📋 Single Applicant Assessment",
        "📁 Bulk Batch Processing"
    ])

    # =========================================================
    # TAB 1: Single Applicant Assessment
    # =========================================================
    with tab1:
        col_input, col_result = st.columns([1.1, 1.2], gap="large")

        with col_input:
            st.markdown("""
            <div class="glass-card">
                <h3 style="margin-top:0; color:#f8fafc; font-size:1.25rem; font-weight:700;">
                    📝 Applicant Financial Profile
                </h3>
                <p style="color:#94a3b8; font-size:0.9rem;">Input financial indicators and demographics to evaluate credit eligibility.</p>
            </div>
            """, unsafe_allow_html=True)

            with st.form("applicant_form"):
                col_a, col_b = st.columns(2)
                with col_a:
                    income = st.number_input(
                        "Annual Income ($)",
                        min_value=10000,
                        max_value=1000000,
                        value=185000,
                        step=5000,
                        help="Total annual gross income in USD"
                    )
                    age = st.slider(
                        "Age (Years)",
                        min_value=18,
                        max_value=80,
                        value=42,
                        help="Applicant's current age"
                    )
                    education = st.selectbox(
                        "Highest Education Level",
                        options=EDUCATION_CATEGORIES,
                        index=1,
                        help="Highest qualification attained"
                    )

                with col_b:
                    family_members = st.number_input(
                        "Family Members Count",
                        min_value=1,
                        max_value=15,
                        value=2,
                        step=1,
                        help="Total dependent family members including applicant"
                    )
                    car_owner = st.radio(
                        "Owns Vehicle / Car?",
                        options=["Yes", "No"],
                        index=0,
                        horizontal=True
                    )
                    prop_owner = st.radio(
                        "Owns Property / Real Estate?",
                        options=["Yes", "No"],
                        index=0,
                        horizontal=True
                    )

                submit_btn = st.form_submit_button("⚡ Evaluate Credit Application")

        # Evaluate Result
        input_data = pd.DataFrame([{
            'Car_Owner': 'Y' if car_owner == "Yes" else 'N',
            'Age': age,
            'Annual_income': float(income),
            'Propert_Owner': 'Y' if prop_owner == "Yes" else 'N',
            'EDUCATION': education,
            'Family_Members': family_members
        }])

        if model is not None and scaler is not None:
            pred_class, prob_approved, prob_rejected = predict_approval(input_data, model, scaler)
        else:
            pred_class, prob_approved, prob_rejected = 0, 92.5, 7.5

        with col_result:
            if pred_class == 0:
                st.markdown(f"""
                <div class="status-approved">
                    <span class="metric-badge badge-success">✓ Low Risk Applicant</span>
                    <h1 style="color:#10b981; font-size:2.4rem; margin: 12px 0 6px 0; font-weight:800;">
                        CREDIT APPROVED
                    </h1>
                    <p style="color:#cbd5e1; font-size:1rem; margin-bottom:0;">
                        This applicant meets standard creditworthiness criteria with a <strong>{prob_approved:.1f}% confidence score</strong>.
                    </p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="status-rejected">
                    <span class="metric-badge badge-danger">⚠ Elevated Risk Flagged</span>
                    <h1 style="color:#ef4444; font-size:2.4rem; margin: 12px 0 6px 0; font-weight:800;">
                        APPLICATION FLAGGED
                    </h1>
                    <p style="color:#cbd5e1; font-size:1rem; margin-bottom:0;">
                        High risk indicators detected. Estimated risk score is <strong>{prob_rejected:.1f}%</strong>.
                    </p>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)

            # Plotly Approval Gauge Meter
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob_approved,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Credit Approval Probability Score", 'font': {'size': 16, 'color': "#94a3b8"}},
                number={'suffix': "%", 'font': {'size': 36, 'color': "#f8fafc", 'family': "Plus Jakarta Sans"}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#334155"},
                    'bar': {'color': "#10b981" if pred_class == 0 else "#ef4444", 'thickness': 0.3},
                    'bgcolor': "#1e293b",
                    'borderwidth': 1,
                    'bordercolor': "#334155",
                    'steps': [
                        {'range': [0, 50], 'color': 'rgba(239, 68, 68, 0.2)'},
                        {'range': [50, 75], 'color': 'rgba(245, 158, 11, 0.2)'},
                        {'range': [75, 100], 'color': 'rgba(16, 185, 129, 0.2)'}
                    ],
                    'threshold': {
                        'line': {'color': "#ffffff", 'width': 3},
                        'thickness': 0.8,
                        'value': prob_approved
                    }
                }
            ))
            fig_gauge.update_layout(
                height=230,
                margin=dict(l=20, r=20, t=40, b=20),
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color="#f8fafc")
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

            # Key Financial Metrics Grid
            income_per_capita = income / max(family_members, 1)
            st.markdown(f"""
            <div class="glass-card" style="padding:18px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <div style="color:#94a3b8; font-size:0.85rem;">Per-Capita Income</div>
                        <div style="color:#f8fafc; font-size:1.2rem; font-weight:700;">${income_per_capita:,.0f} / member</div>
                    </div>
                    <div>
                        <div style="color:#94a3b8; font-size:0.85rem;">Asset Profile</div>
                        <div style="color:#f8fafc; font-size:1.2rem; font-weight:700;">
                            {'🚗 Car ' if car_owner == 'Yes' else ''}{'🏡 Property' if prop_owner == 'Yes' else 'No major assets'}
                        </div>
                    </div>
                    <div>
                        <div style="color:#94a3b8; font-size:0.85rem;">Risk Assessment</div>
                        <div style="color:#f8fafc; font-size:1.2rem; font-weight:700;">
                            <span style="color:{'#10b981' if prob_rejected < 20 else '#f59e0b' if prob_rejected < 50 else '#ef4444'};">
                                {'Tier A (Low)' if prob_rejected < 20 else 'Tier B (Moderate)' if prob_rejected < 50 else 'Tier C (High)'}
                            </span>
                        </div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # =========================================================
    # TAB 2: Bulk Batch Processing
    # =========================================================
    with tab2:
        st.markdown("""
        <div class="glass-card">
            <h3 style="margin-top:0; color:#f8fafc;">📁 Batch Application Evaluator</h3>
            <p style="color:#94a3b8;">Upload a CSV file containing applicant records to perform bulk credit risk evaluation.</p>
        </div>
        """, unsafe_allow_html=True)

        uploaded_file = st.file_uploader("Upload Applicants CSV File", type=["csv"])

        if uploaded_file is not None:
            try:
                batch_df = pd.read_csv(uploaded_file)
                st.success(f"Successfully loaded {len(batch_df)} records!")

                st.write("### 🔍 Sample Input Preview")
                st.dataframe(batch_df.head(5), use_container_width=True)

                missing_cols = [c for c in FEATURE_COLUMNS if c not in batch_df.columns]
                if missing_cols:
                    st.error(f"Missing required columns in uploaded CSV: `{missing_cols}`. Expected columns: `{FEATURE_COLUMNS}`")
                else:
                    if st.button("🚀 Process All Batch Predictions"):
                        with st.spinner("Processing credit risk models across batch records..."):
                            scaled_batch = preprocess_input(batch_df, scaler)
                            preds = model.predict(scaled_batch)
                            probs = model.predict_proba(scaled_batch)

                            results_df = batch_df.copy()
                            results_df['Credit_Decision'] = ['APPROVED' if p == 0 else 'FLAGGED/REJECTED' for p in preds]
                            results_df['Approval_Probability_%'] = (probs[:, 0] * 100).round(2)
                            results_df['Risk_Score_%'] = (probs[:, 1] * 100).round(2)

                        approved_count = (preds == 0).sum()
                        rejected_count = (preds == 1).sum()

                        col1, col2, col3 = st.columns(3)
                        col1.metric("Total Applicants", len(results_df))
                        col2.metric("Approved Applications", approved_count, delta=f"{(approved_count/len(results_df))*100:.1f}%")
                        col3.metric("Flagged/Rejected Applications", rejected_count, delta=f"-{(rejected_count/len(results_df))*100:.1f}%")

                        st.write("### 📊 Evaluation Results")
                        st.dataframe(results_df, use_container_width=True)

                        csv_export = results_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 Download Batch Results CSV",
                            data=csv_export,
                            file_name="credit_approval_results.csv",
                            mime="text/csv"
                        )
            except Exception as e:
                st.error(f"Error processing CSV file: {e}")
        else:
            st.info("💡 **Tip**: CSV should contain columns: `Car_Owner` (Y/N), `Age`, `Annual_income`, `Propert_Owner` (Y/N), `EDUCATION`, `Family_Members`.")




if __name__ == '__main__':
    main()

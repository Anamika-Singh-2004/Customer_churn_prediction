import os
import sys
import json
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from src.data_preprocessing import load_data, clean_data
from src.predict import load_churn_artifacts, predict_customer_churn

# Streamlit Page Setup
st.set_page_config(
    page_title="Customer Churn Risk System",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Glassmorphism CSS Styling
st.markdown("""
<style>
    /* Main Theme Overrides */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #0f172a 100%);
        color: #f8fafc;
    }
    
    /* Header Banner */
    .header-card {
        background: rgba(30, 41, 59, 0.7);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 24px 32px;
        margin-bottom: 24px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
    }
    
    .header-title {
        background: linear-gradient(90deg, #38bdf8, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2rem;
        font-weight: 800;
        margin-bottom: 8px;
    }
    
    /* Metric Cards */
    .metric-card {
        background: rgba(30, 41, 59, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #38bdf8;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Risk Badges */
    .risk-high {
        background-color: rgba(239, 68, 68, 0.2);
        color: #f87171;
        border: 1px solid #ef4444;
        padding: 8px 16px;
        border-radius: 8px;
        font-weight: bold;
        display: inline-block;
    }
    .risk-medium {
        background-color: rgba(245, 158, 11, 0.2);
        color: #fbbf24;
        border: 1px solid #f59e0b;
        padding: 8px 16px;
        border-radius: 8px;
        font-weight: bold;
        display: inline-block;
    }
    .risk-low {
        background-color: rgba(34, 197, 94, 0.2);
        color: #4ade80;
        border: 1px solid #22c55e;
        padding: 8px 16px;
        border-radius: 8px;
        font-weight: bold;
        display: inline-block;
    }
    
    /* Custom Recommendation Box */
    .rec-box {
        background: rgba(15, 23, 42, 0.8);
        border-left: 4px solid #818cf8;
        padding: 14px 18px;
        border-radius: 0 10px 10px 0;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to load dataset
@st.cache_data
def get_dataset():
    if os.path.exists("data/telco_churn.csv"):
        return load_data("data/telco_churn.csv")
    return None

# Helper function to load metrics & feature importances
@st.cache_data
def get_artifacts():
    try:
        model, scaler, feature_names = load_churn_artifacts("models")
        with open("models/model_metrics.json", "r") as f:
            metrics_data = json.load(f)
        fi_df = pd.read_json("models/feature_importances.json")
        return model, scaler, feature_names, metrics_data, fi_df
    except Exception as e:
        st.error(f"Actual Error: {type(e).__name__}: {e}")
        return None, None, None, None, None

# Header Banner
st.markdown("""
<div class="header-card">
    <div class="header-title">🔮 Customer Churn Risk & Retention Intelligence</div>
    <div style="color: #cbd5e1; font-size: 1.05rem;">Predict customer attrition risk in real time, analyze behavioral churn drivers, and deliver targeted retention strategies.</div>
</div>
""", unsafe_allow_html=True)

df_raw = get_dataset()
model, scaler, feature_names, metrics_data, fi_df = get_artifacts()

if model is None:
    st.error("⚠️ Trained model artifacts not found in `models/`. Please train the model first by running `python src/train.py`.")
    st.stop()

# Sidebar Navigation
st.sidebar.title("📌 Navigation")
page = st.sidebar.radio(
    "Select Interface Page:",
    ["📊 Executive Dashboard", "🎯 Single Customer Predictor", "📁 Batch Prediction", "📈 Model Insights"]
)

# ---------------------------------------------------------
# PAGE 1: EXECUTIVE DASHBOARD
# ---------------------------------------------------------
if page == "📊 Executive Dashboard":
    st.subheader("📊 Executive Business Dashboard")
    
    if df_raw is not None:
        total_customers = len(df_raw)
        churn_count = (df_raw['Churn'] == 'Yes').sum()
        churn_rate = (churn_count / total_customers) * 100
        avg_monthly = df_raw['MonthlyCharges'].mean()
        avg_tenure = df_raw['tenure'].mean()

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""<div class="metric-card"><div class="metric-value">{total_customers:,}</div><div class="metric-label">Total Customers</div></div>""", unsafe_allow_html=True)
        with col2:
            st.markdown(f"""<div class="metric-card"><div class="metric-value" style="color: #f87171;">{churn_rate:.1f}%</div><div class="metric-label">Overall Churn Rate</div></div>""", unsafe_allow_html=True)
        with col3:
            st.markdown(f"""<div class="metric-card"><div class="metric-value">${avg_monthly:.2f}</div><div class="metric-label">Avg Monthly Charges</div></div>""", unsafe_allow_html=True)
        with col4:
            st.markdown(f"""<div class="metric-card"><div class="metric-value">{avg_tenure:.1f} mos</div><div class="metric-label">Avg Tenure</div></div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            fig_churn = px.pie(
                df_raw, names='Churn', title='Customer Churn Breakdown',
                color='Churn', color_discrete_map={'No': '#10b981', 'Yes': '#ef4444'},
                hole=0.4
            )
            fig_churn.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#f8fafc')
            st.plotly_chart(fig_churn, use_container_width=True)

        with chart_col2:
            fig_contract = px.histogram(
                df_raw, x='Contract', color='Churn', barmode='group',
                title='Churn Distribution by Contract Type',
                color_discrete_map={'No': '#38bdf8', 'Yes': '#f87171'}
            )
            fig_contract.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#f8fafc')
            st.plotly_chart(fig_contract, use_container_width=True)

        chart_col3, chart_col4 = st.columns(2)
        with chart_col3:
            fig_tenure = px.box(
                df_raw, x='Churn', y='tenure', color='Churn',
                title='Tenure Distribution vs Churn Status',
                color_discrete_map={'No': '#10b981', 'Yes': '#ef4444'}
            )
            fig_tenure.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#f8fafc')
            st.plotly_chart(fig_tenure, use_container_width=True)

        with chart_col4:
            fig_internet = px.histogram(
                df_raw, x='InternetService', color='Churn', barmode='group',
                title='Churn by Internet Service Type',
                color_discrete_map={'No': '#818cf8', 'Yes': '#ef4444'}
            )
            fig_internet.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#f8fafc')
            st.plotly_chart(fig_internet, use_container_width=True)


# ---------------------------------------------------------
# PAGE 2: SINGLE CUSTOMER PREDICTOR
# ---------------------------------------------------------
elif page == "🎯 Single Customer Predictor":
    st.subheader("🎯 Single Customer Churn Risk Prediction")
    st.write("Fill in customer attributes below to compute real-time churn risk score and generate retention actions.")

    with st.form("customer_input_form"):
        col_a, col_b, col_c = st.columns(3)

        with col_a:
            st.markdown("##### 👤 Demographics & Tenure")
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior_citizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            partner = st.selectbox("Has Partner", ["Yes", "No"])
            dependents = st.selectbox("Has Dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (Months)", min_value=1, max_value=72, value=12)

        with col_b:
            st.markdown("##### 🌐 Services Subscribed")
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
            internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
            tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])

        with col_c:
            st.markdown("##### 💳 Billing & Contract")
            contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment_method = st.selectbox("Payment Method", [
                "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
            ])
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=18.0, max_value=150.0, value=75.0, step=1.0)
            total_charges = st.number_input("Total Charges ($)", min_value=18.0, max_value=10000.0, value=float(tenure * monthly_charges), step=10.0)

        # Unselected add-on defaults
        online_backup = "No" if internet_service != "No" else "No internet service"
        device_protection = "No" if internet_service != "No" else "No internet service"
        streaming_tv = "No" if internet_service != "No" else "No internet service"
        streaming_movies = "No" if internet_service != "No" else "No internet service"

        submit_btn = st.form_submit_button("⚡ Predict Churn Risk", use_container_width=True)

    if submit_btn:
        customer_dict = {
            'gender': gender,
            'SeniorCitizen': senior_citizen,
            'Partner': partner,
            'Dependents': dependents,
            'tenure': tenure,
            'PhoneService': phone_service,
            'MultipleLines': multiple_lines,
            'InternetService': internet_service,
            'OnlineSecurity': online_security,
            'OnlineBackup': online_backup,
            'DeviceProtection': device_protection,
            'TechSupport': tech_support,
            'StreamingTV': streaming_tv,
            'StreamingMovies': streaming_movies,
            'Contract': contract,
            'PaperlessBilling': paperless_billing,
            'PaymentMethod': payment_method,
            'MonthlyCharges': monthly_charges,
            'TotalCharges': total_charges
        }

        res = predict_customer_churn(customer_dict, model, scaler, feature_names)

        st.markdown("---")
        res_col1, res_col2 = st.columns([1, 1])

        with res_col1:
            st.markdown("### 📈 Churn Probability Gauge")
            prob_percent = res['churn_probability'] * 100

            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob_percent,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Churn Risk Probability (%)", 'font': {'color': '#f8fafc', 'size': 18}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#cbd5e1"},
                    'bar': {'color': "#ef4444" if prob_percent > 65 else "#fbbf24" if prob_percent > 30 else "#22c55e"},
                    'bgcolor': "rgba(30, 41, 59, 0.8)",
                    'borderwidth': 2,
                    'bordercolor': "rgba(255, 255, 255, 0.2)",
                    'steps': [
                        {'range': [0, 30], 'color': 'rgba(34, 197, 94, 0.2)'},
                        {'range': [30, 65], 'color': 'rgba(245, 158, 11, 0.2)'},
                        {'range': [65, 100], 'color': 'rgba(239, 68, 68, 0.2)'}
                    ]
                }
            ))
            fig_gauge.update_layout(paper_bgcolor='rgba(0,0,0,0)', font={'color': "#f8fafc"})
            st.plotly_chart(fig_gauge, use_container_width=True)

        with res_col2:
            st.markdown("### 🛡️ Prediction Summary")
            risk_class = "risk-high" if res['risk_level'] == "High" else "risk-medium" if res['risk_level'] == "Medium" else "risk-low"
            
            st.markdown(f"""
            - **Churn Probability**: <span style="font-size:1.4rem; font-weight:bold;">{res['churn_score_percentage']}</span>
            - **Predicted Status**: **{'Will Churn (Yes)' if res['churn_prediction'] == 'Yes' else 'Will Retain (No)'}**
            - **Risk Tier**: <span class="{risk_class}">{res['risk_level']} Risk</span>
            """, unsafe_allow_html=True)

            st.markdown("<br>#### 💡 Targeted Retention Strategy")
            for rec in res['recommendations']:
                st.markdown(f"""<div class="rec-box">🎯 {rec}</div>""", unsafe_allow_html=True)


# ---------------------------------------------------------
# PAGE 3: BATCH PREDICTION
# ---------------------------------------------------------
elif page == "📁 Batch Prediction":
    st.subheader("📁 Bulk Customer Batch Prediction")
    st.write("Upload a CSV file containing multiple customer records to score churn risk in batch.")

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.write(f"Uploaded `{len(batch_df)}` rows. Sample preview:")
        st.dataframe(batch_df.head(5), use_container_width=True)

        if st.button("🚀 Run Batch Prediction", use_container_width=True):
            with st.spinner("Processing batch predictions..."):
                results = predict_customer_churn(batch_df, model, scaler, feature_names)
                
                batch_res_df = batch_df.copy()
                batch_res_df['Predicted_Churn'] = [r['churn_prediction'] for r in results]
                batch_res_df['Churn_Probability'] = [r['churn_probability'] for r in results]
                batch_res_df['Risk_Level'] = [r['risk_level'] for r in results]

                st.success("Batch Prediction Completed!")
                
                col_b1, col_b2, col_b3 = st.columns(3)
                high_risk_cnt = (batch_res_df['Risk_Level'] == 'High').sum()
                med_risk_cnt = (batch_res_df['Risk_Level'] == 'Medium').sum()
                low_risk_cnt = (batch_res_df['Risk_Level'] == 'Low').sum()

                col_b1.metric("High Risk Customers", high_risk_cnt, delta=f"{high_risk_cnt/len(batch_res_df)*100:.1f}%")
                col_b2.metric("Medium Risk Customers", med_risk_cnt)
                col_b3.metric("Low Risk Customers", low_risk_cnt)

                st.dataframe(batch_res_df.head(10), use_container_width=True)

                # Export CSV
                csv_data = batch_res_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Churn Risk Predictions CSV",
                    data=csv_data,
                    file_name="churn_predictions_results.csv",
                    mime="text/csv"
                )


# ---------------------------------------------------------
# PAGE 4: MODEL INSIGHTS
# ---------------------------------------------------------
elif page == "📈 Model Insights":
    st.subheader("📈 Model Performance & Feature Insights")
    
    st.markdown("#### 🏆 Benchmark Classification Models Comparison")
    if metrics_data and 'all_models' in metrics_data:
        models_df = pd.DataFrame(metrics_data['all_models'])
        st.dataframe(models_df[['model_name', 'accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']], use_container_width=True)

        fig_compare = px.bar(
            models_df, x='model_name', y=['accuracy', 'recall', 'f1_score', 'roc_auc'],
            barmode='group', title='Model Performance Metrics Comparison',
            color_discrete_sequence=['#38bdf8', '#ef4444', '#fbbf24', '#818cf8']
        )
        fig_compare.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#f8fafc')
        st.plotly_chart(fig_compare, use_container_width=True)

    st.markdown("<br>#### 🔑 Feature Importance Scores")
    if fi_df is not None:
        fig_fi = px.bar(
            fi_df.head(15), x='Importance', y='Feature', orientation='h',
            title='Top 15 Predictive Features for Customer Churn',
            color='Importance', color_continuous_scale='Viridis'
        )
        fig_fi.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#f8fafc', yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig_fi, use_container_width=True)

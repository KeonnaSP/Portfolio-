import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import os
import sys

# Try to import required libraries
try:
    import joblib
    import xgboost as xgb
    from sklearn.preprocessing import LabelEncoder
    DEPENDENCIES_AVAILABLE = True
except ImportError as e:
    DEPENDENCIES_AVAILABLE = False
    missing_module = str(e).split("'")[1]
    st.error(f"""
    **Missing Dependency: {missing_module}**
    
    Please install required packages:
    ```bash
    pip install xgboost scikit-learn pandas numpy joblib streamlit plotly
    ```
    
    Or install all at once:
    ```bash
    pip install -r requirements.txt
    ```
    """)
    st.stop()

# Page configuration
st.set_page_config(
    page_title="AI Transparency Companion",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
    .decision-approved {
        color: #28a745;
        font-weight: bold;
        font-size: 2rem;
    }
    .decision-rejected {
        color: #dc3545;
        font-weight: bold;
        font-size: 2rem;
    }
    .explanation-box {
        background-color: #e8f4f8;
        padding: 1rem;
        border-left: 4px solid #1f77b4;
        border-radius: 0.3rem;
        margin: 1rem 0;
    }
    .stButton>button {
        width: 100%;
        background-color: #667eea;
        color: white;
        font-weight: bold;
        padding: 0.75rem;
        border-radius: 0.5rem;
        border: none;
        font-size: 1.1rem;
    }
    .stButton>button:hover {
        background-color: #764ba2;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# CONSTANTS
# ============================================================================

COLUMN_NAMES = [
    'checking_account_status', 'duration_months', 'credit_history', 'purpose',
    'credit_amount', 'savings_account', 'employment_since', 'installment_rate',
    'personal_status_sex', 'other_debtors', 'residence_since', 'property',
    'age', 'other_installment_plans', 'housing', 'existing_credits',
    'job', 'num_dependents', 'telephone', 'foreign_worker'
]

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

@st.cache_resource
def load_trained_model():
    """Load ONLY pre-trained model - NO TRAINING HERE"""
    model_path = 'credit_model.pkl'
    
    if not os.path.exists(model_path):
        st.error(f"""
        **Model file not found: {model_path}**
        
        Please train the model first:
        
        1. Run the training script:
        ```bash
        python fixed_credit_model.py
        ```
        
        2. Add this at the end of fixed_credit_model.py (before the return statement):
        ```python
        import joblib
        joblib.dump(model, 'credit_model.pkl')
        print("Model saved to credit_model.pkl")
        ```
        
        3. Run training again to generate the .pkl file
        
        4. Then come back and run: streamlit run app.py
        """)
        return None
    
    try:
        model = joblib.load(model_path)
        st.success(f"Model loaded successfully from {model_path}")
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

def generate_simple_explanation(features, feature_names, prediction, prediction_proba):
    """Generate explanation without SHAP (for standalone use)"""
    
    decision = "APPROVED" if prediction == 0 else "REJECTED"
    confidence = prediction_proba[0] if prediction == 0 else prediction_proba[1]
    
    explanation = f"### Decision: {decision}\n"
    explanation += f"**Confidence:** {confidence*100:.1f}%\n\n"
    explanation += "#### Key Application Details:\n\n"
    
    # Feature mappings for readable output
    feature_info = {
        'checking_account_status': ['< 0 DM', '0-200 DM', '200+ DM', 'No Account'],
        'savings_account': ['< 100 DM', '100-500 DM', '500-1000 DM', '1000+ DM', 'Unknown'],
        'employment_since': ['Unemployed', '< 1 year', '1-4 years', '4-7 years', '7+ years'],
        'credit_history': ['No Credits', 'All Paid', 'Existing Paid', 'Delayed', 'Critical'],
        'property': ['Real Estate', 'Savings/Insurance', 'Car/Other', 'Unknown'],
        'job': ['Unemployed/Unskilled', 'Unskilled', 'Skilled', 'Management']
    }
    
    # Highlight important features
    important_indices = [0, 1, 4, 5, 6, 12]  # checking, duration, amount, savings, employment, age
    
    for idx in important_indices:
        if idx < len(features):
            feat_name = feature_names[idx]
            feat_val = features[idx]
            
            # Format the value
            if feat_name in feature_info and int(feat_val) < len(feature_info[feat_name]):
                display_val = feature_info[feat_name][int(feat_val)]
            else:
                display_val = f"{feat_val:.0f}" if feat_val > 10 else f"{feat_val:.2f}"
            
            friendly_name = feat_name.replace('_', ' ').title()
            explanation += f"- **{friendly_name}**: {display_val}\n"
    
    explanation += f"\n*Based on historical data and {len(feature_names)} features*"
    
    return explanation

def create_feature_importance_plot(model, feature_names):
    """Create feature importance visualization"""
    importance = model.feature_importances_
    top_n = 10
    indices = np.argsort(importance)[-top_n:][::-1]
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=importance[indices],
        y=[feature_names[i] for i in indices],
        orientation='h',
        marker=dict(
            color=importance[indices],
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Importance")
        ),
        text=[f"{importance[i]:.3f}" for i in indices],
        textposition='outside'
    ))
    
    fig.update_layout(
        title="Top 10 Most Important Features",
        xaxis_title="Importance Score",
        yaxis_title="Features",
        height=450,
        showlegend=False,
        plot_bgcolor='white',
        paper_bgcolor='white'
    )
    
    return fig


# MAIN APP
def main():
    # Header
    st.markdown('<div class="main-header">🤖 AI Transparency Companion</div>', 
                unsafe_allow_html=True)
    st.markdown("### Credit Risk Prediction with Explainable AI")
    st.markdown("*Understanding AI decisions through transparent explanations*")
    st.markdown("---")
    
    # Load model (NOT TRAINING - JUST LOADING!)
    model = load_trained_model()
    
    if model is None:
        st.stop()
    
    # Sidebar for input
    st.sidebar.header("📝 Loan Application Details")
    
    with st.sidebar:
        st.markdown("### Enter Applicant Information")
        
        # Create input form
        with st.form("prediction_form"):
            st.subheader("💰 Financial Status")
            checking_account = st.selectbox(
                "Checking Account Status",
                ["< 0 DM (Overdrawn)", "0-200 DM", "200+ DM", "No Account"],
                index=1,
                help="Current balance in checking account"
            )
            
            credit_amount = st.number_input(
                "Credit Amount (DM)", 
                min_value=250, 
                max_value=20000, 
                value=5000, 
                step=100,
                help="Amount of credit requested"
            )
            
            savings = st.selectbox(
                "Savings Account/Bonds",
                ["< 100 DM", "100-500 DM", "500-1000 DM", "1000+ DM", "Unknown"],
                index=2,
                help="Current savings balance"
            )
            
            property_own = st.selectbox(
                "Property",
                ["Real Estate", "Savings/Insurance", "Car or Other", "None"],
                index=0
            )
            
            st.subheader("👔 Employment & Personal")
            duration = st.slider(
                "Loan Duration (months)", 
                6, 72, 24,
                help="Repayment period in months"
            )
            
            employment = st.selectbox(
                "Employment Duration",
                ["Unemployed", "< 1 year", "1-4 years", "4-7 years", "7+ years"],
                index=3
            )
            
            age = st.number_input(
                "Age", 
                min_value=18, 
                max_value=100, 
                value=35,
                help="Applicant age in years"
            )
            
            job = st.selectbox(
                "Job Type",
                ["Unemployed/Unskilled Non-resident", "Unskilled Resident", 
                 "Skilled Employee", "Management/Self-employed"],
                index=2
            )
            
            st.subheader("🎯 Loan Details")
            purpose = st.selectbox(
                "Purpose",
                ["New Car", "Used Car", "Furniture/Equipment", "Radio/Television", 
                 "Domestic Appliances", "Repairs", "Education", "Retraining", 
                 "Business", "Other"],
                index=0
            )
            
            credit_history = st.selectbox(
                "Credit History",
                ["No Credits/All Paid", "All Credits Paid", "Existing Credits Paid",
                 "Delayed Payment", "Critical Account"],
                index=2
            )
            
            installment_rate = st.slider(
                "Installment Rate (% of disposable income)", 
                1, 4, 2,
                help="Percentage of monthly income for repayment"
            )
            
            other_debtors = st.selectbox(
                "Other Debtors/Guarantors",
                ["None", "Co-applicant", "Guarantor"],
                index=0
            )
            
            st.subheader("🏠 Additional Information")
            housing = st.selectbox(
                "Housing",
                ["Rent", "Own", "Free"],
                index=1
            )
            
            existing_credits = st.number_input(
                "Number of Existing Credits",
                min_value=1,
                max_value=4,
                value=1
            )
            
            telephone = st.selectbox(
                "Telephone",
                ["No", "Yes (registered)"],
                index=1
            )
            
            foreign_worker = st.selectbox(
                "Foreign Worker",
                ["No", "Yes"],
                index=0
            )
            
            # Submit button
            predict_button = st.form_submit_button(
                "🔮 Predict Credit Risk", 
                use_container_width=True
            )
    
    # Main content area
    if predict_button:
        # Map inputs to encoded values
        checking_map = {"< 0 DM (Overdrawn)": 0, "0-200 DM": 1, "200+ DM": 2, "No Account": 3}
        savings_map = {"< 100 DM": 0, "100-500 DM": 1, "500-1000 DM": 2, "1000+ DM": 3, "Unknown": 4}
        employment_map = {"Unemployed": 0, "< 1 year": 1, "1-4 years": 2, "4-7 years": 3, "7+ years": 4}
        purpose_map = {"New Car": 0, "Used Car": 1, "Furniture/Equipment": 2, "Radio/Television": 3,
                      "Domestic Appliances": 4, "Repairs": 5, "Education": 6, "Retraining": 8,
                      "Business": 9, "Other": 10}
        property_map = {"Real Estate": 0, "Savings/Insurance": 1, "Car or Other": 2, "None": 3}
        credit_history_map = {"No Credits/All Paid": 0, "All Credits Paid": 1, "Existing Credits Paid": 2,
                             "Delayed Payment": 3, "Critical Account": 4}
        job_map = {"Unemployed/Unskilled Non-resident": 0, "Unskilled Resident": 1,
                  "Skilled Employee": 2, "Management/Self-employed": 3}
        housing_map = {"Rent": 0, "Own": 1, "Free": 2}
        other_debtors_map = {"None": 0, "Co-applicant": 1, "Guarantor": 2}
        
        # Create feature vector (matching the order in COLUMN_NAMES)
        features = np.array([[
            checking_map[checking_account],
            duration,
            credit_history_map[credit_history],
            purpose_map[purpose],
            credit_amount,
            savings_map[savings],
            employment_map[employment],
            installment_rate,
            2,  # personal_status_sex (default: male single)
            other_debtors_map[other_debtors],
            4,  # residence_since (default: 4 years)
            property_map[property_own],
            age,
            2,  # other_installment_plans (default: None)
            housing_map[housing],
            existing_credits,
            job_map[job],
            1,  # num_dependents (default: 1)
            1 if telephone == "Yes (registered)" else 0,
            1 if foreign_worker == "Yes" else 0
        ]])
        
        # Make prediction
        prediction = model.predict(features)[0]
        prediction_proba = model.predict_proba(features)[0]
        
        # Display results
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("📊 Prediction Results")
            
            # Decision card
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            if prediction == 0:
                st.markdown(f'<p class="decision-approved">APPROVED</p>', unsafe_allow_html=True)
                st.success(f"**Confidence:** {prediction_proba[0]*100:.1f}%")
                st.metric("Risk Level", "Low", delta="Good Credit", delta_color="normal")
            else:
                st.markdown(f'<p class="decision-rejected">REJECTED</p>', unsafe_allow_html=True)
                st.error(f"**Risk Level:** {prediction_proba[1]*100:.1f}%")
                st.metric("Risk Level", "High", delta="Bad Credit", delta_color="inverse")
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Generate explanation
            st.markdown("### 📝 Decision Rationale")
            explanation = generate_simple_explanation(
                features[0], 
                COLUMN_NAMES, 
                prediction, 
                prediction_proba
            )
            st.markdown(f'<div class="explanation-box">{explanation}</div>', 
                      unsafe_allow_html=True)
        
        with col2:
            st.subheader("🔍 Feature Importance Analysis")
            
            # Feature importance visualization
            fig = create_feature_importance_plot(model, COLUMN_NAMES)
            st.plotly_chart(fig, use_container_width=True)
            
            st.info("""
            **How to interpret:**
            - Higher scores = More important features globally
            - These show which factors the model considers most overall
            - Your specific case may differ based on individual values
            """)
        
        # What-If Analysis Section
        st.markdown("---")
        st.subheader("🎯 What-If Analysis")
        st.markdown("*Explore how changes to key features would affect the decision*")
        
        col_a, col_b, col_c = st.columns(3)
        
        with col_a:
            st.markdown("#### 💵 Credit Amount")
            st.metric("Current", f"{credit_amount:,} DM")
            new_amount = st.slider(
                "Adjust Amount (DM)",
                int(credit_amount * 0.5),
                int(credit_amount * 1.5),
                credit_amount,
                step=100,
                key="amount_slider"
            )
            
            if new_amount != credit_amount:
                new_features = features.copy()
                new_features[0, 4] = new_amount
                new_pred = model.predict(new_features)[0]
                new_proba = model.predict_proba(new_features)[0]
                
                if new_pred != prediction:
                    st.warning(f"Decision would change to: **{'APPROVED' if new_pred == 0 else 'REJECTED'}**")
                else:
                    change = (new_proba[1] - prediction_proba[1]) * 100
                    st.info(f"Risk would change by: **{change:+.1f}%**")
        
        with col_b:
            st.markdown("#### 📅 Loan Duration")
            st.metric("Current", f"{duration} months")
            new_duration = st.slider(
                "Adjust Duration (months)",
                6, 72, duration,
                key="duration_slider"
            )
            
            if new_duration != duration:
                new_features = features.copy()
                new_features[0, 1] = new_duration
                new_pred = model.predict(new_features)[0]
                new_proba = model.predict_proba(new_features)[0]
                
                if new_pred != prediction:
                    st.warning(f"Decision would change to: **{'APPROVED' if new_pred == 0 else 'REJECTED'}**")
                else:
                    change = (new_proba[1] - prediction_proba[1]) * 100
                    st.info(f"Risk would change by: **{change:+.1f}%**")
        
        with col_c:
            st.markdown("#### 👤 Age")
            st.metric("Current", f"{age} years")
            new_age = st.slider(
                "Adjust Age",
                18, 75, age,
                key="age_slider"
            )
            
            if new_age != age:
                new_features = features.copy()
                new_features[0, 12] = new_age
                new_pred = model.predict(new_features)[0]
                new_proba = model.predict_proba(new_features)[0]
                
                if new_pred != prediction:
                    st.warning(f"⚠️ Decision would change to: **{'APPROVED' if new_pred == 0 else 'REJECTED'}**")
                else:
                    change = (new_proba[1] - prediction_proba[1]) * 100
                    st.info(f"Risk would change by: **{change:+.1f}%**")
    
    else:
        # Show welcome message
        st.info("Please fill out the loan application form in the sidebar and click **Predict Credit Risk** to get started.")
        
        # Show model performance metrics
        st.subheader("📈 Model Performance Metrics")
        st.markdown("*Results from test set (150 samples)*")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("ROC-AUC", "0.8273", delta="Excellent ✓", help="Area Under ROC Curve - Measures discrimination")
        with col2:
            st.metric("F1 Score", "0.5979", delta="Good ✓", help="Harmonic mean of precision and recall")
        with col3:
            st.metric("Precision", "55.77%", help="Of predicted bad credits, 56% are actually bad")
        with col4:
            st.metric("Recall", "64.44%", help="Model catches 64% of actual bad credits")
        
        # Show feature importance
        st.subheader("🎯 Top Features Used by Model")
        st.markdown("*Global feature importance from training*")
        
        fig = create_feature_importance_plot(model, COLUMN_NAMES)
        st.plotly_chart(fig, use_container_width=True)
    
    # Footer with model information
    st.markdown("---")
    with st.expander("ℹ️ Model Information & Fairness Notes"):
        col_i1, col_i2 = st.columns(2)
        
        with col_i1:
            st.markdown("""
            **Model Details:**
            - **Algorithm**: XGBoost (Gradient Boosted Trees)
            - **Dataset**: UCI German Credit (1,000 samples, 20 features)
            - **Training**: Stratified split (70/15/15)
            - **Performance**: ROC-AUC 0.8273, F1 0.5979
            - **Cost-Sensitive**: 5:1 penalty for approving bad credits
            
            **Key Features:**
            - Checking account status (most important)
            - Loan duration
            - Savings account
            - Credit amount
            - Credit history
            """)
        
        with col_i2:
            st.markdown("""
            **Fairness Considerations:**
            - Model trained on historical data (1990s Germany)
            - May not reflect current lending practices
            - Potential biases in original dataset
            - **NOT for actual lending decisions**
            
            **Cost Matrix:**
            - Approving bad credit: Cost = 5
            - Rejecting good credit: Cost = 1
            
            **Educational Purpose:**
            This is a demonstration of explainable AI techniques.
            Real lending decisions require regulatory compliance,
            fairness audits, and human oversight.
            """)
        
        st.markdown("""
        ---
        **References:**
        - Dataset: UCI Machine Learning Repository (Hofmann, 1994)
        - Model: XGBoost (Chen & Guestrin, 2016)
        - Explainability: SHAP (Lundberg & Lee, 2017), LIME (Ribeiro et al., 2016)
        """)

if __name__ == "__main__":
    main()
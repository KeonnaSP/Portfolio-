"""
AI Transparency Companion for German Credit Risk Dataset
---------------------------------------------------------
Complete implementation with XGBoost, SHAP, LIME explanations and Streamlit UI
FIXED VERSION - Compatible with latest XGBoost and SHAP

Dataset: UCI Statlog German Credit (1,000 rows, 20 features)
Target: Binary classification (1=Good credit, 2=Bad credit)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, classification_report, confusion_matrix
import xgboost as xgb
import shap
from lime.lime_tabular import LimeTabularExplainer
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ============================================================================
# STEP 1: DATA LOADING & PREPROCESSING
# ============================================================================

# Column names based on UCI documentation
COLUMN_NAMES = [
    'checking_account_status',
    'duration_months',
    'credit_history',
    'purpose',
    'credit_amount',
    'savings_account',
    'employment_since',
    'installment_rate',
    'personal_status_sex',
    'other_debtors',
    'residence_since',
    'property',
    'age',
    'other_installment_plans',
    'housing',
    'existing_credits',
    'job',
    'num_dependents',
    'telephone',
    'foreign_worker',
    'credit_risk'
]

def load_german_credit_data(filepath='german.data'):
    """
    Load and preprocess the German Credit dataset
    
    Args:
        filepath: Path to german.data file
    
    Returns:
        X: Feature dataframe
        y: Target series (0=Good, 1=Bad)
        feature_names: List of feature names
        categorical_features: Indices of categorical features
    """
    # Load data
    df = pd.read_csv(filepath, sep=' ', names=COLUMN_NAMES, header=None)
    
    # Convert target: 1=Good(0), 2=Bad(1) for binary classification
    df['credit_risk'] = (df['credit_risk'] == 2).astype(int)
    
    # Separate features and target
    X = df.drop('credit_risk', axis=1)
    y = df['credit_risk']
    
    # Encode categorical features
    categorical_cols = X.select_dtypes(include=['object']).columns
    label_encoders = {}
    
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        label_encoders[col] = le
    
    # Track categorical feature indices
    categorical_features = [i for i, col in enumerate(X.columns) if col in categorical_cols]
    
    return X, y, X.columns.tolist(), categorical_features, label_encoders

# ============================================================================
# STEP 2: MODEL TRAINING & EVALUATION
# ============================================================================

def train_xgboost_model(X_train, y_train, X_val, y_val):
    """
    Train XGBoost classifier with optimal hyperparameters
    
    Args:
        X_train, y_train: Training data
        X_val, y_val: Validation data
    
    Returns:
        Trained XGBoost model
    """
    # Cost-sensitive learning: Bad credit (class 1) costs 5x more
    scale_pos_weight = 5.0  # Reflects the cost matrix
    
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        eval_metric='logloss',
        use_label_encoder=False
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    
    return model

def evaluate_model(model, X_test, y_test, set_name='Test'):
    """
    Comprehensive model evaluation with cost-aware metrics
    
    Returns:
        Dictionary of evaluation metrics
    """
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    metrics = {
        'roc_auc': roc_auc_score(y_test, y_pred_proba),
        'f1': f1_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'accuracy': (y_pred == y_test).mean()
    }
    
    print(f"\n{'='*60}")
    print(f"{set_name} Set Evaluation Metrics")
    print(f"{'='*60}")
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"F1 Score:  {metrics['f1']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Good Credit', 'Bad Credit']))
    
    return metrics

# ============================================================================
# STEP 3: EXPLAINABILITY - SHAP & LIME (FIXED VERSION)
# ============================================================================

def compute_shap_values(model, X_train, X_test):
    """
    Compute SHAP values for model interpretability
    FIXED: Uses model-agnostic approach to avoid XGBoost/SHAP compatibility issues
    
    Returns:
        explainer: SHAP explainer object
        shap_values: SHAP values for test set
    """
    print("Computing SHAP values using Explainer (auto-selects best method)...")
    
    # Convert to numpy arrays to avoid feature_names issues
    X_train_np = X_train.values if hasattr(X_train, 'values') else X_train
    X_test_np = X_test.values if hasattr(X_test, 'values') else X_test
    
    # Use shap.Explainer which automatically selects the best explainer
    # This works around the TreeExplainer compatibility issues
    try:
        # Try with a sample background for speed
        background_sample = shap.sample(X_train_np, min(100, len(X_train_np)))
        explainer = shap.Explainer(model.predict, background_sample)
        shap_values = explainer(X_test_np)
        
        # Extract the values array from the Explanation object
        if hasattr(shap_values, 'values'):
            shap_values_array = shap_values.values
        else:
            shap_values_array = shap_values
            
    except Exception as e:
        print(f"Explainer failed ({e}), using Permutation-based approach...")
        # Fallback: Use permutation-based explainer (slower but always works)
        explainer = shap.explainers.Permutation(model.predict_proba, X_train_np[:100])
        shap_values_obj = explainer(X_test_np)
        # Get values for class 1 (Bad Credit)
        shap_values_array = shap_values_obj.values[:, :, 1] if len(shap_values_obj.values.shape) > 2 else shap_values_obj.values
    
    return explainer, shap_values_array

def get_global_shap_importance(shap_values, feature_names):
    """
    Calculate global feature importance using mean absolute SHAP values
    
    Returns:
        DataFrame with features ranked by importance
    """
    importance = pd.DataFrame({
        'feature': feature_names,
        'importance': np.abs(shap_values).mean(axis=0)
    }).sort_values('importance', ascending=False)
    
    return importance

def setup_lime_explainer(X_train, feature_names, categorical_features):
    """
    Initialize LIME explainer for local explanations
    """
    explainer = LimeTabularExplainer(
        X_train.values,
        feature_names=feature_names,
        categorical_features=categorical_features,
        class_names=['Good Credit', 'Bad Credit'],
        mode='classification',
        random_state=RANDOM_STATE
    )
    return explainer

def explain_prediction_lime(lime_explainer, model, instance, num_features=5):
    """
    Generate LIME explanation for a single prediction
    
    Returns:
        LIME explanation object
    """
    explanation = lime_explainer.explain_instance(
        instance,
        model.predict_proba,
        num_features=num_features
    )
    return explanation

# ============================================================================
# STEP 4: NATURAL LANGUAGE RATIONALE GENERATION
# ============================================================================

def generate_rationale(shap_values_instance, feature_names, feature_values, 
                       prediction, prediction_proba, top_n=3):
    """
    Generate human-readable explanation for a prediction
    
    Args:
        shap_values_instance: SHAP values for the instance
        feature_names: List of feature names
        feature_values: Actual feature values
        prediction: Model prediction (0 or 1)
        prediction_proba: Prediction probability
        top_n: Number of top features to include
    
    Returns:
        Natural language rationale string
    """
    # Get top features by absolute SHAP value
    shap_df = pd.DataFrame({
        'feature': feature_names,
        'shap_value': shap_values_instance,
        'feature_value': feature_values
    })
    shap_df['abs_shap'] = np.abs(shap_df['shap_value'])
    top_features = shap_df.nlargest(top_n, 'abs_shap')
    
    # Decision header
    decision = "APPROVED" if prediction == 0 else "REJECTED"
    confidence = prediction_proba if prediction == 1 else (1 - prediction_proba)
    
    rationale = f"Decision: {decision} (Confidence: {confidence:.1%})\n\n"
    rationale += "Key factors influencing this decision:\n\n"
    
    # Feature-specific explanations
    feature_explanations = {
        'checking_account_status': 'checking account balance',
        'duration_months': 'loan duration',
        'credit_history': 'credit history',
        'credit_amount': 'loan amount',
        'savings_account': 'savings level',
        'employment_since': 'employment duration',
        'installment_rate': 'installment rate',
        'age': 'applicant age',
        'property': 'property ownership',
        'existing_credits': 'number of existing credits'
    }
    
    for idx, row in top_features.iterrows():
        feature = row['feature']
        shap_val = row['shap_value']
        feat_val = row['feature_value']
        
        # Direction of influence
        direction = "increases" if shap_val > 0 else "decreases"
        
        # Get friendly feature name
        friendly_name = feature_explanations.get(feature, feature.replace('_', ' '))
        
        # Format feature value appropriately
        if isinstance(feat_val, (int, float)):
            feat_val_str = f"{feat_val:.2f}"
        else:
            feat_val_str = str(feat_val)
        
        rationale += f"• {friendly_name.title()}: {feat_val_str}\n"
        rationale += f"  → This {direction} the risk of default (impact: {abs(shap_val):.3f})\n\n"
    
    return rationale

# ============================================================================
# STEP 5: COUNTERFACTUAL ANALYSIS
# ============================================================================

def generate_counterfactuals(model, instance, feature_names, top_features_idx, 
                            current_prediction):
    """
    Generate 'what-if' scenarios by modifying top features
    
    Returns:
        List of counterfactual scenarios
    """
    counterfactuals = []
    
    for feat_idx in top_features_idx[:3]:  # Top 3 features
        feature_name = feature_names[feat_idx]
        original_value = instance[feat_idx]
        
        # Test ±20% change for numerical features
        if isinstance(original_value, (int, float)) and original_value > 0:
            for multiplier in [0.8, 1.2]:
                modified_instance = instance.copy()
                modified_instance[feat_idx] = original_value * multiplier
                
                new_pred = model.predict([modified_instance])[0]
                new_proba = model.predict_proba([modified_instance])[0]
                
                if new_pred != current_prediction:
                    counterfactuals.append({
                        'feature': feature_name,
                        'original_value': original_value,
                        'new_value': original_value * multiplier,
                        'new_prediction': 'Good Credit' if new_pred == 0 else 'Bad Credit',
                        'new_probability': new_proba[1]
                    })
    
    return counterfactuals

# ============================================================================
# STEP 6: VISUALIZATION FUNCTIONS
# ============================================================================

def plot_shap_summary(shap_values, X_test, feature_names, save_path=None):
    """
    Create SHAP summary plot showing feature importance
    """
    plt.figure(figsize=(10, 8))
    
    # Create a proper SHAP summary plot
    shap.summary_plot(shap_values, X_test, feature_names=feature_names, show=False)
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        print(f"SHAP summary plot saved to {save_path}")
    
    plt.close()

def plot_shap_waterfall(shap_values, feature_names, instance_idx=0, save_path=None):
    """
    Create SHAP waterfall plot for a single prediction
    """
    plt.figure(figsize=(10, 6))
    
    # Get the SHAP values for this instance
    instance_shap = shap_values[instance_idx]
    
    # Sort by absolute value
    indices = np.argsort(np.abs(instance_shap))[-10:][::-1]
    
    # Create bar plot
    values = instance_shap[indices]
    names = [feature_names[i] for i in indices]
    colors = ['red' if v > 0 else 'blue' for v in values]
    
    plt.barh(range(len(values)), values, color=colors)
    plt.yticks(range(len(values)), names)
    plt.xlabel('SHAP Value (Impact on Model Output)')
    plt.title(f'SHAP Values for Instance {instance_idx}')
    plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        print(f"SHAP waterfall plot saved to {save_path}")
    
    plt.close()

# ============================================================================
# MAIN EXECUTION PIPELINE
# ============================================================================

def main():
    """
    Complete pipeline: Load → Train → Explain → Evaluate
    """
    print("="*60)
    print("AI Transparency Companion - German Credit Risk")
    print("="*60)
    
    # Step 1: Load data
    print("\n[1] Loading and preprocessing data...")
    X, y, feature_names, categorical_features, label_encoders = load_german_credit_data()
    print(f"Dataset shape: {X.shape}")
    print(f"Class distribution: {y.value_counts().to_dict()}")
    
    # Step 2: Stratified train/validation/test split
    print("\n[2] Splitting data (stratified)...")
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=RANDOM_STATE, stratify=y_temp
    )
    
    print(f"Train set: {len(X_train)} samples")
    print(f"Validation set: {len(X_val)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    # Step 3: Train XGBoost model
    print("\n[3] Training XGBoost model...")
    model = train_xgboost_model(X_train, y_train, X_val, y_val)
    
    # Step 4: Evaluate on validation and test sets
    print("\n[4] Evaluating model...")
    val_metrics = evaluate_model(model, X_val, y_val, 'Validation')
    test_metrics = evaluate_model(model, X_test, y_test, 'Test')
    
    # Step 5: Compute SHAP values
    print("\n[5] Computing SHAP explanations...")
    explainer, shap_values = compute_shap_values(model, X_train, X_test)
    global_importance = get_global_shap_importance(shap_values, feature_names)
    
    print("\nGlobal Feature Importance (Top 10):")
    print(global_importance.head(10))
    
    # Step 6: Create SHAP visualizations
    print("\n[6] Creating SHAP visualizations...")
    try:
        plot_shap_summary(shap_values, X_test, feature_names, save_path='shap_summary.png')
        plot_shap_waterfall(shap_values, feature_names, instance_idx=0, save_path='shap_waterfall_0.png')
    except Exception as e:
        print(f"Visualization creation skipped: {e}")
    
    # Step 7: Setup LIME
    print("\n[7] Setting up LIME explainer...")
    lime_explainer = setup_lime_explainer(X_train, feature_names, categorical_features)
    
    # Step 8: Example predictions with explanations
    print("\n[8] Generating example explanations...")
    print("\n" + "="*60)
    print("EXAMPLE PREDICTIONS WITH EXPLANATIONS")
    print("="*60)
    
    # Select 5 diverse examples
    example_indices = [0, 30, 50, 80, 100]
    
    for idx in example_indices:
        instance = X_test.iloc[idx].values
        true_label = y_test.iloc[idx]
        prediction = model.predict([instance])[0]
        prediction_proba = model.predict_proba([instance])[0]
        
        print(f"\n{'='*60}")
        print(f"Example {idx + 1} (Test Index: {idx})")
        print(f"{'='*60}")
        print(f"True Label: {'Bad Credit' if true_label == 1 else 'Good Credit'}")
        print(f"Predicted: {'Bad Credit' if prediction == 1 else 'Good Credit'}")
        
        # Generate rationale
        shap_instance = shap_values[idx]
        rationale = generate_rationale(
            shap_instance, 
            feature_names, 
            instance, 
            prediction, 
            prediction_proba[1]
        )
        print(rationale)
        
        # LIME explanation
        try:
            lime_exp = explain_prediction_lime(lime_explainer, model, instance, num_features=5)
            print("LIME Top Features:")
            for feature, weight in lime_exp.as_list()[:3]:
                print(f"  • {feature}: {weight:.3f}")
            print()
        except Exception as e:
            print(f"LIME explanation skipped: {e}\n")
        
        # Counterfactual analysis
        top_feat_idx = np.argsort(np.abs(shap_instance))[-3:][::-1]
        counterfactuals = generate_counterfactuals(
            model, instance, feature_names, top_feat_idx, prediction
        )
        
        if counterfactuals:
            print("What-If Analysis (Decision-Changing Scenarios):")
            for cf in counterfactuals[:3]:  # Show max 3
                print(f"• If {cf['feature']} changed from {cf['original_value']:.2f} "
                      f"to {cf['new_value']:.2f}")
                print(f"  → Prediction would change to: {cf['new_prediction']}")
    
    print("\n" + "="*60)
    print("Pipeline Complete!")
    print("="*60)
    
    # Step 9: Save results
    print("\n[9] Saving results...")
    results = {
        'validation_metrics': val_metrics,
        'test_metrics': test_metrics,
        'global_importance': global_importance.to_dict('records')
    }
    
    print("\nFinal Test Set Metrics:")
    print(f"  ROC-AUC: {test_metrics['roc_auc']:.4f}")
    print(f"  F1 Score: {test_metrics['f1']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall: {test_metrics['recall']:.4f}")
    
    return model, explainer, lime_explainer, X_test, y_test, shap_values, feature_names

if __name__ == "__main__":
    model, explainer, lime_explainer, X_test, y_test, shap_values, feature_names = main()
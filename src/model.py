"""
Churn Prediction Model
Random Forest classifier with feature importance analysis
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, confusion_matrix, classification_report
)
import json

def load_enriched_data(filepath: str = "data/processed/enriched_churn_data.csv") -> pd.DataFrame:
    """Load the enriched customer dataset."""
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} customer records with {len(df.columns)} features")
    return df

def prepare_features(df: pd.DataFrame) -> tuple:
    """Prepare features for model training."""
    
    # Select features for modeling
    feature_columns = [
        'credit_score', 'age', 'tenure', 'balance', 'products_number',
        'credit_card', 'active_member', 'estimated_salary',
        'transactions_30d', 'is_dormant', 'avg_transaction_amount',
        'declined_transactions_90d', 'has_multiple_declines',
        'app_logins_weekly', 'uses_mobile_deposit', 'uses_bill_pay',
        'has_direct_deposit', 'feature_adoption_score', 'is_feature_non_adopter',
        'support_tickets_90d', 'high_support_contact', 'is_high_value',
        'investment_interest_shown'
    ]
    
    # Encode categorical variables
    le_country = LabelEncoder()
    le_gender = LabelEncoder()
    
    df_model = df.copy()
    df_model['country_encoded'] = le_country.fit_transform(df['country'])
    df_model['gender_encoded'] = le_gender.fit_transform(df['gender'])
    
    feature_columns.extend(['country_encoded', 'gender_encoded'])
    
    X = df_model[feature_columns]
    y = df['churn']
    
    return X, y, feature_columns

def train_model(X: pd.DataFrame, y: pd.Series) -> tuple:
    """Train Random Forest classifier."""
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    
    print(f"Training set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    # Train model
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        class_weight='balanced'
    )
    
    model.fit(X_train, y_train)
    
    return model, X_train, X_test, y_train, y_test

def evaluate_model(model, X_test, y_test) -> dict:
    """Evaluate model performance."""
    
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'auc_roc': roc_auc_score(y_test, y_prob)
    }
    
    print("\n" + "=" * 50)
    print("Model Performance")
    print("=" * 50)
    print(f"Accuracy:  {metrics['accuracy']:.3f}")
    print(f"Precision: {metrics['precision']:.3f}")
    print(f"Recall:    {metrics['recall']:.3f}")
    print(f"F1 Score:  {metrics['f1_score']:.3f}")
    print(f"AUC-ROC:   {metrics['auc_roc']:.3f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Retained', 'Churned']))
    
    return metrics

def get_feature_importance(model, feature_columns: list) -> pd.DataFrame:
    """Extract and rank feature importance."""
    
    importance_df = pd.DataFrame({
        'feature': feature_columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n" + "=" * 50)
    print("Top 10 Churn Risk Factors")
    print("=" * 50)
    for i, row in importance_df.head(10).iterrows():
        print(f"{row['feature']:30s} {row['importance']:.4f}")
    
    return importance_df

def generate_predictions(model, df: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """Generate churn predictions for all customers."""
    
    # Predict probabilities
    df['churn_probability'] = model.predict_proba(X)[:, 1]
    df['predicted_churn'] = model.predict(X)
    
    # Assign risk segments based on probability
    df['ml_risk_tier'] = pd.cut(
        df['churn_probability'],
        bins=[0, 0.3, 0.6, 1.0],
        labels=['Low', 'Medium', 'High']
    )
    
    # Identify intervention segment
    conditions = [
        df['is_dormant'] == 1,
        df['has_multiple_declines'] == 1,
        df['is_feature_non_adopter'] == 1,
        (df['is_high_value'] == 1) & (df['churn_probability'] > 0.5)
    ]
    choices = ['Dormant User', 'Declined Transactions', 'Feature Non-Adopter', 'High-Value At-Risk']
    df['primary_intervention_segment'] = np.select(conditions, choices, default='General')
    
    return df

def save_model_outputs(df: pd.DataFrame, importance_df: pd.DataFrame, metrics: dict):
    """Save model outputs for dashboard consumption."""
    
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save predictions
    df.to_csv(output_dir / "customer_predictions.csv", index=False)
    print(f"\nSaved predictions to {output_dir / 'customer_predictions.csv'}")
    
    # Save feature importance
    importance_df.to_csv(output_dir / "feature_importance.csv", index=False)
    
    # Save metrics as JSON
    with open(output_dir / "model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    
    # Summary statistics for dashboard
    summary = {
        "total_customers": int(len(df)),
        "churned_customers": int(df['churn'].sum()),
        "churn_rate": float(df['churn'].mean()),
        "high_risk_customers": int((df['ml_risk_tier'] == 'High').sum()),
        "medium_risk_customers": int((df['ml_risk_tier'] == 'Medium').sum()),
        "low_risk_customers": int((df['ml_risk_tier'] == 'Low').sum()),
        "dormant_users": int(df['is_dormant'].sum()),
        "multiple_declines": int(df['has_multiple_declines'].sum()),
        "feature_non_adopters": int(df['is_feature_non_adopter'].sum()),
        "high_value_at_risk": int(((df['is_high_value'] == 1) & (df['churn_probability'] > 0.5)).sum())
    }
    
    # Segment distribution
    segment_dist = df['primary_intervention_segment'].value_counts().to_dict()
    summary['segment_distribution'] = segment_dist
    
    with open(output_dir / "summary_stats.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary statistics to {output_dir / 'summary_stats.json'}")

def run_model_pipeline():
    """Main function to run the complete modeling pipeline."""
    
    print("=" * 50)
    print("Customer Churn Prediction Model")
    print("=" * 50)
    
    # Load data
    df = load_enriched_data()
    
    # Prepare features
    X, y, feature_columns = prepare_features(df)
    
    # Train model
    model, X_train, X_test, y_train, y_test = train_model(X, y)
    
    # Evaluate
    metrics = evaluate_model(model, X_test, y_test)
    
    # Feature importance
    importance_df = get_feature_importance(model, feature_columns)
    
    # Generate predictions for all customers
    df = generate_predictions(model, df, X)
    
    # Save outputs
    save_model_outputs(df, importance_df, metrics)
    
    print("\n" + "=" * 50)
    print("Segment Analysis")
    print("=" * 50)
    print("\nCustomers by Intervention Segment:")
    print(df['primary_intervention_segment'].value_counts().to_string())
    
    print("\nChurn Rate by Risk Tier:")
    print(df.groupby('ml_risk_tier')['churn'].mean().to_string())
    
    return df, model, importance_df, metrics

if __name__ == "__main__":
    df, model, importance_df, metrics = run_model_pipeline()
    print("\nModel training complete!")

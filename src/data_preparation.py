"""
Data Preparation Module for Customer Churn Analysis
Loads raw bank data and enriches with synthetic behavioral data
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json

# Set seed for reproducibility
np.random.seed(42)

def load_raw_data(filepath: str = "data/raw/bank_churn.csv") -> pd.DataFrame:
    """Load the raw bank customer churn dataset."""
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} customer records")
    return df

def generate_transaction_data(df: pd.DataFrame) -> pd.DataFrame:
    """Generate synthetic transaction patterns."""
    n = len(df)
    
    # Transaction frequency (last 30 days)
    # Churned customers tend to have fewer transactions
    base_transactions = np.random.poisson(15, n)
    churn_factor = np.where(df['churn'] == 1, 0.3, 1.0)  # Churners have 70% fewer
    inactive_factor = np.where(df['active_member'] == 0, 0.5, 1.0)
    
    df['transactions_30d'] = (base_transactions * churn_factor * inactive_factor).astype(int)
    
    # Create "dormant" flag (0 transactions in 30 days)
    dormant_mask = (df['transactions_30d'] == 0) | ((df['churn'] == 1) & (np.random.random(n) > 0.4))
    df['transactions_30d'] = np.where(dormant_mask, 0, df['transactions_30d'])
    df['is_dormant'] = (df['transactions_30d'] == 0).astype(int)
    
    # Average transaction amount
    df['avg_transaction_amount'] = np.round(
        np.random.gamma(3, 50, n) * (1 + df['balance'] / 200000), 2
    )
    df.loc[df['transactions_30d'] == 0, 'avg_transaction_amount'] = 0
    
    # Total transaction volume (30 days)
    df['transaction_volume_30d'] = np.round(
        df['transactions_30d'] * df['avg_transaction_amount'], 2
    )
    
    return df

def generate_declined_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Generate declined transaction data - key churn indicator."""
    n = len(df)
    
    # Base declined rate higher for churners and low balance customers
    base_declined = np.random.poisson(0.5, n)
    
    # Low balance increases declined transactions
    low_balance_factor = np.where(df['balance'] < 30000, 2.5, 1.0)
    
    # Churners have more declined transactions
    churn_factor = np.where(df['churn'] == 1, 3.0, 1.0)
    
    df['declined_transactions_90d'] = (base_declined * low_balance_factor * churn_factor).astype(int)
    df['has_multiple_declines'] = (df['declined_transactions_90d'] >= 2).astype(int)
    
    return df

def generate_app_usage(df: pd.DataFrame) -> pd.DataFrame:
    """Generate app login and feature usage data."""
    n = len(df)
    
    # App logins per week
    base_logins = np.random.poisson(8, n)
    active_factor = np.where(df['active_member'] == 1, 1.5, 0.5)
    age_factor = np.where(df['age'] > 55, 0.6, 1.0)  # Older customers use app less
    churn_factor = np.where(df['churn'] == 1, 0.4, 1.0)
    
    df['app_logins_weekly'] = (base_logins * active_factor * age_factor * churn_factor).astype(int)
    
    # Feature adoption (binary flags)
    # Mobile deposit usage
    mobile_deposit_prob = 0.7 * np.where(df['age'] < 45, 1.2, 0.7) * np.where(df['churn'] == 0, 1.0, 0.6)
    df['uses_mobile_deposit'] = (np.random.random(n) < mobile_deposit_prob.clip(0, 1)).astype(int)
    
    # Bill pay usage
    bill_pay_prob = 0.6 * np.where(df['products_number'] >= 2, 1.3, 0.8) * np.where(df['churn'] == 0, 1.0, 0.7)
    df['uses_bill_pay'] = (np.random.random(n) < bill_pay_prob.clip(0, 1)).astype(int)
    
    # Direct deposit
    direct_deposit_prob = 0.75 * np.where(df['tenure'] > 3, 1.2, 0.8) * np.where(df['churn'] == 0, 1.0, 0.8)
    df['has_direct_deposit'] = (np.random.random(n) < direct_deposit_prob.clip(0, 1)).astype(int)
    
    # Feature adoption score (0-3)
    df['feature_adoption_score'] = df['uses_mobile_deposit'] + df['uses_bill_pay'] + df['has_direct_deposit']
    df['is_feature_non_adopter'] = (df['feature_adoption_score'] <= 1).astype(int)
    
    return df

def generate_customer_service(df: pd.DataFrame) -> pd.DataFrame:
    """Generate customer service contact data."""
    n = len(df)
    
    # Support tickets (last 90 days)
    base_tickets = np.random.poisson(1, n)
    
    # More tickets for churners (possibly frustrated customers)
    churn_factor = np.where(df['churn'] == 1, 2.5, 1.0)
    decline_factor = np.where(df['has_multiple_declines'] == 1, 1.5, 1.0)
    
    df['support_tickets_90d'] = (base_tickets * churn_factor * decline_factor).astype(int)
    df['high_support_contact'] = (df['support_tickets_90d'] >= 3).astype(int)
    
    # Last contact days ago
    df['days_since_last_contact'] = np.random.exponential(45, n).astype(int).clip(1, 365)
    
    return df

def generate_high_value_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Identify high-value customers and their specific churn reasons."""
    
    # High-value customer flag (balance > $5000 or high salary)
    df['is_high_value'] = ((df['balance'] > 50000) | (df['estimated_salary'] > 150000)).astype(int)
    
    # Investment interest indicator (synthetic)
    investment_interest_prob = 0.4 * np.where(df['is_high_value'] == 1, 1.5, 0.7)
    df['investment_interest_shown'] = (np.random.random(len(df)) < investment_interest_prob).astype(int)
    
    # High-value churners likely want investment options
    df.loc[(df['is_high_value'] == 1) & (df['churn'] == 1), 'investment_interest_shown'] = 1
    
    return df

def calculate_churn_risk_factors(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate risk factors based on behavioral patterns."""
    
    # Risk score components
    df['risk_dormancy'] = df['is_dormant'] * 30
    df['risk_declines'] = df['has_multiple_declines'] * 25
    df['risk_low_adoption'] = df['is_feature_non_adopter'] * 20
    df['risk_high_support'] = df['high_support_contact'] * 15
    df['risk_inactive'] = (1 - df['active_member']) * 10
    
    # Composite risk score
    df['manual_risk_score'] = (
        df['risk_dormancy'] + 
        df['risk_declines'] + 
        df['risk_low_adoption'] + 
        df['risk_high_support'] + 
        df['risk_inactive']
    )
    
    # Risk tier
    df['risk_tier'] = pd.cut(
        df['manual_risk_score'],
        bins=[-1, 20, 40, 100],
        labels=['Low', 'Medium', 'High']
    )
    
    return df

def prepare_data() -> pd.DataFrame:
    """Main function to prepare enriched dataset."""
    print("=" * 50)
    print("Customer Churn Data Preparation")
    print("=" * 50)
    
    # Load raw data
    df = load_raw_data()
    
    # Enrich with behavioral data
    print("\nGenerating synthetic behavioral data...")
    df = generate_transaction_data(df)
    df = generate_declined_transactions(df)
    df = generate_app_usage(df)
    df = generate_customer_service(df)
    df = generate_high_value_indicators(df)
    df = calculate_churn_risk_factors(df)
    
    # Save enriched dataset
    output_path = Path("data/processed/enriched_churn_data.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nSaved enriched dataset to {output_path}")
    
    # Summary statistics
    print("\n" + "=" * 50)
    print("Dataset Summary")
    print("=" * 50)
    print(f"Total Customers: {len(df)}")
    print(f"Churned Customers: {df['churn'].sum()} ({df['churn'].mean()*100:.1f}%)")
    print(f"Dormant Customers: {df['is_dormant'].sum()} ({df['is_dormant'].mean()*100:.1f}%)")
    print(f"Multiple Declines: {df['has_multiple_declines'].sum()} ({df['has_multiple_declines'].mean()*100:.1f}%)")
    print(f"Feature Non-Adopters: {df['is_feature_non_adopter'].sum()} ({df['is_feature_non_adopter'].mean()*100:.1f}%)")
    print(f"High-Value Customers: {df['is_high_value'].sum()} ({df['is_high_value'].mean()*100:.1f}%)")
    print(f"\nRisk Tier Distribution:")
    print(df['risk_tier'].value_counts().to_string())
    
    return df

if __name__ == "__main__":
    df = prepare_data()
    print("\nData preparation complete!")

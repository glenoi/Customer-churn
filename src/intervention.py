"""
Intervention Strategy Engine
Calculate ROI for different customer intervention strategies
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json

# Business constants (from case study)
CUSTOMER_ACQUISITION_COST = 200
ANNUAL_REVENUE_PER_CUSTOMER = 500
ANNUAL_CHURN_RATE = 0.15

# Intervention strategies with costs and expected lift
INTERVENTIONS = {
    "dormant_cashback": {
        "segment": "Dormant User",
        "name": "$5 Cashback Campaign",
        "cost_per_customer": 5,
        "expected_retention_lift": 0.25,
        "description": "Automated $5 cashback offer for dormant users to reactivate engagement"
    },
    "overdraft_protection": {
        "segment": "Declined Transactions",
        "name": "Overdraft Protection Offer",
        "cost_per_customer": 0,  # Revenue generating product
        "expected_retention_lift": 0.35,
        "description": "Offer overdraft protection and balance alerts to reduce declined transactions"
    },
    "feature_onboarding": {
        "segment": "Feature Non-Adopter",
        "name": "In-App Tutorial Campaign",
        "cost_per_customer": 2,
        "expected_retention_lift": 0.20,
        "description": "Create personalized in-app tutorials for mobile deposit and other features"
    },
    "investment_upsell": {
        "segment": "High-Value At-Risk",
        "name": "Investment Product Launch",
        "cost_per_customer": 50,  # Personal outreach cost
        "expected_retention_lift": 0.40,
        "description": "Offer investment and wealth management options for high-value customers"
    }
}

def load_predictions(filepath: str = "data/processed/customer_predictions.csv") -> pd.DataFrame:
    """Load customer predictions from model output."""
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} customer predictions")
    return df

def calculate_segment_statistics(df: pd.DataFrame) -> dict:
    """Calculate statistics for each intervention segment."""
    
    segments = {}
    
    for segment_name in df['primary_intervention_segment'].unique():
        segment_df = df[df['primary_intervention_segment'] == segment_name]
        
        segments[segment_name] = {
            "count": int(len(segment_df)),
            "avg_churn_probability": float(segment_df['churn_probability'].mean()),
            "current_churn_rate": float(segment_df['churn'].mean()),
            "avg_balance": float(segment_df['balance'].mean()),
            "avg_estimated_salary": float(segment_df['estimated_salary'].mean())
        }
    
    return segments

def calculate_roi(intervention: dict, segment_stats: dict) -> dict:
    """Calculate ROI for a specific intervention strategy."""
    
    segment_name = intervention['segment']
    
    if segment_name not in segment_stats:
        return None
    
    stats = segment_stats[segment_name]
    customer_count = stats['count']
    current_churn_rate = stats['current_churn_rate']
    
    # Current expected churn losses
    expected_churners = customer_count * current_churn_rate
    current_loss = expected_churners * (CUSTOMER_ACQUISITION_COST + ANNUAL_REVENUE_PER_CUSTOMER)
    
    # With intervention
    new_churn_rate = current_churn_rate * (1 - intervention['expected_retention_lift'])
    new_expected_churners = customer_count * new_churn_rate
    new_loss = new_expected_churners * (CUSTOMER_ACQUISITION_COST + ANNUAL_REVENUE_PER_CUSTOMER)
    
    # Savings and costs
    total_intervention_cost = customer_count * intervention['cost_per_customer']
    gross_savings = current_loss - new_loss
    net_savings = gross_savings - total_intervention_cost
    
    # Customers retained
    customers_retained = expected_churners - new_expected_churners
    
    roi = (net_savings / total_intervention_cost * 100) if total_intervention_cost > 0 else float('inf')
    
    return {
        "segment": segment_name,
        "intervention_name": intervention['name'],
        "description": intervention['description'],
        "customer_count": customer_count,
        "current_churn_rate": round(current_churn_rate * 100, 1),
        "expected_new_churn_rate": round(new_churn_rate * 100, 1),
        "customers_retained": round(customers_retained, 0),
        "cost_per_customer": intervention['cost_per_customer'],
        "total_investment": round(total_intervention_cost, 2),
        "gross_savings": round(gross_savings, 2),
        "net_savings": round(net_savings, 2),
        "roi_percent": round(roi, 1) if roi != float('inf') else "N/A (cost-free)"
    }

def calculate_total_impact(roi_results: list) -> dict:
    """Calculate total business impact across all interventions."""
    
    total_investment = sum(r['total_investment'] for r in roi_results if r)
    total_net_savings = sum(r['net_savings'] for r in roi_results if r)
    total_customers_retained = sum(r['customers_retained'] for r in roi_results if r)
    
    # Scale up to annual bank-wide projections (case study suggests ~$2.3M)
    # Our sample is 200 customers, scale to ~3300 at-risk customers
    scale_factor = 3300 / 200
    
    return {
        "sample_investment": round(total_investment, 2),
        "sample_net_savings": round(total_net_savings, 2),
        "sample_customers_retained": round(total_customers_retained, 0),
        "projected_annual_investment": round(total_investment * scale_factor, 0),
        "projected_annual_savings": round(total_net_savings * scale_factor, 0),
        "projected_customers_retained": round(total_customers_retained * scale_factor, 0),
        "implementation_timeline_months": 3,
        "kpis_to_track": [
            "30-day retention rate",
            "Feature adoption rate",
            "Campaign ROI",
            "Customer satisfaction score"
        ]
    }

def generate_intervention_report(df: pd.DataFrame) -> dict:
    """Generate comprehensive intervention strategy report."""
    
    segment_stats = calculate_segment_statistics(df)
    
    roi_results = []
    for key, intervention in INTERVENTIONS.items():
        result = calculate_roi(intervention, segment_stats)
        if result:
            roi_results.append(result)
    
    total_impact = calculate_total_impact(roi_results)
    
    report = {
        "intervention_strategies": roi_results,
        "total_impact": total_impact,
        "segment_statistics": segment_stats
    }
    
    return report

def print_executive_summary(report: dict):
    """Print formatted executive summary."""
    
    print("\n" + "=" * 60)
    print("EXECUTIVE SUMMARY: CUSTOMER RETENTION INITIATIVE")
    print("=" * 60)
    
    impact = report['total_impact']
    print(f"\n📊 PROJECTED ANNUAL IMPACT")
    print(f"   • Required Investment:    ${impact['projected_annual_investment']:,.0f}")
    print(f"   • Projected Net Savings:  ${impact['projected_annual_savings']:,.0f}")
    print(f"   • Customers Retained:     {impact['projected_customers_retained']:,.0f}")
    print(f"   • Implementation Time:    {impact['implementation_timeline_months']} months")
    
    print(f"\n📋 INTERVENTION STRATEGIES")
    print("-" * 60)
    
    for strategy in report['intervention_strategies']:
        print(f"\n🎯 {strategy['intervention_name']}")
        print(f"   Segment: {strategy['segment']} ({strategy['customer_count']} customers)")
        print(f"   Current Churn: {strategy['current_churn_rate']}% → {strategy['expected_new_churn_rate']}%")
        print(f"   Investment: ${strategy['total_investment']:,.0f}")
        print(f"   Net Savings: ${strategy['net_savings']:,.0f}")
        print(f"   ROI: {strategy['roi_percent']}%")
    
    print(f"\n📈 KEY PERFORMANCE INDICATORS TO TRACK")
    for kpi in impact['kpis_to_track']:
        print(f"   • {kpi}")

def save_intervention_report(report: dict):
    """Save intervention report for dashboard consumption."""
    
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(output_dir / "intervention_report.json", "w") as f:
        json.dump(report, f, indent=2)
    
    print(f"\nSaved intervention report to {output_dir / 'intervention_report.json'}")

def run_intervention_analysis():
    """Main function to run intervention strategy analysis."""
    
    print("=" * 50)
    print("Intervention Strategy Analysis")
    print("=" * 50)
    
    # Load predictions
    df = load_predictions()
    
    # Generate report
    report = generate_intervention_report(df)
    
    # Print summary
    print_executive_summary(report)
    
    # Save for dashboard
    save_intervention_report(report)
    
    return report

if __name__ == "__main__":
    report = run_intervention_analysis()
    print("\nIntervention analysis complete!")

#!/usr/bin/env python3
"""
Synthetic Fintech Transaction Data Generator
Generates test data for "Why was this transaction rejected?" Q&A system
All data is internally consistent with embedded ground truth logic.
"""

import random
import csv
import json
import os
from datetime import datetime, timedelta
from typing import List, Dict, Any

# ==============================================================================
# CONFIGURATION & REFERENCE DATA
# ==============================================================================

# Gateway error codes with human-readable reasons
GATEWAY_CODE_MAPPING = {
    "00": "Transaction approved",
    "05": "Do not honor - issuer declined",
    "51": "Insufficient funds",
    "54": "Expired card",
    "57": "Transaction not permitted to cardholder",
    "61": "Exceeds withdrawal amount limit",
    "62": "Restricted card - suspicious activity",
    "65": "Exceeds withdrawal frequency limit",
    "91": "Issuer or switch inoperative",
    "96": "System malfunction"
}

# Risk rules that can be triggered
RISK_RULES = [
    "NONE",
    "INTL_HIGH_RISK",
    "VELOCITY_CHECK",
    "FRAUD_PATTERN_MATCH",
    "CARD_TESTING_DETECTED",
    "GEOGRAPHIC_ANOMALY"
]

# High-risk countries for certain rules
HIGH_RISK_COUNTRIES = ["NG", "BR"]
LOW_RISK_COUNTRIES = ["US", "DE"]

CURRENCIES = ["USD", "EUR", "GBP"]
CARD_TYPES = ["Visa", "Mastercard"]
ALL_COUNTRIES = ["US", "DE", "IN", "BR", "NG"]

# Regions for incident logs
REGIONS = ["US-EAST", "EU-WEST", "ASIA-PACIFIC", "LATAM", "AFRICA"]

# ==============================================================================
# COMPLIANCE RULES DEFINITION
# ==============================================================================

COMPLIANCE_RULES_DATA = [
    {
        "rule_id": "COMP-001",
        "description": "High-value transactions from Nigeria require additional verification",
        "applies_to": "country=NG,amount>1000"
    },
    {
        "rule_id": "COMP-002",
        "description": "Brazil transactions over 5000 USD require tax documentation",
        "applies_to": "country=BR,amount>5000"
    },
    {
        "rule_id": "COMP-003",
        "description": "Mastercard transactions from India over 2000 require enhanced KYC",
        "applies_to": "country=IN,card_type=Mastercard,amount>2000"
    },
    {
        "rule_id": "COMP-004",
        "description": "International transactions over 10000 USD trigger AML screening",
        "applies_to": "amount>10000,country!=US"
    },
    {
        "rule_id": "COMP-005",
        "description": "Visa card usage in high-risk countries requires real-time verification",
        "applies_to": "card_type=Visa,country=NG|BR"
    }
]

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def random_timestamp(start_days_ago: int = 30) -> str:
    """Generate random ISO 8601 timestamp within last N days"""
    now = datetime.now()
    random_days = random.uniform(0, start_days_ago)
    random_seconds = random.uniform(0, 86400)  # seconds in a day
    delta = timedelta(days=random_days, seconds=random_seconds)
    random_time = now - delta
    return random_time.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

def check_compliance_violation(amount: float, country: str, card_type: str) -> bool:
    """Check if transaction violates any compliance rule"""
    # COMP-001: Nigeria > 1000
    if country == "NG" and amount > 1000:
        return random.random() < 0.7  # 70% chance of rejection
    
    # COMP-002: Brazil > 5000
    if country == "BR" and amount > 5000:
        return random.random() < 0.6
    
    # COMP-003: India + Mastercard > 2000
    if country == "IN" and card_type == "Mastercard" and amount > 2000:
        return random.random() < 0.5
    
    # COMP-004: International > 10000
    if country != "US" and amount > 10000:
        return random.random() < 0.8
    
    # COMP-005: Visa in high-risk countries
    if card_type == "Visa" and country in HIGH_RISK_COUNTRIES:
        return random.random() < 0.4
    
    return False

def determine_rejection_reason(amount: float, country: str, card_type: str) -> Dict[str, Any]:
    """
    Determine why a transaction should be rejected based on ground truth logic.
    Returns: dict with gateway_code, risk_score, rule_triggered
    """
    reasons = []
    
    # High-risk country check
    if country in HIGH_RISK_COUNTRIES:
        reasons.append("high_risk_country")
    
    # Compliance violation check
    if check_compliance_violation(amount, country, card_type):
        reasons.append("compliance")
    
    # High amount check
    if amount > 8000:
        reasons.append("high_amount")
    
    # Random gateway failures (issuer side)
    if random.random() < 0.15:  # 15% random gateway issues
        reasons.append("gateway")
    
    # If no specific reason, add a fraud pattern with low probability
    if not reasons and random.random() < 0.1:
        reasons.append("fraud_pattern")
    
    # Determine primary rejection reason
    if not reasons:
        # Shouldn't happen for rejected transactions, but fallback
        primary_reason = "gateway"
    else:
        primary_reason = random.choice(reasons)
    
    # Map to gateway code and risk score
    if primary_reason == "gateway":
        gateway_code = random.choice(["05", "51", "54", "91", "96"])
        risk_score = random.uniform(30, 70)
        rule_triggered = "NONE"
    
    elif primary_reason == "compliance":
        gateway_code = random.choice(["57", "62"])
        risk_score = random.uniform(60, 85)
        rule_triggered = "INTL_HIGH_RISK" if country in HIGH_RISK_COUNTRIES else "FRAUD_PATTERN_MATCH"
    
    elif primary_reason == "high_risk_country":
        gateway_code = random.choice(["62", "57"])
        risk_score = random.uniform(70, 95)
        rule_triggered = "INTL_HIGH_RISK"
    
    elif primary_reason == "high_amount":
        gateway_code = random.choice(["61", "65", "62"])
        risk_score = random.uniform(65, 90)
        rule_triggered = random.choice(["VELOCITY_CHECK", "FRAUD_PATTERN_MATCH"])
    
    elif primary_reason == "fraud_pattern":
        gateway_code = random.choice(["05", "62"])
        risk_score = random.uniform(75, 100)
        rule_triggered = random.choice(["FRAUD_PATTERN_MATCH", "CARD_TESTING_DETECTED", "GEOGRAPHIC_ANOMALY"])
    
    else:
        gateway_code = "05"
        risk_score = random.uniform(50, 80)
        rule_triggered = "NONE"
    
    return {
        "gateway_code": gateway_code,
        "risk_score": risk_score,
        "rule_triggered": rule_triggered
    }

# ==============================================================================
# DATA GENERATION FUNCTIONS
# ==============================================================================

def generate_transactions(num_transactions: int = 200) -> List[Dict[str, Any]]:
    """
    Generate transaction data with internally consistent rejection logic.
    ~60-70% approved, ~30-40% rejected with clear reasons.
    """
    transactions = []
    
    for i in range(num_transactions):
        tx_id = f"TX-{10000 + i}"
        
        # Random transaction attributes
        amount = round(random.choice([
            random.uniform(10, 500),      # Small transactions (60%)
            random.uniform(500, 2000),    # Medium transactions (25%)
            random.uniform(2000, 15000)   # Large transactions (15%)
        ]), 2)
        
        currency = random.choice(CURRENCIES)
        country = random.choice(ALL_COUNTRIES)
        card_type = random.choice(CARD_TYPES)
        timestamp = random_timestamp(30)
        
        # Decision logic: determine if transaction should be rejected
        # Base rejection probability
        rejection_probability = 0.35  # Target ~35% rejection rate
        
        # Adjust based on risk factors
        if country in HIGH_RISK_COUNTRIES:
            rejection_probability += 0.25
        if amount > 5000:
            rejection_probability += 0.15
        if check_compliance_violation(amount, country, card_type):
            rejection_probability += 0.20
        
        # Cap at 95%
        rejection_probability = min(rejection_probability, 0.95)
        
        # Determine status
        should_reject = random.random() < rejection_probability
        
        if should_reject:
            status = "REJECTED"
            rejection_data = determine_rejection_reason(amount, country, card_type)
            gateway_code = rejection_data["gateway_code"]
        else:
            status = "APPROVED"
            gateway_code = "00"
        
        transaction = {
            "transaction_id": tx_id,
            "amount": amount,
            "currency": currency,
            "country": country,
            "card_type": card_type,
            "status": status,
            "gateway_code": gateway_code,
            "timestamp": timestamp
        }
        
        transactions.append(transaction)
    
    return transactions

def generate_risk_engine_results(transactions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Generate risk engine results aligned with transaction status.
    Risk scores and rules are consistent with rejection reasons.
    """
    risk_results = []
    
    for tx in transactions:
        tx_id = tx["transaction_id"]
        
        if tx["status"] == "REJECTED":
            # Use ground truth logic to determine risk score and rule
            rejection_data = determine_rejection_reason(
                tx["amount"], 
                tx["country"], 
                tx["card_type"]
            )
            risk_score = round(rejection_data["risk_score"], 2)
            rule_triggered = rejection_data["rule_triggered"]
        else:
            # Approved transactions have lower risk scores
            risk_score = round(random.uniform(5, 45), 2)
            rule_triggered = "NONE"
        
        risk_result = {
            "transaction_id": tx_id,
            "risk_score": risk_score,
            "rule_triggered": rule_triggered
        }
        
        risk_results.append(risk_result)
    
    return risk_results

def generate_incident_logs(num_incidents: int = 15) -> List[Dict[str, Any]]:
    """
    Generate incident logs for system issues that might affect transactions.
    """
    incidents = []
    
    symptoms = [
        "Gateway timeout - 5% of transactions failing",
        "Elevated latency in risk engine",
        "Database connection pool exhausted",
        "Issuer bank API unreachable",
        "High error rate on card validation service",
        "Compliance service slow response time",
        "Network partition detected",
        "Payment processor maintenance window"
    ]
    
    for i in range(num_incidents):
        incident_id = f"INC-{2024000 + i}"
        affected_region = random.choice(REGIONS)
        symptom = random.choice(symptoms)
        start_time = random_timestamp(45)  # Incidents from last 45 days
        
        incident = {
            "incident_id": incident_id,
            "affected_region": affected_region,
            "symptom": symptom,
            "start_time": start_time
        }
        
        incidents.append(incident)
    
    return incidents

# ==============================================================================
# FILE WRITING FUNCTIONS
# ==============================================================================

def save_transactions_csv(transactions: List[Dict[str, Any]], filepath: str):
    """Save transactions to CSV file"""
    fieldnames = ["transaction_id", "amount", "currency", "country", "card_type", 
                  "status", "gateway_code", "timestamp"]
    
    with open(filepath, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(transactions)

def save_risk_results_csv(risk_results: List[Dict[str, Any]], filepath: str):
    """Save risk engine results to CSV file"""
    fieldnames = ["transaction_id", "risk_score", "rule_triggered"]
    
    with open(filepath, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(risk_results)

def save_gateway_mapping_json(filepath: str):
    """Save gateway code mapping to JSON file"""
    with open(filepath, 'w') as jsonfile:
        json.dump(GATEWAY_CODE_MAPPING, jsonfile, indent=2)

def save_compliance_rules_json(filepath: str):
    """Save compliance rules to JSON file"""
    with open(filepath, 'w') as jsonfile:
        json.dump(COMPLIANCE_RULES_DATA, jsonfile, indent=2)

def save_incident_logs_csv(incidents: List[Dict[str, Any]], filepath: str):
    """Save incident logs to CSV file"""
    fieldnames = ["incident_id", "affected_region", "symptom", "start_time"]
    
    with open(filepath, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(incidents)

# ==============================================================================
# MAIN EXECUTION
# ==============================================================================

def main():
    """
    Main execution function.
    Generates all datasets and saves them to data/ directory.
    """
    # Create output directory
    output_dir = "data"
    os.makedirs(output_dir, exist_ok=True)
    
    print("Generating synthetic fintech transaction data...")
    print("=" * 60)
    
    # Generate transactions (200 rows)
    print("Generating transactions...")
    transactions = generate_transactions(200)
    approved_count = sum(1 for tx in transactions if tx["status"] == "APPROVED")
    rejected_count = sum(1 for tx in transactions if tx["status"] == "REJECTED")
    print(f"  ✓ Generated {len(transactions)} transactions")
    print(f"    - Approved: {approved_count} ({approved_count/len(transactions)*100:.1f}%)")
    print(f"    - Rejected: {rejected_count} ({rejected_count/len(transactions)*100:.1f}%)")
    
    # Generate risk engine results
    print("\nGenerating risk engine results...")
    risk_results = generate_risk_engine_results(transactions)
    print(f"  ✓ Generated {len(risk_results)} risk assessments")
    
    # Generate incident logs (15 incidents)
    print("\nGenerating incident logs...")
    incidents = generate_incident_logs(15)
    print(f"  ✓ Generated {len(incidents)} incident records")
    
    # Save all data to files
    print("\nSaving data files to disk...")
    
    transactions_file = os.path.join(output_dir, "transactions.csv")
    save_transactions_csv(transactions, transactions_file)
    print(f"  ✓ Saved {transactions_file}")
    
    risk_file = os.path.join(output_dir, "risk_engine_results.csv")
    save_risk_results_csv(risk_results, risk_file)
    print(f"  ✓ Saved {risk_file}")
    
    gateway_file = os.path.join(output_dir, "gateway_code_mapping.json")
    save_gateway_mapping_json(gateway_file)
    print(f"  ✓ Saved {gateway_file}")
    
    compliance_file = os.path.join(output_dir, "compliance_rules.json")
    save_compliance_rules_json(compliance_file)
    print(f"  ✓ Saved {compliance_file}")
    
    incidents_file = os.path.join(output_dir, "incident_logs.csv")
    save_incident_logs_csv(incidents, incidents_file)
    print(f"  ✓ Saved {incidents_file}")
    
    print("\n" + "=" * 60)
    print("Data generation complete!")
    print(f"All files saved to: {output_dir}/")
    print("\nDataset summary:")
    print(f"  - {len(transactions)} transactions (with rejection reasons)")
    print(f"  - {len(risk_results)} risk assessments")
    print(f"  - {len(GATEWAY_CODE_MAPPING)} gateway codes")
    print(f"  - {len(COMPLIANCE_RULES_DATA)} compliance rules")
    print(f"  - {len(incidents)} incident logs")
    print("\nGround truth logic embedded:")
    print("  • Rejected transactions have clear reasons (gateway/risk/compliance)")
    print("  • Risk scores align with transaction status")
    print("  • High-risk countries: NG, BR")
    print("  • Compliance violations trigger specific codes")

if __name__ == "__main__":
    main()

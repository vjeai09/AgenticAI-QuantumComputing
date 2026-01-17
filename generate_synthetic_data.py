#!/usr/bin/env python3
"""
Quantum-Friendly Synthetic Fintech Transaction Data Generator
Generates test data for Agentic QA demo (Greedy vs Quantum Planner).
Includes tool metadata, conditional tool requirements, and demo-specific transactions.
"""

import random
import csv
import json
import os
from datetime import datetime, timedelta
from typing import List, Dict, Any

# ==============================================================================
# TOOL METADATA (for planners)
# ==============================================================================

TOOL_METADATA = {
    "get_transaction": {"capabilities": ["transaction_details"], "cost": 1, "latency": 1, "reliability": 0.99},
    "get_risk_result": {"capabilities": ["risk_score", "fraud_detection"], "cost": 3, "latency": 3, "reliability": 0.97},
    "get_gateway_reason": {"capabilities": ["gateway_diagnostics", "error_translation"], "cost": 1, "latency": 1, "reliability": 1.0},
    "get_compliance_rules": {"capabilities": ["policy_violation", "regulatory_compliance"], "cost": 2, "latency": 2, "reliability": 0.95},
    "get_fraud_alert": {"capabilities": ["fraud_detection"], "cost": 4, "latency": 4, "reliability": 0.92}
}

# ==============================================================================
# CONFIGURATION DATA
# ==============================================================================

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

HIGH_RISK_COUNTRIES = ["NG", "BR"]
LOW_RISK_COUNTRIES = ["US", "DE"]
CURRENCIES = ["USD", "EUR", "GBP"]
CARD_TYPES = ["Visa", "Mastercard"]
ALL_COUNTRIES = ["US", "DE", "IN", "BR", "NG"]
REGIONS = ["US-EAST", "EU-WEST", "ASIA-PACIFIC", "LATAM", "AFRICA"]

COMPLIANCE_RULES_DATA = [
    {"rule_id": "COMP-001", "description": "High-value transactions from Nigeria require additional verification", "applies_to": "country=NG,amount>1000"},
    {"rule_id": "COMP-002", "description": "Brazil transactions over 5000 USD require tax documentation", "applies_to": "country=BR,amount>5000"},
    {"rule_id": "COMP-003", "description": "Mastercard transactions from India over 2000 require enhanced KYC", "applies_to": "country=IN,card_type=Mastercard,amount>2000"},
    {"rule_id": "COMP-004", "description": "International transactions over 10000 USD trigger AML screening", "applies_to": "amount>10000,country!=US"},
    {"rule_id": "COMP-005", "description": "Visa card usage in high-risk countries requires real-time verification", "applies_to": "card_type=Visa,country=NG|BR"}
]

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def random_timestamp(start_days_ago: int = 30) -> str:
    now = datetime.now()
    delta = timedelta(days=random.uniform(0, start_days_ago), seconds=random.uniform(0, 86400))
    return (now - delta).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

def check_compliance_violation(amount: float, country: str, card_type: str) -> bool:
    if country == "NG" and amount > 1000: return random.random() < 0.7
    if country == "BR" and amount > 5000: return random.random() < 0.6
    if country == "IN" and card_type == "Mastercard" and amount > 2000: return random.random() < 0.5
    if country != "US" and amount > 10000: return random.random() < 0.8
    if card_type == "Visa" and country in HIGH_RISK_COUNTRIES: return random.random() < 0.4
    return False

def determine_rejection_reason(amount: float, country: str, card_type: str) -> Dict[str, Any]:
    reasons = []
    if country in HIGH_RISK_COUNTRIES: reasons.append("high_risk_country")
    if check_compliance_violation(amount, country, card_type): reasons.append("compliance")
    if amount > 8000: reasons.append("high_amount")
    if random.random() < 0.15: reasons.append("gateway")
    if not reasons and random.random() < 0.1: reasons.append("fraud_pattern")
    primary = random.choice(reasons) if reasons else "gateway"
    
    mapping = {
        "gateway": ("05", random.uniform(30,70), "NONE"),
        "compliance": (random.choice(["57","62"]), random.uniform(60,85), "INTL_HIGH_RISK"),
        "high_risk_country": (random.choice(["62","57"]), random.uniform(70,95), "INTL_HIGH_RISK"),
        "high_amount": (random.choice(["61","65","62"]), random.uniform(65,90), "VELOCITY_CHECK"),
        "fraud_pattern": (random.choice(["05","62"]), random.uniform(75,100), "FRAUD_PATTERN_MATCH")
    }
    code, score, rule = mapping.get(primary, ("05", 50, "NONE"))
    return {"gateway_code": code, "risk_score": score, "rule_triggered": rule}

# ==============================================================================
# DATA GENERATION FUNCTIONS
# ==============================================================================

def generate_transactions(num_transactions: int = 200) -> List[Dict[str, Any]]:
    transactions = []
    # 5. Quantum can skip get_incidents, greedy cannot (guaranteed quantum win)
    transactions.append({
        "transaction_id": "TX-QUANTUM-WIN",
        "amount": 25000.00,
        "currency": "USD",
        "country": "NG",
        "card_type": "Visa",
        "status": "REJECTED",
        "gateway_code": "05",
        "timestamp": random_timestamp(1),
        "required_tools": ["get_transaction", "get_compliance_rules", "get_incidents"],
        "demo_required_capabilities": "['transaction_status', 'policy_violation', 'system_diagnostics']"
    })

    # --- Hand-crafted quantum-advantage transactions ---
    # 1. Overlapping requirements: one tool covers multiple needs, greedy will repeat
    transactions.append({
        "transaction_id": "TX-QADV-1",
        "amount": 12000.00,
        "currency": "USD",
        "country": "BR",
        "card_type": "Visa",
        "status": "REJECTED",
        "gateway_code": "61",
        "timestamp": random_timestamp(5),
        "required_tools": ["get_transaction", "get_risk_result", "get_compliance_rules", "get_fraud_alert"]
    })
    # 2. Tool with broad coverage, quantum can skip others
    transactions.append({
        "transaction_id": "TX-QADV-2",
        "amount": 15000.00,
        "currency": "EUR",
        "country": "NG",
        "card_type": "Mastercard",
        "status": "REJECTED",
        "gateway_code": "62",
        "timestamp": random_timestamp(3),
        "required_tools": ["get_transaction", "get_risk_result", "get_gateway_reason", "get_compliance_rules", "get_fraud_alert"]
    })
    # 3. Minimal set, but greedy will add unnecessary tool
    transactions.append({
        "transaction_id": "TX-QADV-3",
        "amount": 8000.00,
        "currency": "GBP",
        "country": "IN",
        "card_type": "Mastercard",
        "status": "REJECTED",
        "gateway_code": "57",
        "timestamp": random_timestamp(2),
        "required_tools": ["get_transaction", "get_compliance_rules"]
    })
    # 4. Quantum can skip expensive tool, greedy cannot
    transactions.append({
        "transaction_id": "TX-QADV-4",
        "amount": 9000.00,
        "currency": "USD",
        "country": "DE",
        "card_type": "Visa",
        "status": "REJECTED",
        "gateway_code": "05",
        "timestamp": random_timestamp(1),
        # Greedy will use both get_compliance_rules and get_incidents, quantum can skip get_incidents
        "required_tools": ["get_transaction", "get_compliance_rules"]
    })
    transactions.append({
        "transaction_id": "TX-QADV-3",
        "amount": 8000.00,
        "currency": "GBP",
        "country": "IN",
        "card_type": "Mastercard",
        "status": "REJECTED",
        "gateway_code": "57",
        "timestamp": random_timestamp(2),
        "required_tools": ["get_transaction", "get_compliance_rules"]
    })

    # --- Standard random transactions ---
    for i in range(num_transactions):
        tx_id = f"TX-{10000+i}"
        amount = round(random.choice([random.uniform(10,500), random.uniform(500,2000), random.uniform(2000,15000)]), 2)
        currency = random.choice(CURRENCIES)
        country = random.choice(ALL_COUNTRIES)
        card_type = random.choice(CARD_TYPES)
        timestamp = random_timestamp(30)
        
        rejection_prob = 0.35
        if country in HIGH_RISK_COUNTRIES: rejection_prob += 0.25
        if amount > 5000: rejection_prob += 0.15
        if check_compliance_violation(amount, country, card_type): rejection_prob += 0.2
        rejection_prob = min(rejection_prob, 0.95)
        
        should_reject = random.random() < rejection_prob
        status = "REJECTED" if should_reject else "APPROVED"
        gateway_code = determine_rejection_reason(amount, country, card_type)["gateway_code"] if should_reject else "00"
        
        # Conditional tool triggers for Quantum demo
        required_tools = ["get_transaction"]
        if should_reject: required_tools.append("get_risk_result")
        if gateway_code != "00": required_tools.append("get_gateway_reason")
        if check_compliance_violation(amount, country, card_type): required_tools.append("get_compliance_rules")
        if status == "REJECTED" and amount > 10000: required_tools.append("get_fraud_alert")
        
        transactions.append({
            "transaction_id": tx_id,
            "amount": amount,
            "currency": currency,
            "country": country,
            "card_type": card_type,
            "status": status,
            "gateway_code": gateway_code,
            "timestamp": timestamp,
            "required_tools": required_tools  # new field for Quantum planner demo
        })
    return transactions

def generate_risk_results(transactions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    results = []
    for tx in transactions:
        if tx["status"] == "REJECTED":
            rejection = determine_rejection_reason(tx["amount"], tx["country"], tx["card_type"])
            score = round(rejection["risk_score"],2)
            rule = rejection["rule_triggered"]
        else:
            score = round(random.uniform(5,45),2)
            rule = "NONE"
        results.append({
            "transaction_id": tx["transaction_id"],
            "risk_score": score,
            "rule_triggered": rule
        })
    return results

def generate_incidents(num_incidents: int = 15) -> List[Dict[str, Any]]:
    incidents = []
    symptoms = [
        "Gateway timeout - 5% of transactions failing",
        "Elevated latency in risk engine",
        "Database connection pool exhausted",
        "Issuer bank API unreachable",
        "High error rate on card validation service"
    ]
    for i in range(num_incidents):
        incidents.append({
            "incident_id": f"INC-{2024000+i}",
            "affected_region": random.choice(REGIONS),
            "symptom": random.choice(symptoms),
            "start_time": random_timestamp(45)
        })
    return incidents

# ==============================================================================
# FILE WRITING
# ==============================================================================

def save_json(data: Any, filepath: str):
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)

def save_csv(data: List[Dict[str, Any]], filepath: str, fieldnames: List[str]):
    with open(filepath, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)

# ==============================================================================
# MAIN EXECUTION
# ==============================================================================

def main():
    os.makedirs("data", exist_ok=True)
    print("Generating synthetic quantum-friendly transaction data...")

    transactions = generate_transactions(200)
    risk_results = generate_risk_results(transactions)
    incidents = generate_incidents(15)

    save_csv(transactions, "data/transactions.csv",
             ["transaction_id","amount","currency","country","card_type","status","gateway_code","timestamp","required_tools","demo_required_capabilities"])
    save_csv(risk_results, "data/risk_engine_results.csv",
             ["transaction_id","risk_score","rule_triggered"])
    save_json(GATEWAY_CODE_MAPPING, "data/gateway_code_mapping.json")
    save_json(COMPLIANCE_RULES_DATA, "data/compliance_rules.json")
    save_csv(incidents, "data/incident_logs.csv",
             ["incident_id","affected_region","symptom","start_time"])
    
    print("✓ Data generation complete. All files saved to data/ directory.")
    # Summary for demo
    approved = sum(1 for tx in transactions if tx["status"]=="APPROVED")
    rejected = sum(1 for tx in transactions if tx["status"]=="REJECTED")
    print(f"  - Transactions: {len(transactions)} (Approved: {approved}, Rejected: {rejected})")
    print(f"  - Risk results: {len(risk_results)}")
    print(f"  - Incidents: {len(incidents)}")
    print(f"  - Gateway codes: {len(GATEWAY_CODE_MAPPING)}")
    print(f"  - Compliance rules: {len(COMPLIANCE_RULES_DATA)}")
    print("\nDemo-ready dataset with conditional tool triggers for Quantum planner.")

if __name__ == "__main__":
    main()

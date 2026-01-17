#!/usr/bin/env python3
"""
Tool Layer and Registry for Fintech Agentic Q&A System

This module implements a pure Python tool layer following MCP-style concepts.
Each tool is a stateless function that reads from local data files and returns
structured results with metadata (cost, latency, reliability).

Architectural Intent:
- Tools are callable by planner agents (classical or quantum)
- Tools emit machine-readable metadata for optimization
- Tools are deterministic and side-effect free
- Future-compatible with MCP protocol integration
- No external dependencies beyond standard library

Design Philosophy:
- Each tool has a fixed cost/latency/reliability profile
- Tools are composable and can be orchestrated
- Metadata enables cost-based query planning
- Tool registry is machine-readable for dynamic discovery
"""

import csv
import json
import os
import time
from typing import Dict, List, Any, Optional
from datetime import datetime

# ==============================================================================
# CONFIGURATION
# ==============================================================================

DATA_DIR = "data"

# Tool cost model (arbitrary units representing computational expense)
TOOL_COSTS = {
    "get_transaction": 1,           # Simple lookup
    "get_risk_result": 2,           # Requires correlation
    "get_gateway_reason": 1,        # Dictionary lookup
    "get_compliance_rules": 8,      # Complex filtering (exaggerated for demo)
    "get_incidents": 20             # Time-range search with filtering (exaggerated for demo, now even more expensive)
}

# Tool reliability (0.0 - 1.0, representing data availability/consistency)
TOOL_RELIABILITY = {
    "get_transaction": 0.99,
    "get_risk_result": 0.97,
    "get_gateway_reason": 1.0,      # Static mapping, always available
    "get_compliance_rules": 0.95,
    "get_incidents": 0.90           # Historical data may have gaps
}

# ==============================================================================
# DATA LOADING (LAZY LOADED AND CACHED)
# ==============================================================================

_data_cache = {}

def _load_csv(filename: str) -> List[Dict[str, Any]]:
    """
    Load CSV file into list of dictionaries.
    Data is cached after first load for performance.
    """
    cache_key = f"csv_{filename}"
    if cache_key in _data_cache:
        return _data_cache[cache_key]
    
    filepath = os.path.join(DATA_DIR, filename)
    data = []
    
    try:
        with open(filepath, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                data.append(row)
        _data_cache[cache_key] = data
    except FileNotFoundError:
        # Graceful degradation if file doesn't exist
        _data_cache[cache_key] = []
    
    return data

def _load_json(filename: str) -> Any:
    """
    Load JSON file.
    Data is cached after first load for performance.
    """
    cache_key = f"json_{filename}"
    if cache_key in _data_cache:
        return _data_cache[cache_key]
    
    filepath = os.path.join(DATA_DIR, filename)
    
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
        _data_cache[cache_key] = data
    except FileNotFoundError:
        # Graceful degradation if file doesn't exist
        _data_cache[cache_key] = {}
    
    return data

# ==============================================================================
# TOOL IMPLEMENTATION
# ==============================================================================

def get_transaction(transaction_id: str) -> Dict[str, Any]:
    """
    Retrieve transaction details by transaction ID.
    
    Purpose: Core data retrieval for transaction analysis.
    Capability: transaction_status, transaction_details
    
    Args:
        transaction_id: Transaction identifier (e.g., "TX-10001")
    
    Returns:
        Structured response with transaction data and metadata
    """
    tool_id = "get_transaction"
    start_time = time.time()
    
    # Load transaction data
    transactions = _load_csv("transactions.csv")
    
    # Find matching transaction
    transaction_data = None
    for tx in transactions:
        if tx.get("transaction_id") == transaction_id:
            transaction_data = {
                "transaction_id": tx["transaction_id"],
                "amount": float(tx["amount"]),
                "currency": tx["currency"],
                "country": tx["country"],
                "card_type": tx["card_type"],
                "status": tx["status"],
                "gateway_code": tx["gateway_code"],
                "timestamp": tx["timestamp"]
            }
            break
    
    # Calculate latency
    latency_ms = int((time.time() - start_time) * 1000)
    
    return {
        "tool_id": tool_id,
        "data": transaction_data,
        "metadata": {
            "cost": TOOL_COSTS[tool_id],
            "latency_ms": latency_ms,
            "reliability": TOOL_RELIABILITY[tool_id]
        }
    }

def get_risk_result(transaction_id: str) -> Dict[str, Any]:
    """
    Retrieve risk engine assessment for a transaction.
    
    Purpose: Understand risk-based rejection decisions.
    Capability: risk_score, fraud_detection
    
    Args:
        transaction_id: Transaction identifier (e.g., "TX-10001")
    
    Returns:
        Structured response with risk assessment data and metadata
    """
    tool_id = "get_risk_result"
    start_time = time.time()
    
    # Load risk results
    risk_results = _load_csv("risk_engine_results.csv")
    
    # Find matching risk result
    risk_data = None
    for risk in risk_results:
        if risk.get("transaction_id") == transaction_id:
            risk_data = {
                "transaction_id": risk["transaction_id"],
                "risk_score": float(risk["risk_score"]),
                "rule_triggered": risk["rule_triggered"]
            }
            break
    
    # Calculate latency
    latency_ms = int((time.time() - start_time) * 1000)
    
    return {
        "tool_id": tool_id,
        "data": risk_data,
        "metadata": {
            "cost": TOOL_COSTS[tool_id],
            "latency_ms": latency_ms,
            "reliability": TOOL_RELIABILITY[tool_id]
        }
    }

def get_gateway_reason(gateway_code: str) -> Dict[str, Any]:
    """
    Translate gateway error code to human-readable reason.
    
    Purpose: Decode gateway-level rejection reasons.
    Capability: error_translation, gateway_diagnostics
    
    Args:
        gateway_code: Gateway error code (e.g., "05", "62")
    
    Returns:
        Structured response with gateway reason and metadata
    """
    tool_id = "get_gateway_reason"
    start_time = time.time()
    
    # Load gateway code mapping
    gateway_mapping = _load_json("gateway_code_mapping.json")
    
    # Lookup reason
    reason = gateway_mapping.get(gateway_code, "Unknown gateway code")
    
    gateway_data = {
        "gateway_code": gateway_code,
        "reason": reason,
        "is_approval": gateway_code == "00"
    }
    
    # Calculate latency
    latency_ms = int((time.time() - start_time) * 1000)
    
    return {
        "tool_id": tool_id,
        "data": gateway_data,
        "metadata": {
            "cost": TOOL_COSTS[tool_id],
            "latency_ms": latency_ms,
            "reliability": TOOL_RELIABILITY[tool_id]
        }
    }

def get_compliance_rules(country: Optional[str] = None, 
                         card_type: Optional[str] = None) -> Dict[str, Any]:
    """
    Retrieve applicable compliance rules filtered by country and/or card type.
    
    Purpose: Identify policy-based rejection reasons.
    Capability: policy_violation, regulatory_compliance
    
    Args:
        country: ISO country code (e.g., "US", "NG") or None for all
        card_type: Card type (e.g., "Visa", "Mastercard") or None for all
    
    Returns:
        Structured response with applicable compliance rules and metadata
    """
    tool_id = "get_compliance_rules"
    start_time = time.time()
    
    # Load compliance rules
    all_rules = _load_json("compliance_rules.json")
    
    # Filter rules based on criteria
    applicable_rules = []
    
    for rule in all_rules:
        applies_to = rule.get("applies_to", "")
        
        # Parse applies_to field (e.g., "country=NG,amount>1000")
        # Simple parsing for country and card_type
        is_applicable = True
        
        if country:
            # Check if rule applies to this country
            if f"country={country}" in applies_to:
                pass  # Rule applies
            elif "country=" in applies_to and f"country={country}" not in applies_to:
                # Rule specifies different country
                is_applicable = False
        
        if card_type and is_applicable:
            # Check if rule applies to this card type
            if f"card_type={card_type}" in applies_to:
                pass  # Rule applies
            elif "card_type=" in applies_to and f"card_type={card_type}" not in applies_to:
                # Rule specifies different card type
                is_applicable = False
        
        if is_applicable:
            applicable_rules.append({
                "rule_id": rule["rule_id"],
                "description": rule["description"],
                "applies_to": rule["applies_to"]
            })
    
    compliance_data = {
        "filters": {
            "country": country,
            "card_type": card_type
        },
        "rules": applicable_rules,
        "count": len(applicable_rules)
    }
    
    # Calculate latency
    latency_ms = int((time.time() - start_time) * 1000)
    
    return {
        "tool_id": tool_id,
        "data": compliance_data,
        "metadata": {
            "cost": TOOL_COSTS[tool_id],
            "latency_ms": latency_ms,
            "reliability": TOOL_RELIABILITY[tool_id]
        }
    }

def get_incidents(region: Optional[str] = None,
                  start_time: Optional[str] = None,
                  end_time: Optional[str] = None) -> Dict[str, Any]:
    """
    Retrieve system incidents within a time range and/or region.
    
    Purpose: Correlate transaction failures with infrastructure issues.
    Capability: system_diagnostics, incident_correlation
    
    Args:
        region: Geographic region (e.g., "US-EAST", "EU-WEST") or None for all
        start_time: ISO 8601 timestamp for range start or None
        end_time: ISO 8601 timestamp for range end or None
    
    Returns:
        Structured response with incident data and metadata
    """
    tool_id = "get_incidents"
    start_time_exec = time.time()
    
    # Load incident logs
    all_incidents = _load_csv("incident_logs.csv")
    
    # Filter incidents
    filtered_incidents = []
    
    for incident in all_incidents:
        # Region filter
        if region and incident.get("affected_region") != region:
            continue
        
        # Time range filter
        incident_time = incident.get("start_time")
        
        if start_time and incident_time < start_time:
            continue
        
        if end_time and incident_time > end_time:
            continue
        
        filtered_incidents.append({
            "incident_id": incident["incident_id"],
            "affected_region": incident["affected_region"],
            "symptom": incident["symptom"],
            "start_time": incident["start_time"]
        })
    
    incidents_data = {
        "filters": {
            "region": region,
            "start_time": start_time,
            "end_time": end_time
        },
        "incidents": filtered_incidents,
        "count": len(filtered_incidents)
    }
    
    # Calculate latency
    latency_ms = int((time.time() - start_time_exec) * 1000)
    
    return {
        "tool_id": tool_id,
        "data": incidents_data,
        "metadata": {
            "cost": TOOL_COSTS[tool_id],
            "latency_ms": latency_ms,
            "reliability": TOOL_RELIABILITY[tool_id]
        }
    }

# ==============================================================================
# TOOL REGISTRY
# ==============================================================================

TOOL_REGISTRY = {
    "get_transaction": {
        "tool_id": "get_transaction",
        "description": "Retrieve transaction details by transaction ID including amount, status, gateway code, and timestamp",
        "category": "data_retrieval",
        "input_parameters": {
            "transaction_id": {
                "type": "string",
                "required": True,
                "description": "Transaction identifier (format: TX-XXXXX)",
                "example": "TX-10001"
            }
        },
        "output_fields": {
            "transaction_id": "string",
            "amount": "float",
            "currency": "string",
            "country": "string",
            "card_type": "string",
            "status": "string (APPROVED | REJECTED)",
            "gateway_code": "string",
            "timestamp": "string (ISO 8601)"
        },
        "capabilities": [
            "transaction_status",
            "transaction_details"
        ],
        "cost": TOOL_COSTS["get_transaction"],
        "avg_latency_ms": 5,
        "reliability": TOOL_RELIABILITY["get_transaction"],
        "side_effects": False,
        "idempotent": True
    },
    
    "get_risk_result": {
        "tool_id": "get_risk_result",
        "description": "Retrieve risk engine assessment including risk score and triggered rules for a transaction",
        "category": "risk_analysis",
        "input_parameters": {
            "transaction_id": {
                "type": "string",
                "required": True,
                "description": "Transaction identifier (format: TX-XXXXX)",
                "example": "TX-10001"
            }
        },
        "output_fields": {
            "transaction_id": "string",
            "risk_score": "float (0-100)",
            "rule_triggered": "string"
        },
        "capabilities": [
            "risk_score",
            "fraud_detection",
            "rule_evaluation"
        ],
        "cost": TOOL_COSTS["get_risk_result"],
        "avg_latency_ms": 8,
        "reliability": TOOL_RELIABILITY["get_risk_result"],
        "side_effects": False,
        "idempotent": True
    },
    
    "get_gateway_reason": {
        "tool_id": "get_gateway_reason",
        "description": "Translate gateway error code to human-readable reason explaining issuer or gateway-level decisions",
        "category": "error_translation",
        "input_parameters": {
            "gateway_code": {
                "type": "string",
                "required": True,
                "description": "Two-digit gateway error code",
                "example": "05"
            }
        },
        "output_fields": {
            "gateway_code": "string",
            "reason": "string",
            "is_approval": "boolean"
        },
        "capabilities": [
            "error_translation",
            "gateway_diagnostics"
        ],
        "cost": TOOL_COSTS["get_gateway_reason"],
        "avg_latency_ms": 2,
        "reliability": TOOL_RELIABILITY["get_gateway_reason"],
        "side_effects": False,
        "idempotent": True
    },
    
    "get_compliance_rules": {
        "tool_id": "get_compliance_rules",
        "description": "Retrieve applicable compliance and regulatory rules filtered by country and card type",
        "category": "policy_analysis",
        "input_parameters": {
            "country": {
                "type": "string",
                "required": False,
                "description": "ISO country code filter",
                "example": "NG"
            },
            "card_type": {
                "type": "string",
                "required": False,
                "description": "Card type filter (Visa, Mastercard)",
                "example": "Visa"
            }
        },
        "output_fields": {
            "filters": "object",
            "rules": "array of rule objects",
            "count": "integer"
        },
        "capabilities": [
            "policy_violation",
            "regulatory_compliance",
            "rule_discovery",
            "system_diagnostics",
            "incident_correlation",
            "infrastructure_monitoring"
        ],
        "cost": TOOL_COSTS["get_compliance_rules"],
        "avg_latency_ms": 12,
        "reliability": TOOL_RELIABILITY["get_compliance_rules"],
        "side_effects": False,
        "idempotent": True
    },
    
    "get_incidents": {
        "tool_id": "get_incidents",
        "description": "Retrieve system incidents and outages within a time range and region for correlation analysis",
        "category": "system_diagnostics",
        "input_parameters": {
            "region": {
                "type": "string",
                "required": False,
                "description": "Geographic region filter",
                "example": "US-EAST"
            },
            "start_time": {
                "type": "string",
                "required": False,
                "description": "ISO 8601 timestamp for range start",
                "example": "2026-01-01T00:00:00.000Z"
            },
            "end_time": {
                "type": "string",
                "required": False,
                "description": "ISO 8601 timestamp for range end",
                "example": "2026-01-15T23:59:59.999Z"
            }
        },
        "output_fields": {
            "filters": "object",
            "incidents": "array of incident objects",
            "count": "integer"
        },
        "capabilities": [
            "system_diagnostics",
            "incident_correlation",
            "infrastructure_monitoring"
        ],
        "cost": TOOL_COSTS["get_incidents"],
        "avg_latency_ms": 25,
        "reliability": TOOL_RELIABILITY["get_incidents"],
        "side_effects": False,
        "idempotent": True
    }
}

# ==============================================================================
# UTILITY FUNCTIONS FOR AGENTS
# ==============================================================================

def get_tool_registry() -> Dict[str, Any]:
    """
    Return the complete tool registry for agent discovery.
    
    This enables:
    - Dynamic tool discovery by planning agents
    - Cost-based query optimization
    - Capability-based tool selection
    - Quantum/classical planner integration
    """
    return TOOL_REGISTRY

def get_tools_by_capability(capability: str) -> List[str]:
    """
    Find all tools that provide a specific capability.
    
    Args:
        capability: Capability name (e.g., "transaction_status")
    
    Returns:
        List of tool IDs that provide the capability
    """
    matching_tools = []
    for tool_id, tool_info in TOOL_REGISTRY.items():
        if capability in tool_info.get("capabilities", []):
            matching_tools.append(tool_id)
    return matching_tools

def calculate_plan_cost(tool_ids: List[str]) -> int:
    """
    Calculate total cost for a sequence of tool calls.
    
    Args:
        tool_ids: List of tool IDs to execute
    
    Returns:
        Total cost in arbitrary units
    """
    total_cost = 0
    for tool_id in tool_ids:
        total_cost += TOOL_COSTS.get(tool_id, 0)
    return total_cost

def get_tool_function(tool_id: str):
    """
    Get the callable function for a tool by ID.
    
    Args:
        tool_id: Tool identifier
    
    Returns:
        Callable function or None if tool doesn't exist
    """
    tool_map = {
        "get_transaction": get_transaction,
        "get_risk_result": get_risk_result,
        "get_gateway_reason": get_gateway_reason,
        "get_compliance_rules": get_compliance_rules,
        "get_incidents": get_incidents
    }
    return tool_map.get(tool_id)

# ==============================================================================
# EXAMPLE USAGE (for testing and demonstration)
# ==============================================================================

def example_usage():
    """
    Demonstrate tool usage and registry access.
    This function shows how an agent would interact with the tool layer.
    """
    print("=" * 70)
    print("TOOL LAYER DEMONSTRATION")
    print("=" * 70)
    
    # Example 1: Get transaction details
    print("\n[1] Retrieving transaction TX-10005...")
    result = get_transaction("TX-10005")
    print(f"Tool: {result['tool_id']}")
    print(f"Data: {json.dumps(result['data'], indent=2)}")
    print(f"Metadata: {json.dumps(result['metadata'], indent=2)}")
    
    # Example 2: Get risk assessment
    print("\n[2] Retrieving risk result for TX-10005...")
    result = get_risk_result("TX-10005")
    print(f"Tool: {result['tool_id']}")
    print(f"Risk Score: {result['data']['risk_score']}")
    print(f"Rule Triggered: {result['data']['rule_triggered']}")
    
    # Example 3: Translate gateway code
    print("\n[3] Translating gateway code 62...")
    result = get_gateway_reason("62")
    print(f"Code: {result['data']['gateway_code']}")
    print(f"Reason: {result['data']['reason']}")
    
    # Example 4: Get compliance rules
    print("\n[4] Getting compliance rules for Nigeria (NG)...")
    result = get_compliance_rules(country="NG")
    print(f"Applicable Rules: {result['data']['count']}")
    for rule in result['data']['rules']:
        print(f"  - {rule['rule_id']}: {rule['description']}")
    
    # Example 5: Query tool registry
    print("\n[5] Tool Registry Query...")
    print(f"Total tools available: {len(TOOL_REGISTRY)}")
    print(f"Tools with 'transaction_status' capability: {get_tools_by_capability('transaction_status')}")
    print(f"Tools with 'risk_score' capability: {get_tools_by_capability('risk_score')}")
    
    # Example 6: Cost calculation
    print("\n[6] Query Plan Cost Estimation...")
    plan = ["get_transaction", "get_risk_result", "get_gateway_reason"]
    cost = calculate_plan_cost(plan)
    print(f"Plan: {plan}")
    print(f"Total Cost: {cost} units")
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    example_usage()

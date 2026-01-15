#!/usr/bin/env python3
"""
Baseline Planner Agent for Fintech Q&A System

This module implements a classical greedy planner that:
1. Maps user questions to required capabilities
2. Selects optimal tools from the registry
3. Executes tools and aggregates results

Architectural Intent:
- Modular design allows replacement with quantum planner
- Greedy heuristic serves as baseline for comparison
- Deterministic and stateless for reproducibility
- Cost-aware planning for resource optimization

Planning Strategy:
- Greedy algorithm: minimize cost while covering all capabilities
- Respects max tool limit (5 tools per plan)
- Prioritizes high-reliability tools when costs are equal
- Future: Can be replaced with quantum annealing or QAOA

Design Philosophy:
- Separation of concerns: planner logic vs tool execution
- Machine-readable intermediate representations
- Metadata-driven optimization
- Compatible with MCP-style tool orchestration
"""

import json
from typing import Dict, List, Any, Set, Tuple, Optional

# Import tool layer components
from tool_layer import (
    TOOL_REGISTRY,
    get_tool_function,
    get_tools_by_capability,
    calculate_plan_cost
)

# ==============================================================================
# CONFIGURATION
# ==============================================================================

MAX_TOOLS_PER_PLAN = 5  # Token/cost budget constraint

# ==============================================================================
# QUESTION-TO-CAPABILITY MAPPING
# ==============================================================================

def map_question_to_capabilities(question: str) -> List[str]:
    """
    Map user question to required capabilities using pattern matching.
    
    This is a hardcoded mapping for PoC. In production, this could be:
    - LLM-based semantic understanding
    - Learned classifier
    - Hybrid rule-based + ML system
    
    Args:
        question: User's natural language question
    
    Returns:
        List of capability identifiers needed to answer the question
    """
    question_lower = question.lower()
    
    # Pattern 1: Transaction rejection questions
    # Keywords: rejected, declined, failed, denied, why, reason
    rejection_patterns = ["reject", "decline", "fail", "denied", "why", "reason"]
    if any(pattern in question_lower for pattern in rejection_patterns):
        return [
            "transaction_status",    # Need to check if actually rejected
            "risk_score",           # Risk assessment might explain rejection
            "gateway_diagnostics",  # Gateway error code translation
            "policy_violation"      # Compliance rules might apply
        ]
    
    # Pattern 2: Risk assessment questions
    # Keywords: risk, score, fraud, suspicious
    risk_patterns = ["risk", "score", "fraud", "suspicious"]
    if any(pattern in question_lower for pattern in risk_patterns):
        return [
            "transaction_status",
            "risk_score",
            "fraud_detection"
        ]
    
    # Pattern 3: Compliance/policy questions
    # Keywords: compliance, rule, policy, regulation
    compliance_patterns = ["compliance", "rule", "policy", "regulation"]
    if any(pattern in question_lower for pattern in compliance_patterns):
        return [
            "transaction_status",
            "policy_violation",
            "regulatory_compliance"
        ]
    
    # Pattern 4: System/infrastructure questions
    # Keywords: outage, incident, system, down, error
    system_patterns = ["outage", "incident", "system", "down", "error", "issue"]
    if any(pattern in question_lower for pattern in system_patterns):
        return [
            "transaction_status",
            "system_diagnostics",
            "incident_correlation"
        ]
    
    # Pattern 5: Gateway-specific questions
    # Keywords: gateway, issuer, bank
    gateway_patterns = ["gateway", "issuer", "bank"]
    if any(pattern in question_lower for pattern in gateway_patterns):
        return [
            "transaction_status",
            "gateway_diagnostics",
            "error_translation"
        ]
    
    # Default: comprehensive investigation
    return [
        "transaction_status",
        "risk_score",
        "gateway_diagnostics"
    ]

# ==============================================================================
# TOOL SELECTION (GREEDY PLANNER)
# ==============================================================================

def select_tools_greedy(required_capabilities: List[str], 
                       max_tools: int = MAX_TOOLS_PER_PLAN) -> List[str]:
    """
    Greedy algorithm for tool selection.
    
    Strategy:
    1. Find all tools that provide each required capability
    2. Greedily select tools that cover the most uncovered capabilities
    3. Break ties by choosing lower cost tools
    4. Break further ties by choosing higher reliability tools
    5. Stop when all capabilities covered or max_tools reached
    
    This is a classical approximation to the Set Cover problem.
    Future: Replace with quantum optimization (QAOA, quantum annealing)
    
    Args:
        required_capabilities: List of capabilities needed
        max_tools: Maximum number of tools allowed in plan
    
    Returns:
        List of selected tool IDs
    """
    # Track which capabilities are still needed
    uncovered_capabilities = set(required_capabilities)
    selected_tools = []
    
    # Build capability-to-tools mapping
    capability_map = {}
    for capability in required_capabilities:
        capability_map[capability] = get_tools_by_capability(capability)
    
    while uncovered_capabilities and len(selected_tools) < max_tools:
        best_tool = None
        best_score = -1
        best_coverage = set()
        
        # Evaluate all candidate tools
        candidate_tools = set()
        for capability in uncovered_capabilities:
            candidate_tools.update(capability_map[capability])
        
        # Remove already selected tools
        candidate_tools -= set(selected_tools)
        
        if not candidate_tools:
            # No more tools can cover remaining capabilities
            break
        
        for tool_id in candidate_tools:
            tool_info = TOOL_REGISTRY[tool_id]
            tool_capabilities = set(tool_info["capabilities"])
            
            # Calculate how many uncovered capabilities this tool provides
            coverage = tool_capabilities & uncovered_capabilities
            coverage_count = len(coverage)
            
            if coverage_count == 0:
                continue
            
            # Calculate tool selection score
            # Higher is better: prioritize coverage, then low cost, then high reliability
            cost = tool_info["cost"]
            reliability = tool_info["reliability"]
            
            # Score formula: coverage is most important, then inverse cost, then reliability
            # Normalize: coverage (1-5), cost (1-5), reliability (0.9-1.0)
            score = (coverage_count * 100) - (cost * 10) + (reliability * 5)
            
            # Select tool with best score
            if score > best_score:
                best_score = score
                best_tool = tool_id
                best_coverage = coverage
        
        if best_tool:
            selected_tools.append(best_tool)
            uncovered_capabilities -= best_coverage
        else:
            # No tool improved coverage
            break
    
    return selected_tools

# ==============================================================================
# PLAN EXECUTION
# ==============================================================================

def fill_missing_arguments(tool_id: str, context: Dict[str, Any], 
                          tool_args: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """
    Fill missing required arguments with defaults or derived values.
    
    Strategy:
    1. Check tool registry for required parameters
    2. For missing arguments, apply intelligent defaults
    3. Track which defaults were applied for transparency
    
    Default Logic:
    - transaction_id: Use first available from context or "UNKNOWN"
    - gateway_code: Extract from transaction data if available, else "00"
    - country: Extract from transaction data if available, else None
    - card_type: Extract from transaction data if available, else None
    - region/time: Use None for optional filters
    
    Args:
        tool_id: Tool identifier
        context: Execution context
        tool_args: Already extracted arguments
    
    Returns:
        Tuple of (filled_args, defaults_applied_map)
    """
    defaults_applied = {}
    filled_args = tool_args.copy()
    
    # Get tool input parameters from registry
    tool_info = TOOL_REGISTRY.get(tool_id, {})
    input_params = tool_info.get("input_parameters", {})
    
    # Check for missing required parameters
    for param_name, param_info in input_params.items():
        is_required = param_info.get("required", False)
        
        # Skip if argument already provided
        if param_name in filled_args:
            continue
        
        # Handle missing required arguments
        if is_required:
            if param_name == "transaction_id":
                # Try to find any transaction ID in context
                default_value = context.get("transaction_id", "UNKNOWN")
                filled_args[param_name] = default_value
                defaults_applied[param_name] = f"default: {default_value}"
            
            elif param_name == "gateway_code":
                # Try to extract from transaction data if available
                # Otherwise use "00" (approval code) as safe default
                default_value = context.get("gateway_code", "00")
                filled_args[param_name] = default_value
                defaults_applied[param_name] = f"default: {default_value}"
            
            else:
                # Generic default for other required params
                filled_args[param_name] = "UNKNOWN"
                defaults_applied[param_name] = "default: UNKNOWN"
        
        # Optional parameters - leave as None (don't pass to function)
        # The function signature should handle these
    
    return filled_args, defaults_applied

def execute_plan(plan: List[str], context: Dict[str, Any]) -> Dict[str, Any]:
    """
    Execute a tool plan and aggregate results.
    
    Execution Strategy:
    - Sequential execution (could be parallelized in production)
    - Each tool receives relevant context parameters
    - Missing arguments are filled with intelligent defaults
    - Results are aggregated with metadata
    - Failures are handled gracefully
    - Execution logs track arguments and defaults used
    
    Args:
        plan: List of tool IDs to execute
        context: Execution context (e.g., transaction_id, filters)
    
    Returns:
        Aggregated results with tool outputs, metadata, and execution logs
    """
    results = {
        "tool_outputs": {},
        "execution_logs": [],  # Track detailed execution information
        "metadata": {
            "total_cost": 0,
            "total_latency_ms": 0,
            "tools_executed": 0,
            "tools_failed": 0,
            "defaults_applied_count": 0
        }
    }
    
    for tool_id in plan:
        execution_log = {
            "tool_id": tool_id,
            "status": "pending",
            "arguments": {},
            "defaults_applied": {}
        }
        
        tool_function = get_tool_function(tool_id)
        
        if not tool_function:
            execution_log["status"] = "failed"
            execution_log["error"] = "Tool function not found"
            results["metadata"]["tools_failed"] += 1
            results["tool_outputs"][tool_id] = {
                "error": "Tool function not found"
            }
            results["execution_logs"].append(execution_log)
            continue
        
        try:
            # Prepare tool arguments based on context
            tool_args = prepare_tool_arguments(tool_id, context)
            
            # Fill missing arguments with defaults
            filled_args, defaults_applied = fill_missing_arguments(tool_id, context, tool_args)
            
            # Log arguments and defaults
            execution_log["arguments"] = filled_args.copy()
            execution_log["defaults_applied"] = defaults_applied
            
            if defaults_applied:
                results["metadata"]["defaults_applied_count"] += len(defaults_applied)
            
            # Execute tool
            tool_result = tool_function(**filled_args)
            
            # Mark execution as successful
            execution_log["status"] = "success"
            
            # Store result
            results["tool_outputs"][tool_id] = tool_result
            
            # Update metadata
            results["metadata"]["total_cost"] += tool_result["metadata"]["cost"]
            results["metadata"]["total_latency_ms"] += tool_result["metadata"]["latency_ms"]
            results["metadata"]["tools_executed"] += 1
            
        except Exception as e:
            execution_log["status"] = "failed"
            execution_log["error"] = str(e)
            results["metadata"]["tools_failed"] += 1
            results["tool_outputs"][tool_id] = {
                "error": str(e)
            }
        
        results["execution_logs"].append(execution_log)
    
    return results

def prepare_tool_arguments(tool_id: str, context: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract relevant arguments for a tool from execution context.
    
    This function maps context variables to tool-specific parameters.
    It also attempts to derive arguments from other context data.
    
    Derivation Logic:
    - If transaction data exists in context, extract gateway_code, country, card_type
    - This enables chaining: get_transaction → get_gateway_reason
    
    Args:
        tool_id: Tool identifier
        context: Execution context with various parameters
    
    Returns:
        Dictionary of arguments for the tool function
    """
    args = {}
    
    # Get tool input parameters from registry
    tool_info = TOOL_REGISTRY.get(tool_id, {})
    input_params = tool_info.get("input_parameters", {})
    
    # Check if we have transaction data in context (from previous tool execution)
    transaction_data = context.get("_transaction_data")
    
    # Map context to tool parameters
    if tool_id == "get_transaction":
        if "transaction_id" in context:
            args["transaction_id"] = context["transaction_id"]
    
    elif tool_id == "get_risk_result":
        if "transaction_id" in context:
            args["transaction_id"] = context["transaction_id"]
    
    elif tool_id == "get_gateway_reason":
        # Try direct context first
        if "gateway_code" in context:
            args["gateway_code"] = context["gateway_code"]
        # Try to derive from transaction data
        elif transaction_data and "gateway_code" in transaction_data:
            args["gateway_code"] = transaction_data["gateway_code"]
    
    elif tool_id == "get_compliance_rules":
        # Try direct context first
        if "country" in context:
            args["country"] = context["country"]
        # Try to derive from transaction data
        elif transaction_data and "country" in transaction_data:
            args["country"] = transaction_data["country"]
        
        # Same for card_type
        if "card_type" in context:
            args["card_type"] = context["card_type"]
        elif transaction_data and "card_type" in transaction_data:
            args["card_type"] = transaction_data["card_type"]
    
    elif tool_id == "get_incidents":
        if "region" in context:
            args["region"] = context["region"]
        if "start_time" in context:
            args["start_time"] = context["start_time"]
        if "end_time" in context:
            args["end_time"] = context["end_time"]
    
    return args

# ==============================================================================
# AGENT ORCHESTRATION
# ==============================================================================

def extract_context_from_question(question: str) -> Dict[str, Any]:
    """
    Extract structured parameters from natural language question.
    
    For PoC, this uses simple pattern matching.
    In production, use NER or LLM extraction.
    
    Args:
        question: User's natural language question
    
    Returns:
        Dictionary of extracted parameters
    """
    context = {}
    
    # Extract transaction ID (format: TX-XXXXX)
    import re
    tx_match = re.search(r'TX-\d+', question, re.IGNORECASE)
    if tx_match:
        context["transaction_id"] = tx_match.group(0).upper()
    
    # Extract gateway code (format: two digits)
    code_match = re.search(r'\b(\d{2})\b', question)
    if code_match:
        context["gateway_code"] = code_match.group(1)
    return context

# ==============================================================================
# AGENT ORCHESTRATION (restore plan_and_execute)
# ==============================================================================
def plan_and_execute(question: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Main agent orchestration function.
    
    Pipeline:
    1. Extract context from question
    2. Map question to capabilities
    3. Select optimal tools (greedy planning)
    4. Execute plan with context enrichment
    5. Return results with metadata
    
    Context Enrichment:
    - After executing get_transaction, store result in context
    - This enables subsequent tools to access transaction data
    - Reduces need for explicit parameters in question
    
    This function is the main entry point for the agent system.
    
    Args:
        question: User's natural language question
        context: Optional pre-extracted context (overrides extraction)
    
    Returns:
        Complete agent response with plan, results, and metadata
    """
    # Step 1: Extract context if not provided
    if context is None:
        context = extract_context_from_question(question)
    else:
        context = context.copy()  # Don't modify original

    # Step 2: Map question to capabilities
    required_capabilities = map_question_to_capabilities(question)

    # Step 3: Select tools using greedy planner
    plan = select_tools_greedy(required_capabilities, MAX_TOOLS_PER_PLAN)

    # Step 4: Calculate plan cost
    plan_cost = calculate_plan_cost(plan)

    # Step 5: Execute plan with context enrichment
    # First, execute get_transaction if it's in the plan to enrich context
    if "get_transaction" in plan and "transaction_id" in context:
        # Execute get_transaction first to enrich context
        tool_function = get_tool_function("get_transaction")
        if tool_function:
            try:
                tx_result = tool_function(context["transaction_id"])
                if tx_result.get("data"):
                    context["_transaction_data"] = tx_result["data"]
            except:
                pass  # Continue even if pre-fetch fails

    # Execute full plan
    execution_results = execute_plan(plan, context)

    # Step 6: Build response
    response = {
        "question": question,
        "extracted_context": {k: v for k, v in context.items() if not k.startswith("_")},  # Hide internal keys
        "required_capabilities": required_capabilities,
        "plan": plan,
        "plan_cost": plan_cost,
        "results": execution_results
    }

    return response

# ==============================================================================
# RESULT SYNTHESIS (OPTIONAL HELPER)
# ==============================================================================

def synthesize_answer(agent_response: Dict[str, Any]) -> str:

    """
    Synthesize a human-readable answer from agent results.
    This is a simple template-based synthesis for demonstration.
    In production, this would use an LLM or more sophisticated NLG.
    """
    plan = agent_response.get("plan", [])
    results = agent_response.get("results", {})
    tool_outputs = results.get("tool_outputs", {})
    if not plan or not tool_outputs:
        return "No answer could be synthesized from the available data."

    lines = []
    for tid in plan:
        output = tool_outputs.get(tid)
        if output and "data" in output:
            lines.append(f"{tid}: {output['data']}")
    if lines:
        return "\n".join(lines)
    return "No answer could be synthesized from the available data."


# ==============================================================================
# MAIN ENTRY POINT
# ==============================================================================


# ==============================================================================
# MAIN ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    def demonstrate_agent():
        """
        Demonstrate agent functionality with example questions.
        Shows the complete planning and execution pipeline with argument handling.
        """
        print("=" * 80)
        print("BASELINE PLANNER AGENT DEMONSTRATION")
        print("Enhanced with Intelligent Argument Handling")
        print("=" * 80)
        
        # Example 1: Transaction rejection question
        print("\n" + "=" * 80)
        print("EXAMPLE 1: Transaction Rejection Investigation")
        print("=" * 80)
        
        question1 = "Why was transaction TX-10025 rejected?"
        print(f"\nQuestion: {question1}")
        print("\n" + "-" * 80)
        
        response1 = plan_and_execute(question1)
        
        print("\n[PLANNING PHASE]")
        print(f"Extracted Context: {json.dumps(response1['extracted_context'], indent=2)}")
        print(f"Required Capabilities: {response1['required_capabilities']}")
        print(f"Selected Plan: {response1['plan']}")
        print(f"Plan Cost: {response1['plan_cost']} units")
        
        print("\n[EXECUTION PHASE]")
        print(f"Tools Executed: {response1['results']['metadata']['tools_executed']}")
        print(f"Total Latency: {response1['results']['metadata']['total_latency_ms']} ms")
        print(f"Actual Cost: {response1['results']['metadata']['total_cost']} units")
        print(f"Defaults Applied: {response1['results']['metadata']['defaults_applied_count']} arguments")
        
        # Show detailed execution logs
        print("\n[EXECUTION LOGS]")
        for log in response1['results']['execution_logs']:
            status_symbol = "✓" if log['status'] == "success" else "✗"
            print(f"\n{status_symbol} {log['tool_id']} [{log['status'].upper()}]")
            if log['arguments']:
                print(f"  Arguments: {json.dumps(log['arguments'], indent=4)}")
            if log['defaults_applied']:
                print(f"  Defaults Applied:")
                for arg, default in log['defaults_applied'].items():
                    print(f"    - {arg}: {default}")
            if 'error' in log:
                print(f"  Error: {log['error']}")
        
        print("\n[RESULTS]")
        for tool_id, output in response1['results']['tool_outputs'].items():
            print(f"\n{tool_id}:")
            if 'data' in output and output['data']:
                print(f"  {json.dumps(output['data'], indent=4)}")
            elif 'error' in output:
                print(f"  ERROR: {output['error']}")
        
        print("\n[SYNTHESIZED ANSWER]")
        answer1 = synthesize_answer(response1)
        print(answer1)
        
        # Example 2: Gateway code lookup (testing argument derivation)
        print("\n\n" + "=" * 80)
        print("EXAMPLE 2: Gateway Code Translation (with argument derivation)")
        print("=" * 80)
        
        question2 = "Why was transaction TX-10030 rejected?"
        print(f"\nQuestion: {question2}")
        print("Note: This tests automatic extraction of gateway_code from transaction data")
        print("\n" + "-" * 80)
        
        response2 = plan_and_execute(question2)
        
        print("\n[EXECUTION LOGS - Focus on get_gateway_reason]")
        for log in response2['results']['execution_logs']:
            if log['tool_id'] == 'get_gateway_reason':
                status_symbol = "✓" if log['status'] == "success" else "✗"
                print(f"\n{status_symbol} {log['tool_id']} [{log['status'].upper()}]")
                print(f"  Arguments Used: {json.dumps(log['arguments'], indent=4)}")
                if log['defaults_applied']:
                    print(f"  Defaults Applied:")
                    for arg, default in log['defaults_applied'].items():
                        print(f"    - {arg}: {default}")
                        
        # Show gateway reason result
        gateway_result = response2['results']['tool_outputs'].get('get_gateway_reason')
        if gateway_result and gateway_result.get('data'):
            print("\n[GATEWAY REASON RESULT]")
            data = gateway_result['data']
            print(f"  Code: {data['gateway_code']}")
            print(f"  Reason: {data['reason']}")
            print(f"  Is Approval: {data['is_approval']}")
        
        # Example 3: Missing context (testing default application)
        print("\n\n" + "=" * 80)
        print("EXAMPLE 3: Query Without Complete Context (testing defaults)")
        print("=" * 80)
        
        question3 = "What are compliance rules for high-risk transactions?"
        print(f"\nQuestion: {question3}")
        print("Note: No specific transaction ID, country, or card type provided")
        print("\n" + "-" * 80)
        
        response3 = plan_and_execute(question3)
        
        print("\n[EXTRACTED CONTEXT]")
        print(json.dumps(response3['extracted_context'], indent=2))
        
        print("\n[EXECUTION LOGS - Showing Default Application]")
        for log in response3['results']['execution_logs']:
            status_symbol = "✓" if log['status'] == "success" else "✗"
            print(f"\n{status_symbol} {log['tool_id']} [{log['status'].upper()}]")
            print(f"  Arguments: {json.dumps(log['arguments'], indent=4)}")
            if log['defaults_applied']:
                print(f"  ⚠️  Defaults Applied:")
                for arg, default in log['defaults_applied'].items():
                    print(f"    - {arg}: {default}")
        
        # Example 4: Explicit context override
        print("\n\n" + "=" * 80)
        print("EXAMPLE 4: Direct Gateway Code Lookup")
        print("=" * 80)
        
        question4 = "What does gateway code 62 mean?"
        print(f"\nQuestion: {question4}")
        print("\n" + "-" * 80)
        
        response4 = plan_and_execute(question4)
        
        print("\n[EXECUTION LOGS]")
        for log in response4['results']['execution_logs']:
            status_symbol = "✓" if log['status'] == "success" else "✗"
            print(f"\n{status_symbol} {log['tool_id']} [{log['status'].upper()}]")
            print(f"  Arguments: {json.dumps(log['arguments'], indent=4)}")
            if log['defaults_applied']:
                print(f"  Defaults Applied: {log['defaults_applied']}")
        
        # Show result
        for tool_id, output in response4['results']['tool_outputs'].items():
            if tool_id == 'get_gateway_reason' and output.get('data'):
                print(f"\n[RESULT]")
                data = output['data']
                print(f"  Gateway Code {data['gateway_code']}: {data['reason']}")
        
        print("\n" + "=" * 80)
        print("DEMONSTRATION COMPLETE")
        print("=" * 80)
        print("\nAgent Architecture Summary:")
        print("  • Question → Capabilities mapping (pattern-based)")
        print("  • Greedy tool selection (cost-aware)")
        print("  • Sequential execution with metadata tracking")
        print("  • Intelligent argument handling with defaults")
        print("  • Context enrichment (transaction data propagation)")
        print("  • Detailed execution logging")
        print("\nArgument Handling Features:")
        print("  ✓ Automatic extraction from question")
        print("  ✓ Derivation from previous tool outputs")
        print("  ✓ Intelligent defaults for missing required arguments")
        print("  ✓ Transparent logging of applied defaults")
        print("  ✓ Graceful handling of incomplete context")
        print("\nNext Steps:")
        print("  • Replace greedy planner with quantum optimizer")
        print("  • Add LLM-based question understanding")
        print("  • Implement parallel tool execution")
        print("  • Add caching and memoization")

    demonstrate_agent()

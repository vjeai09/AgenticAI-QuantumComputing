"""
quantum_planner_agent.py

Quantum-Assisted Planner Agent for Agentic Q&A System (AWS Braket Template)

- Uses tool_layer.py and planner_agent.py as dependencies
- QUBO-based tool selection (classical + quantum)
- Modular, readable, and ready for LLM integration
"""

import numpy as np
import logging
import random
from typing import List, Dict, Any, Tuple

# Optional: Import AWS Braket SDK if available
try:
    from braket.ocean_plugin import BraketDWaveSampler, BraketDWaveSamplerQPU
    from dimod import SimulatedAnnealingSampler, BinaryQuadraticModel
    AWS_BRAKET_AVAILABLE = True
except ImportError:
    AWS_BRAKET_AVAILABLE = False
    from dimod import SimulatedAnnealingSampler, BinaryQuadraticModel

# Import tool registry and baseline planner from dependencies
from tool_layer import TOOL_REGISTRY
from planner_agent import (
    map_question_to_capabilities,
    select_tools_greedy,
    fill_missing_arguments,
    prepare_tool_arguments,
    execute_plan,
    extract_context_from_question,
)

# =========================
# Logging Setup
# =========================
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger("quantum_planner")

# =========================
# QUBO Construction Helpers
# =========================
def build_qubo_matrix(
    required_capabilities: List[str],
    tool_registry: Dict[str, Any],
    max_cost: int = 10,
    max_latency: int = 10
) -> Tuple[np.ndarray, List[str]]:
    """
    Build a QUBO matrix for tool selection.
    Each tool is a binary variable (0=skip, 1=use).
    Rewards: reliability, complementarity
    Penalties: cost, latency, redundancy, missing coverage
    Constraints: max cost, max latency
    Returns: (QUBO matrix, tool_id list)
    """
    tool_ids = list(tool_registry.keys())
    n = len(tool_ids)
    Q = np.zeros((n, n))

    # Map tool_id to index
    idx = {tid: i for i, tid in enumerate(tool_ids)}

    # Build a mapping from required capability to tools that provide it
    cap_to_tools = {cap: [] for cap in required_capabilities}
    for i, tid in enumerate(tool_ids):
        tool_caps = tool_registry[tid].get('capabilities', [])
        for cap in required_capabilities:
            if cap in tool_caps:
                cap_to_tools[cap].append(i)

    # Linear terms: reward reliability, penalize cost/latency, reward required capability coverage
    for i, tid in enumerate(tool_ids):
        meta = tool_registry[tid]
        reliability = meta.get('reliability', 0.9)
        cost = meta.get('cost', 1)
        latency = meta.get('latency', 1)
        tool_caps = meta.get('capabilities', [])

        # Reward reliability
        Q[i, i] -= 2.0 * reliability
        # Penalize cost and latency
        Q[i, i] += 1.0 * (cost / max_cost)
        Q[i, i] += 1.0 * (latency / max_latency)

        # Reward for each required capability covered by this tool
        for cap in required_capabilities:
            if cap in tool_caps:
                Q[i, i] -= 4.0  # Strong reward for covering required capability
        # Penalize irrelevant tools
        if not any(cap in tool_caps for cap in required_capabilities):
            Q[i, i] += 2.0

    # Quadratic terms: penalize redundant tools (covering same capability)
    for cap in required_capabilities:
        tools = cap_to_tools[cap]
        for i in tools:
            for j in tools:
                if i < j:
                    Q[i, j] += 4.0  # Strong penalty for redundant tools covering same capability

    # Strong penalty for missing required capabilities (enforce coverage)
    # For each required capability, add a penalty if none of its tools are selected
    # This is done by adding a negative bias to the sum of variables for each capability
    # Penalty: P * (1 - sum x_i for tools covering cap)
    P = 20.0  # Large penalty
    for cap, tools in cap_to_tools.items():
        if not tools:
            continue  # No tool can cover this capability (should not happen)
        for i in tools:
            Q[i, i] -= 2 * P  # Encourage at least one tool for this capability
        for i in tools:
            for j in tools:
                if i < j:
                    Q[i, j] += 2 * P  # Penalize not selecting any tool for this capability

    return Q, tool_ids

# =========================
# QUBO Solver (Classical)
# =========================
def solve_qubo_classical(Q: np.ndarray) -> List[int]:
    """
    Solve QUBO using simulated annealing (dimod).
    Returns binary solution vector.
    """
    n = Q.shape[0]
    # Convert QUBO matrix to dimod BQM
    linear = {i: Q[i, i] for i in range(n)}
    quadratic = {(i, j): Q[i, j] for i in range(n) for j in range(i+1, n) if Q[i, j] != 0}
    bqm = BinaryQuadraticModel(linear, quadratic, 0.0, 'BINARY')
    sampler = SimulatedAnnealingSampler()
    sampleset = sampler.sample(bqm, num_reads=50)
    best = sampleset.first.sample
    return [best[i] for i in range(n)]

# =========================
# QUBO Solver (AWS Braket)
# =========================
def solve_qubo_braket(Q: np.ndarray) -> List[int]:
    """
    Solve QUBO using AWS Braket (D-Wave simulator or QPU).
    Returns binary solution vector.
    """
    if not AWS_BRAKET_AVAILABLE:
        logger.warning("AWS Braket SDK not available. Falling back to classical solver.")
        return solve_qubo_classical(Q)
    n = Q.shape[0]
    linear = {i: Q[i, i] for i in range(n)}
    quadratic = {(i, j): Q[i, j] for i in range(n) for j in range(i+1, n) if Q[i, j] != 0}
    bqm = BinaryQuadraticModel(linear, quadratic, 0.0, 'BINARY')
    # Use Braket local simulator (or QPU if configured)
    sampler = BraketDWaveSampler()
    sampleset = sampler.sample(bqm, num_reads=50)
    best = sampleset.first.sample
    return [best[i] for i in range(n)]

# =========================
# Quantum-Assisted Planner
# =========================
def quantum_assisted_plan(
    question: str,
    context: Dict[str, Any] = None,
    use_braket: bool = False
) -> Dict[str, Any]:
    """
    Quantum-assisted planning for tool selection.
    Returns plan, arguments, and logs.
    """
    if context is None:
        context = extract_context_from_question(question)
    required_capabilities = map_question_to_capabilities(question)
    Q, tool_ids = build_qubo_matrix(required_capabilities, TOOL_REGISTRY)
    logger.info("\n[QUBO MATRIX]\n%s", np.array2string(Q, precision=2, suppress_small=True))
    # Solve QUBO
    if use_braket:
        solution = solve_qubo_braket(Q)
    else:
        solution = solve_qubo_classical(Q)
    # Initial selection from QUBO
    initial_selected_tools = [tid for i, tid in enumerate(tool_ids) if solution[i] == 1]
    # --- Post-process: Remove redundant/expensive tools if their capabilities are fully covered by others ---
    # Sort by (cost, latency) ascending to prefer keeping cheaper/faster tools
    sorted_tools = sorted(initial_selected_tools, key=lambda tid: (TOOL_REGISTRY[tid].get("cost", 1), TOOL_REGISTRY[tid].get("latency", 1)))
    minimal_tools = []
    covered_caps = set()
    for tid in sorted_tools:
        tool_caps = set(TOOL_REGISTRY[tid].get("capabilities", []))
        new_caps = tool_caps & set(required_capabilities) - covered_caps
        if new_caps:
            minimal_tools.append(tid)
            covered_caps.update(new_caps)
        if covered_caps >= set(required_capabilities):
            break
    # If not all required capabilities are covered (shouldn't happen), fall back to initial selection
    if covered_caps >= set(required_capabilities):
        selected_tools = minimal_tools
    else:
        selected_tools = initial_selected_tools

    # --- Further prune: Remove any tool whose capabilities are fully covered by other selected tools ---
    pruned_tools = selected_tools.copy()
    for tid in selected_tools:
        other_tools = [t for t in pruned_tools if t != tid]
        other_caps = set()
        for ot in other_tools:
            other_caps.update(TOOL_REGISTRY[ot].get("capabilities", []))
        this_caps = set(TOOL_REGISTRY[tid].get("capabilities", []))
        # Only remove if ALL of this tool's capabilities are covered by others
        if this_caps and this_caps <= other_caps:
            pruned_tools.remove(tid)
    selected_tools = pruned_tools
    logger.info("\n[SELECTED PLAN] %s", selected_tools)
    # Compute coverage achieved
    achieved_coverage = set()
    for tid in selected_tools:
        achieved_coverage.update(TOOL_REGISTRY[tid].get("capabilities", []))
    logger.info("[COVERAGE] Achieved: %s\n[REQUIRED]: %s", achieved_coverage, set(required_capabilities))
    # Prepare arguments (with default filling)
    plan_args = {}
    defaults_applied = {}
    for tid in selected_tools:
        result = prepare_tool_arguments(tid, context)
        if isinstance(result, tuple) and len(result) == 2:
            args, defaults = result
        else:
            args = result
            defaults = {}
        plan_args[tid] = args
        if defaults:
            defaults_applied[tid] = defaults
    if defaults_applied:
        logger.info("\n[DEFAULT ARGUMENTS APPLIED]\n%s", defaults_applied)
    # Compute plan cost and latency
    plan_cost = sum(TOOL_REGISTRY[tid].get("cost", 1) for tid in selected_tools)
    plan_latency = sum(TOOL_REGISTRY[tid].get("latency", 1) for tid in selected_tools)
    logger.info("[PLAN COST] %d, [PLAN LATENCY] %d", plan_cost, plan_latency)
    return {
        "plan": selected_tools,
        "plan_args": plan_args,
        "defaults_applied": defaults_applied,
        "qubo_matrix": Q,
        "solution": solution,
        "required_capabilities": required_capabilities,
        "achieved_coverage": achieved_coverage,
        "plan_cost": plan_cost,
        "plan_latency": plan_latency,
    }

# =========================
# Plan Comparison & Logging
# =========================
def compare_plans(
    question: str,
    context: Dict[str, Any] = None,
    use_braket: bool = False
) -> None:
    """
    Compare baseline greedy planner vs quantum-assisted planner.
    Logs plan, cost, latency, and coverage.
    """
    logger.info("\n==============================\nQUESTION: %s\n==============================", question)
    # Baseline Greedy Planner
    required_capabilities = map_question_to_capabilities(question)
    greedy_plan = select_tools_greedy(required_capabilities, max_tools=5)
    logger.info("\n[BASELINE GREEDY PLAN] %s", greedy_plan)
    # Quantum-Assisted Planner
    qa_result = quantum_assisted_plan(question, context, use_braket)
    qa_plan = qa_result["plan"]
    qa_coverage = qa_result["achieved_coverage"]
    qa_cost = qa_result["plan_cost"]
    qa_latency = qa_result["plan_latency"]
    greedy_cost = sum(TOOL_REGISTRY[tid].get("cost", 1) for tid in greedy_plan)
    greedy_latency = sum(TOOL_REGISTRY[tid].get("latency", 1) for tid in greedy_plan)
    greedy_coverage = set()
    for tid in greedy_plan:
        greedy_coverage.update(TOOL_REGISTRY[tid].get("capabilities", []))
    logger.info("\n[COMPARISON]")
    logger.info("Greedy Plan:   Cost=%d, Latency=%d, Coverage=%s", greedy_cost, greedy_latency, greedy_coverage)
    logger.info("Quantum Plan:  Cost=%d, Latency=%d, Coverage=%s", qa_cost, qa_latency, qa_coverage)
    logger.info("Coverage Delta: %s", qa_coverage - greedy_coverage)
    logger.info("==============================\n")

# =========================
# Main Demonstration
# =========================
def main():
    """
    Demonstrate quantum-assisted planner vs baseline greedy planner.
    """
    sample_questions = [
        "Why was transaction TX-10025 rejected?",
        "What are compliance rules for high-risk transactions?"
    ]
    for q in sample_questions:
        compare_plans(q, use_braket=False)  # Set to True to use AWS Braket if available

if __name__ == "__main__":
    main()

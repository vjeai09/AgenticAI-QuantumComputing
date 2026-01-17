"""
Agentic Q&A: Greedy vs Quantum Planner
Demo showing quantum-assisted planning optimizations for Agentic QA.
"""

import streamlit as st
import pandas as pd
import json
from typing import List

from tool_layer import TOOL_REGISTRY
from planner_agent import (
    select_tools_greedy,
    execute_plan,
    synthesize_answer,
    extract_context_from_question
)
from quantum_planner_agent import quantum_assisted_plan
from llm_capability_extractor import extract_required_capabilities

# ---------------------------
# Streamlit Setup
# ---------------------------
st.set_page_config(page_title="Agentic Q&A Demo", layout="wide")
st.title("Agentic Q&A: Greedy vs Quantum Planner")
st.markdown(
    "Demo showing how quantum-assisted planning can optimize tool orchestration "
    "for Agentic QA systems.\n\n"
    "Greedy planner executes sequentially, quantum planner optimizes for coverage, "
    "latency, and cost. Quantum Planner may skip low-impact tools or reorder for efficiency."
)

# ---------------------------
# Load transactions
# ---------------------------
@st.cache_data
def load_transactions(filepath="data/transactions.csv"):
    df = pd.read_csv(filepath)
    return df

transactions_df = load_transactions()
transaction_ids = transactions_df["transaction_id"].tolist()

# ---------------------------
# Helper Functions
# ---------------------------
def human_readable_answer(tool_outputs: dict):
    if not tool_outputs:
        return "No answer available."
    lines = []
    for tool, output in tool_outputs.items():
        if isinstance(output, dict):
            summary = [f"{k}: {v}" for k, v in output.items()]
            lines.append(f"**{tool}** → " + ", ".join(summary))
        else:
            lines.append(f"**{tool}** → {output}")
    return "\n".join(lines)

def plan_timeline(plan: List[str], executed: List[str] = None):
    """Show timeline, mark skipped tools if any."""
    lines = []
    for i, tool in enumerate(plan):
        if executed is not None and tool not in executed:
            lines.append(f"{i+1}. {tool} ⚠ Skipped")
        else:
            lines.append(f"{i+1}. {tool} ✅")
    return "\n".join(lines)

def coverage_badges(coverage: set):
    return " ".join([f"✅ {cap}" for cap in coverage])

def download_json(label, data, filename, demo_id=""):
    st.download_button(
        label,
        json.dumps(data, indent=2, default=str),
        file_name=filename,
        mime="application/json",
        key=f"{label}_{demo_id}"
    )

# ---------------------------
# Main Demo Function
# ---------------------------
def run_demo(tx_row):
    tx_id = tx_row["transaction_id"]
    status = tx_row["status"]
    st.markdown(f"### Transaction ID: {tx_id} | Status: {status}")

    question = f"Why was transaction {tx_id} rejected?" if status == "REJECTED" else f"What happened with transaction {tx_id}?"
    # For TX-QUANTUM-WIN, use demo_required_capabilities if present
    if "demo_required_capabilities" in tx_row and isinstance(tx_row["demo_required_capabilities"], str):
        # If loaded from CSV, it may be a string representation of a list
        import ast
        required_capabilities = ast.literal_eval(tx_row["demo_required_capabilities"])
    elif "demo_required_capabilities" in tx_row:
        required_capabilities = tx_row["demo_required_capabilities"]
    else:
        required_capabilities = extract_required_capabilities(question)
    st.markdown("**Required Capabilities:**")
    st.write(", ".join(required_capabilities))

    context = {"transaction_id": tx_id}

    # --- Greedy Planner ---
    # Step-by-step greedy selection
    from planner_agent import get_tools_by_capability
    greedy_steps = []
    uncovered = set(required_capabilities)
    selected = []
    while uncovered and len(selected) < 5:
        best_tool = None
        best_score = -1
        best_coverage = set()
        candidate_tools = set()
        for cap in uncovered:
            candidate_tools.update(get_tools_by_capability(cap))
        candidate_tools -= set(selected)
        for tool_id in candidate_tools:
            tool_info = TOOL_REGISTRY[tool_id]
            tool_caps = set(tool_info["capabilities"])
            coverage = tool_caps & uncovered
            coverage_count = len(coverage)
            if coverage_count == 0:
                continue
            cost = tool_info["cost"]
            reliability = tool_info["reliability"]
            score = (coverage_count * 100) - (cost * 10) + (reliability * 5)
            if score > best_score:
                best_score = score
                best_tool = tool_id
                best_coverage = coverage
        if best_tool:
            greedy_steps.append({
                "selected_tool": best_tool,
                "covered": list(best_coverage),
                "remaining": list(uncovered - best_coverage),
                "score": best_score
            })
            selected.append(best_tool)
            uncovered -= best_coverage
        else:
            break
    greedy_plan = selected
    greedy_results = execute_plan(greedy_plan, context)
    greedy_coverage = set()
    for tid in greedy_plan:
        greedy_coverage.update(TOOL_REGISTRY[tid].get("capabilities", []))
    greedy_cost = sum(TOOL_REGISTRY[tid].get("cost", 1) for tid in greedy_plan)
    greedy_latency = sum(TOOL_REGISTRY[tid].get("latency", 1) for tid in greedy_plan)

    # --- Quantum Planner ---
    qa_result = quantum_assisted_plan(question, context, use_braket=False)
    qa_plan = qa_result["plan"]
    qa_results = execute_plan(qa_plan, context)
    qa_coverage = qa_result["achieved_coverage"]
    qa_cost = qa_result["plan_cost"]
    qa_latency = qa_result["plan_latency"]
    # Step-by-step quantum selection details
    quantum_steps = []
    # Step 1: QUBO solution
    quantum_steps.append({
        "step": "QUBO Solution",
        "qubo_matrix": qa_result.get("qubo_matrix"),
        "solution": qa_result.get("solution"),
        "initial_selected_tools": qa_result.get("solution"),
        "tool_ids": qa_result.get("plan", [])
    })
    # Step 2: Post-processing (minimal set)
    quantum_steps.append({
        "step": "Post-processing (prune redundant tools)",
        "final_plan": qa_plan
    })

    # Determine skipped tools
    skipped_tools = [t for t in qa_plan if t not in greedy_plan or t not in qa_plan]

    # --- Side-by-Side Display ---
    col1, col2 = st.columns(2)

    # Greedy column
    with col1:
        st.subheader("Baseline Greedy Planner")
        with st.expander("🟢 Step-by-step Greedy Selection", expanded=True):
            for i, step in enumerate(greedy_steps):
                st.markdown(f"<div style='background-color:#e6ffe6;padding:10px;border-radius:8px;margin-bottom:8px;'>"
                            f"<b>Step {i+1}:</b> <span style='color:#228B22;'>Selected <b>{step['selected_tool']}</b></span> "
                            f"<br>🧩 <b>Covered:</b> <span style='color:#006400;'>{', '.join(step['covered'])}</span>"
                            f"<br>🕳️ <b>Remaining:</b> <span style='color:#b8860b;'>{', '.join(step['remaining']) if step['remaining'] else 'None'}</span>"
                            f"<br>⭐ <b>Score:</b> <span style='color:#4682b4;'>{step['score']}</span>"
                            f"</div>", unsafe_allow_html=True)
        st.markdown("**Plan Timeline:**")
        st.text(plan_timeline(greedy_plan))
        st.markdown(f"**Coverage:** {coverage_badges(greedy_coverage)}")
        st.markdown(f"**Cost:** {greedy_cost} | **Latency:** {greedy_latency}")
        st.markdown("**Answer:**")
        st.markdown(human_readable_answer(greedy_results.get("tool_outputs", {})))
        download_json("Download Greedy Results", greedy_results, f"{tx_id}_greedy.json", tx_id)

    # Quantum column
    with col2:
        st.subheader("Quantum-Assisted Planner")
        with st.expander("🔵 Step-by-step Quantum Selection", expanded=True):
            for idx, step in enumerate(quantum_steps):
                if step["step"] == "QUBO Solution":
                    st.markdown(f"<div style='background-color:#d0e6ff;padding:12px 10px 12px 10px;border-radius:8px;margin-bottom:8px;'>"
                                f"<b style='color:#003366;'>Step 1: QUBO Solution</b> <br>"
                                f"🧮 <b style='color:#003366;'>QUBO Matrix:</b> <span style='font-size:11px;color:#222;'>{str(step['qubo_matrix'])}</span>"
                                f"<br>🔢 <b style='color:#003366;'>Solution Vector:</b> <span style='color:#003399;font-weight:bold;background:#fff;padding:2px 6px;border-radius:4px;'>{step['solution']}</span>"
                                f"</div>", unsafe_allow_html=True)
                elif step["step"] == "Post-processing (prune redundant tools)":
                    st.markdown(f"<div style='background-color:#e6f0ff;padding:10px;border-radius:8px;margin-bottom:8px;'>"
                                f"<b>Step 2: Pruning Redundant Tools</b> <br>"
                                f"✂️ <b>Final Plan after Pruning:</b> <span style='color:#0057b7;'>{', '.join(step['final_plan'])}</span>"
                                f"</div>", unsafe_allow_html=True)
        st.markdown("**Optimized Plan Timeline:**")
        st.text(plan_timeline(qa_plan, executed=qa_plan))
        st.markdown(f"**Coverage:** {coverage_badges(qa_coverage)}")
        st.markdown(f"**Cost:** {qa_cost} | **Latency:** {qa_latency}")
        st.markdown("**Answer:**")
        st.markdown(human_readable_answer(qa_results.get("tool_outputs", {})))
        download_json("Download Quantum Results", qa_results, f"{tx_id}_quantum.json", tx_id)

    # Show coverage delta
    missing = greedy_coverage - qa_coverage
    extra = qa_coverage - greedy_coverage
    if missing:
        st.markdown(f"<span style='color:red'>Missing in Quantum: {missing}</span>", unsafe_allow_html=True)
    else:
        st.markdown("<span style='color:green'>Quantum plan covers all capabilities.</span>", unsafe_allow_html=True)
    if extra:
        st.markdown(f"<span style='color:green'>Extra in Quantum: {extra}</span>", unsafe_allow_html=True)

    # Quantum Advantage Section
    cost_saving = greedy_cost - qa_cost
    latency_saving = greedy_latency - qa_latency
    if cost_saving > 0 or latency_saving > 0:
        st.success(f"🎉 <b>Quantum Advantage!</b> Saved Cost: <span style='color:green;font-weight:bold'>{cost_saving}</span>, Saved Latency: <span style='color:green;font-weight:bold'>{latency_saving}</span>", unsafe_allow_html=True)
        if st.button(f"Simulate Quantum Optimization for {tx_id}"):
            st.balloons()
            st.info("The quantum planner found a more efficient plan by skipping or reordering tools to minimize cost and latency.")
    else:
        st.info("No quantum advantage for this transaction.")

    # Explain Plan Buttons
    with st.expander("Why this Greedy Plan?"):
        st.write("The greedy planner executes tools in a fixed, sequential order, regardless of overlap or cost. It does not optimize for tool overlap or cost savings.")
        st.write(f"Plan: {' → '.join(greedy_plan)}")
    with st.expander("Why this Quantum Plan?"):
        st.write("The quantum planner optimizes the tool sequence to minimize total cost and latency, possibly skipping redundant or expensive tools. It uses a QUBO-based approach to find the most efficient plan.")
        st.write(f"Plan: {' → '.join(qa_plan)}")

# ---------------------------
# Streamlit UI
# ---------------------------
def main():
    st.info("Select a transaction and press the button to compare planners.")
    selected_tx = st.selectbox("Pick a transaction:", transaction_ids)
    if st.button("Compare Greedy vs Quantum Planner"):
        tx_row = transactions_df[transactions_df["transaction_id"] == selected_tx].iloc[0]
        run_demo(tx_row)
    else:
        st.markdown(
            "> Select a transaction and click 'Compare Greedy vs Quantum Planner' to see the side-by-side results."
        )

if __name__ == "__main__":
    main()

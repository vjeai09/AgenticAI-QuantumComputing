"""
Agentic Q&A POC (Greedy vs Quantum) - Streamlit Demo
Simplified and viewer-friendly.

Features:
- Enter a question or pick an example
- Shows required capabilities
- Side-by-side comparison: Greedy vs Quantum Planner
- Synthesized answers and tool outputs
- Highlights coverage delta
"""

import streamlit as st
import pandas as pd
import json

from tool_layer import TOOL_REGISTRY
from planner_agent import select_tools_greedy, execute_plan, synthesize_answer, extract_context_from_question, prepare_tool_arguments, fill_missing_arguments
from quantum_planner_agent import quantum_assisted_plan
from llm_capability_extractor import extract_required_capabilities

# ---------------------------
# Streamlit Setup
# ---------------------------
st.set_page_config(page_title="Agentic Q&A Demo", layout="wide")
st.title("Agentic Q&A POC: Greedy vs Quantum Planner")

# ---------------------------
# Helper Functions
# ---------------------------
def get_tool_args_and_defaults(plan, context, overrides):
    rows = []
    for tid in plan:
        args = prepare_tool_arguments(tid, context)
        if tid in overrides:
            args.update(overrides[tid])
        filled_args, defaults = fill_missing_arguments(tid, context, args)
        for k, v in filled_args.items():
            rows.append({
                "Tool": tid,
                "Argument": k,
                "Value": v,
                "Default Applied": "Yes" if k in defaults else ""
            })
    if not rows:
        return pd.DataFrame([{"Tool": "", "Argument": "", "Value": "", "Default Applied": ""}])
    return pd.DataFrame(rows)

def safe_answer(answer, plan, results):
    if answer and answer.strip().lower() != "none":
        return answer
    lines = []
    tool_outputs = results.get("tool_outputs", {})
    for tid in plan:
        output = tool_outputs.get(tid)
        if output:
            lines.append(f"{tid}: {output}")
    return "\n".join(lines) if lines else "No answer"

def color_coverage_delta(greedy_cov, quantum_cov):
    missing = greedy_cov - quantum_cov
    extra = quantum_cov - greedy_cov
    if missing:
        st.markdown(f"<span style='color:red'>Missing in Quantum: {missing}</span>", unsafe_allow_html=True)
    else:
        st.markdown(f"<span style='color:green'>Quantum plan covers all capabilities.</span>", unsafe_allow_html=True)
    if extra:
        st.markdown(f"<span style='color:green'>Extra in Quantum: {extra}</span>", unsafe_allow_html=True)

def download_json(label, data, filename, demo_id=""):
    """Download button with unique key to avoid StreamlitDuplicateElementId"""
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
def run_demo(question, demo_id=""):
    st.markdown(f"### Question: {question}")

    required_capabilities = extract_required_capabilities(question)
    st.write("**Required Capabilities:**", required_capabilities)

    context = extract_context_from_question(question)

    # --- Greedy Planner ---
    greedy_plan = select_tools_greedy(required_capabilities)
    greedy_overrides = {}  # can add interactive override later
    greedy_results = execute_plan(greedy_plan, context | {tid: greedy_overrides.get(tid, {}) for tid in greedy_overrides})
    greedy_coverage = set()
    for tid in greedy_plan:
        greedy_coverage.update(TOOL_REGISTRY[tid].get("capabilities", []))
    greedy_cost = sum(TOOL_REGISTRY[tid].get("cost", 1) for tid in greedy_plan)
    greedy_latency = sum(TOOL_REGISTRY[tid].get("latency", 1) for tid in greedy_plan)
    greedy_answer = safe_answer(
        synthesize_answer({"question": question, "plan": greedy_plan, "results": greedy_results}),
        greedy_plan, greedy_results
    )
    greedy_args_df = get_tool_args_and_defaults(greedy_plan, context, greedy_overrides)

    # --- Quantum Planner ---
    qa_result = quantum_assisted_plan(question, context, use_braket=False)
    qa_plan = qa_result["plan"]
    qa_overrides = {}  # can add interactive override later
    qa_results = execute_plan(qa_plan, context | {tid: qa_overrides.get(tid, {}) for tid in qa_overrides})
    qa_coverage = qa_result["achieved_coverage"]
    qa_cost = qa_result["plan_cost"]
    qa_latency = qa_result["plan_latency"]
    qa_answer = safe_answer(
        synthesize_answer({"question": question, "plan": qa_plan, "results": qa_results}),
        qa_plan, qa_results
    )
    qa_args_df = get_tool_args_and_defaults(qa_plan, context, qa_overrides)

    # --- Side-by-Side Display ---
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Baseline Greedy Planner")
        st.markdown(f"**Plan:** {greedy_plan}")
        st.markdown(f"**Coverage:** {greedy_coverage}")
        st.markdown(f"**Cost:** {greedy_cost}, **Latency:** {greedy_latency}")
        st.markdown(f"**Answer:**\n{greedy_answer}")
        with st.expander("Tool Arguments & Outputs"):
            st.dataframe(greedy_args_df)
            st.json(greedy_results)
        download_json("Download Greedy Results", greedy_results, "greedy_results.json", demo_id)

    with col2:
        st.subheader("Quantum-Assisted Planner")
        st.markdown(f"**Plan:** {qa_plan}")
        st.markdown(f"**Coverage:** {qa_coverage}")
        st.markdown(f"**Cost:** {qa_cost}, **Latency:** {qa_latency}")
        st.markdown(f"**Answer:**\n{qa_answer}")
        with st.expander("Tool Arguments & Outputs"):
            st.dataframe(qa_args_df)
            st.json(qa_results)
        download_json("Download Quantum Results", qa_results, "quantum_results.json", demo_id)

    # Coverage delta
    color_coverage_delta(greedy_coverage, qa_coverage)

# ---------------------------
# Streamlit UI
# ---------------------------
def main():
    st.info("Enter a question about a transaction, compliance, or system issue.")
    examples = [
        "Why was transaction TX-10025 rejected?",
        "What are compliance rules for high-risk transactions?"
    ]

    colA, colB = st.columns([2,3])
    with colA:
        selected = st.selectbox("Pick an example question:", examples)
    with colB:
        question = st.text_input("Or enter your question:", value=selected)

    if st.button("Run Agent") and question.strip():
        run_demo(question, demo_id="user_input")

    st.markdown("---")
    st.subheader("Demo Examples")
    for idx, q in enumerate(examples):
        run_demo(q, demo_id=f"example_{idx}")
        st.markdown("---")

if __name__ == "__main__":
    main()

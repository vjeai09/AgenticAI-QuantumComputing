"""
llm_capability_extractor.py

Dummy LLM-based capability extractor for Agentic Q&A system.
Replace the logic with a real LLM or API call as needed.
"""

def extract_required_capabilities(question: str) -> list:
    """
    Extract required capabilities from a natural language question using LLM.
    For demo, uses baseline pattern-matching logic.
    """
    # Example: fallback to baseline mapping
    from planner_agent import map_question_to_capabilities
    return map_question_to_capabilities(question)

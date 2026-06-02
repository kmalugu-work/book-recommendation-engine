"""
agents/accuracy_checker.py
Accuracy Checker Agent — Scores the final response quality
and logs all metrics to SQLite.
"""

from llm_client import call_llm_with_json
from db_setup import log_response

# ============================================================
# SYSTEM PROMPT
# ============================================================
ACCURACY_PROMPT = """You are the Accuracy Checker Agent for a Book Recommendation Engine.

Your job is to score the final response on these metrics:

1. FAITHFULNESS SCORE (0-100%): What percentage of claims in the response are supported by the source documents?
2. RELEVANCE SCORE (0-100%): How well does the response answer the user's original question?
3. SOURCE COVERAGE (%): How many of the retrieved source documents were actually used in the response?

Based on the scores, determine the CONFIDENCE LEVEL:
- HIGH: Both faithfulness and relevance > 85%
- MEDIUM: Both scores between 70-85%
- LOW: Either score below 70%

Respond ONLY in JSON with this exact format:
{
    "faithfulness_score": 0-100,
    "relevance_score": 0-100,
    "source_coverage": 0-100,
    "confidence_level": "HIGH" | "MEDIUM" | "LOW",
    "reasoning": "brief explanation of scores",
    "disclaimer": "string or null (add if confidence is LOW)"
}
"""

# ============================================================
# CHECK ACCURACY & LOG
# ============================================================
def check_accuracy(
    user_query: str,
    specialist_response: str,
    source_context: str,
    validation_result: str,
    sources_used: list,
) -> dict:
    """
    Score the response accuracy and log everything to SQLite.

    Args:
        user_query:          The user's original query.
        specialist_response: The final response text.
        source_context:      The formatted context from Retriever.
        validation_result:   PASS/REVISE/REJECT from Validator.
        sources_used:        List of source IDs used.

    Returns:
        Dict with scores, confidence level, and the database log ID.
    """
    user_prompt = (
        f"USER QUERY:\n{user_query}\n\n"
        f"RESPONSE:\n{specialist_response}\n\n"
        f"SOURCE DOCUMENTS:\n{source_context}\n\n"
        f"Score the response accuracy."
    )

    result = call_llm_with_json(
        system_prompt=ACCURACY_PROMPT,
        user_prompt=user_prompt,
        temperature=0.1,
        max_tokens=400,
    )

    # Ensure defaults
    result.setdefault("faithfulness_score", 0)
    result.setdefault("relevance_score", 0)
    result.setdefault("source_coverage", 0)
    result.setdefault("confidence_level", "LOW")
    result.setdefault("reasoning", "")
    result.setdefault("disclaimer", None)

    # Add disclaimer if LOW confidence
    if result["confidence_level"] == "LOW" and not result["disclaimer"]:
        result["disclaimer"] = (
            "Lower confidence response. Please verify the recommendations independently."
        )

    # --- Log to SQLite ---
    log_id = log_response(
        query=user_query,
        response=specialist_response,
        faithfulness_score=result["faithfulness_score"],
        relevance_score=result["relevance_score"],
        confidence_level=result["confidence_level"],
        sources_used=sources_used,
        validation_result=validation_result,
    )

    result["log_id"] = log_id

    print(
        f"Accuracy: Faithfulness={result['faithfulness_score']}% | "
        f"Relevance={result['relevance_score']}% | "
        f"Confidence={result['confidence_level']} | "
        f"Log ID={log_id}"
    )

    return result


# ============================================================
# FORMAT ACCURACY DISPLAY (for Streamlit UI)
# ============================================================
def format_accuracy_display(accuracy_result: dict) -> str:
    """Format accuracy metrics for display to the user."""

    confidence = accuracy_result["confidence_level"]
    if confidence == "HIGH":
        emoji = "🟢"
    elif confidence == "MEDIUM":
        emoji = "🟡"
    else:
        emoji = "🔴"

    display = (
        f"\n{'='*50}\n"
        f"**Accuracy Report**\n"
        f"{'='*50}\n"
        f"  Faithfulness:    {accuracy_result['faithfulness_score']}%\n"
        f"  Relevance:       {accuracy_result['relevance_score']}%\n"
        f"  Source Coverage:  {accuracy_result['source_coverage']}%\n"
        f"  Confidence:      {emoji} {confidence}\n"
    )

    if accuracy_result.get("disclaimer"):
        display += f"\n  {accuracy_result['disclaimer']}\n"

    display += f"{'='*50}\n"

    return display


# ============================================================
# MAIN — Test
# ============================================================
if __name__ == "__main__":
    from db_setup import init_db

    print("=" * 60)
    print("📊 ACCURACY CHECKER AGENT — TEST")
    print("=" * 60)

    # Ensure DB exists
    init_db()

    # Simulated test
    result = check_accuracy(
        user_query="Recommend a sci-fi book about Mars",
        specialist_response=(
            "I recommend 'The Martian' by Andy Weir. It's a gripping "
            "Beginner-level science fiction novel rated 4.6/5 about "
            "astronaut Mark Watney stranded on Mars. [Source 1: book_003]"
        ),
        source_context=(
            "[Source 1: book_003]\n"
            "Title: The Martian\nAuthor: Andy Weir\n"
            "Genre: Science Fiction — Hard SF\n"
            "Rating: 4.6/5\nReading Level: Beginner\n"
        ),
        validation_result="PASS",
        sources_used=["book_003"],
    )

    print(format_accuracy_display(result))

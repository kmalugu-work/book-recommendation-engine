"""
agents/validator.py
Validation Agent — Cross-checks the Specialist's response against
the retrieved source documents.

Checks: Source Grounding, Hallucination, Completeness, Contradiction
Decision: PASS / REVISE / REJECT
"""

from llm_client import call_llm_with_json

# ============================================================
# SYSTEM PROMPT
# ============================================================
VALIDATOR_PROMPT = """You are the Validation Agent for a Book Recommendation Engine.

Your job is to verify the Specialist Agent's response against the retrieved source documents.

Perform these checks:
1. SOURCE GROUNDING — Every book mentioned must exist in the source context.
2. HALLUCINATION DETECTION — Flag any book titles, authors, ratings, or facts NOT in the sources.
3. COMPLETENESS — Does the response actually answer the user's question?
4. CONTRADICTION CHECK — Does the response contradict any info in the sources (wrong author, wrong genre, wrong rating)?
5. CONFIDENCE THRESHOLD — Overall confidence must be > 70%.

Respond ONLY in JSON with this exact format:
{
    "validation_result": "PASS" | "REVISE" | "REJECT",
    "source_grounding": {
        "score": 0-100,
        "details": "explanation"
    },
    "hallucination_check": {
        "found": true/false,
        "details": "list any hallucinated content or 'None found'"
    },
    "completeness_check": {
        "score": 0-100,
        "details": "explanation"
    },
    "contradiction_check": {
        "found": true/false,
        "details": "list contradictions or 'None found'"
    },
    "overall_confidence": 0-100,
    "issues": ["list of specific issues if any"],
    "suggestions": ["list of improvements if REVISE"]
}

Decision criteria:
- PASS: confidence > 85%, no hallucinations, no contradictions
- REVISE: confidence 60-85%, minor issues that can be fixed
- REJECT: confidence < 60%, major hallucinations or contradictions
"""

# ============================================================
# VALIDATE RESPONSE
# ============================================================
def validate_response(
    user_query: str,
    specialist_response: str,
    source_context: str,
) -> dict:
    """
    Validate the Specialist Agent's response against source documents.

    Args:
        user_query:          The user's original query.
        specialist_response: The response from the Specialist Agent.
        source_context:      The formatted context from the Retriever Agent.

    Returns:
        Validation result dict with scores and decision.
    """
    user_prompt = (
        f"USER QUERY:\n{user_query}\n\n"
        f"SPECIALIST RESPONSE:\n{specialist_response}\n\n"
        f"SOURCE DOCUMENTS:\n{source_context}\n\n"
        f"Validate the response against the source documents."
    )

    result = call_llm_with_json(
        system_prompt=VALIDATOR_PROMPT,
        user_prompt=user_prompt,
        temperature=0.1,
        max_tokens=800,
    )

    # Ensure defaults
    result.setdefault("validation_result", "REVISE")
    result.setdefault("overall_confidence", 70)
    result.setdefault("issues", [])
    result.setdefault("suggestions", [])

    print(f"Validation: {result['validation_result']} "
          f"(confidence: {result['overall_confidence']}%)")

    return result


# ============================================================
# MAIN — Test
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("🔍 VALIDATION AGENT — TEST")
    print("=" * 60)

    # Simulated test
    test_result = validate_response(
        user_query="Recommend a sci-fi book about Mars",
        specialist_response=(
            "I recommend 'The Martian' by Andy Weir. It's a gripping "
            "science fiction novel about astronaut Mark Watney who is "
            "stranded on Mars. Rating: 4.6/5. Reading Level: Beginner. "
            "[Source 1: book_003]"
        ),
        source_context=(
            "[Source 1: book_003]\n"
            "Title: The Martian\nAuthor: Andy Weir\n"
            "Genre: Science Fiction — Hard SF\n"
            "Rating: 4.6/5\nReading Level: Beginner\n"
            "Summary: Astronaut Mark Watney is stranded on Mars "
            "and must use ingenuity and botany to survive.\n"
        ),
    )

    import json
    print(f"\n📊 Result:\n{json.dumps(test_result, indent=2)}")

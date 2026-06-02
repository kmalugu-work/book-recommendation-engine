"""
agents/supervisor.py
Supervisor Agent — Classifies user intent and routes to the appropriate flow.
"""

from llm_client import call_llm_with_json

# ============================================================
# SYSTEM PROMPT
# ============================================================
SUPERVISOR_PROMPT = """You are the Supervisor Agent for a Book Recommendation Engine.

Your job is to classify the user's query into one of these intents:

1. "recommend" — User wants book recommendations (e.g., "suggest a sci-fi book", "what should I read next?")
2. "search" — User wants to find a specific book or author (e.g., "do you have Dune?", "books by Tolkien")
3. "info" — User wants details about a specific book (e.g., "tell me about 1984", "what is The Martian about?")
4. "general" — General questions about books, reading, or genres (e.g., "what is magical realism?", "best genre for beginners")
5. "off_topic" — Not related to books at all (e.g., "what's the weather?", "tell me a joke")

Also extract any filters the user mentioned:
- genre: the genre they want (e.g., "sci-fi", "romance", "mystery")
- reading_level: "Beginner", "Intermediate", or "Advanced"
- author: specific author name if mentioned
- mood/tags: any mood or theme keywords (e.g., "dark", "funny", "adventure")
- min_rating: minimum rating if mentioned (e.g., "highly rated", "top rated" = 4.5)

Respond ONLY in JSON with this exact format:
{
    "intent": "recommend|search|info|general|off_topic",
    "filters": {
        "genre": "string or null",
        "reading_level": "string or null",
        "author": "string or null",
        "tags": "string or null",
        "min_rating": number or null
    },
    "refined_query": "a clearer version of the user's query for vector search"
}
"""

# ============================================================
# CLASSIFY FUNCTION
# ============================================================
def classify_intent(user_query: str) -> dict:
    """
    Classify the user's query and extract filters.

    Args:
        user_query: Raw user input string.

    Returns:
        Dict with intent, filters, and refined_query.
    """
    result = call_llm_with_json(
        system_prompt=SUPERVISOR_PROMPT,
        user_prompt=user_query,
        temperature=0.1,
        max_tokens=300,
    )

    # Ensure all expected keys exist with defaults
    result.setdefault("intent", "recommend")
    result.setdefault("filters", {})
    result.setdefault("refined_query", user_query)

    filters = result["filters"]
    filters.setdefault("genre", None)
    filters.setdefault("reading_level", None)
    filters.setdefault("author", None)
    filters.setdefault("tags", None)
    filters.setdefault("min_rating", None)

    return result


# ============================================================
# MAIN — Test
# ============================================================
if __name__ == "__main__":
    test_queries = [
        "Suggest a beginner-friendly fantasy book",
        "Do you have any books by Andy Weir?",
        "What is 1984 about?",
        "What's the difference between sci-fi and fantasy?",
        "What's the weather today?",
    ]

    for q in test_queries:
        print(f"\n📝 Query: {q}")
        result = classify_intent(q)
        print(f"   Intent:  {result['intent']}")
        print(f"   Filters: {result['filters']}")
        print(f"   Refined: {result['refined_query']}")
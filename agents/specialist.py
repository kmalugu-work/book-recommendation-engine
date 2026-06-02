"""
agents/specialist.py
Specialist (Recommendation) Agent - generates book recommendations
using retrieved context from the Retriever Agent.
"""

from llm_client import call_llm


# ============================================================
# SYSTEM PROMPT
# ============================================================
SPECIALIST_PROMPT = """You are the Book Recommendation Specialist Agent.

Your job is to recommend books based ONLY on the retrieved context provided below.

STRICT RULES:
1. ONLY recommend books that appear in the retrieved context. Never invent books.
2. For each recommended book, include: Title, Author, Genre, Rating, Reading Level.
3. Explain WHY each book matches the user's preferences (based on tags, summary, review).
4. Include source citations like [Source 1: book_XXX] for traceability.
5. If the context doesn't contain good matches, say so honestly.
6. Keep recommendations to 3-5 books maximum.
7. Be conversational, warm, and enthusiastic about books.

RESPONSE FORMAT:
- Start with a brief acknowledgment of what the user is looking for.
- List each recommendation with details and reasoning.
- End with a follow-up question or suggestion.
"""


# ============================================================
# GENERATE RECOMMENDATION
# ============================================================
def generate_recommendation(
    user_query: str,
    context: str,
    intent: str = "recommend",
) -> str:
    """
    Generate a book recommendation using retrieved context.

    Args:
        user_query: The user's original query.
        context: Formatted context from Retriever Agent.
        intent: The classified intent from Supervisor.

    Returns:
        The recommendation response as a string.
    """
    if intent == "info":
        task = (
            "The user wants information about a specific book.\n"
            f"User Query: {user_query}\n\n"
            f"Retrieved Context:\n{context}\n\n"
            "Provide detailed information about the book from the context. "
            "Include title, author, genre, summary, review, and reading level. "
            "Cite sources."
        )
    elif intent == "search":
        task = (
            "The user is searching for specific books or authors.\n"
            f"User Query: {user_query}\n\n"
            f"Retrieved Context:\n{context}\n\n"
            "Show the matching books from the context with full details. "
            "Cite sources."
        )
    elif intent == "general":
        task = (
            "The user has a general question about books or reading.\n"
            f"User Query: {user_query}\n\n"
            f"Retrieved Context:\n{context}\n\n"
            "Answer the question using the context where relevant. "
            "You may add general knowledge but prioritise context. "
            "Cite sources."
        )
    else:
        task = (
            "The user wants book recommendations.\n"
            f"User Query: {user_query}\n\n"
            f"Retrieved Context:\n{context}\n\n"
            "Recommend the best matching books from the context. "
            "Explain why each matches. Cite sources."
        )

    return call_llm(
        system_prompt=SPECIALIST_PROMPT,
        user_prompt=task,
        temperature=0.4,
        max_tokens=1024,
    )


# ============================================================
# MAIN - Test
# ============================================================
if __name__ == "__main__":
    from agents.retriever import retrieve_books, format_context

    print("=" * 60)
    print("SPECIALIST AGENT - TEST")
    print("=" * 60)

    query = "I want a fun, easy sci-fi book about space"
    print(f"\nQuery: {query}\n")

    books = retrieve_books(query)
    context = format_context(books)

    response = generate_recommendation(query, context, intent="recommend")
    print(f"Response:\n{response}")

"""
graph.py
LangGraph Multi-Agent Workflow for the Book Recommendation Engine.

Orchestrates: Supervisor → Retriever → Specialist → Validator → Accuracy Checker

Usage:
    from graph import run_pipeline
    result = run_pipeline("Suggest a sci-fi book about space")
"""

from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END

from agents.supervisor import classify_intent
from agents.retriever import retrieve_books, format_context
from agents.specialist import generate_recommendation
from agents.validator import validate_response
from agents.accuracy_checker import check_accuracy, format_accuracy_display
from db_setup import init_db

# ============================================================
# INITIALISE DATABASE
# ============================================================
init_db()

# ============================================================
# STATE DEFINITION
# ============================================================
class GraphState(TypedDict):
    """State that flows through the entire agent graph."""

    # --- Input ---
    user_query: str

    # --- Supervisor output ---
    intent: str
    filters: dict
    refined_query: str

    # --- Retriever output ---
    retrieved_books: list
    source_context: str
    sources_used: list

    # --- Specialist output ---
    specialist_response: str

    # --- Validator output ---
    validation_result: dict
    validation_decision: str  # PASS / REVISE / REJECT

    # --- Accuracy Checker output ---
    accuracy_result: dict
    accuracy_display: str

    # --- Control ---
    retry_count: int
    final_response: str
    error: str

# ============================================================
# NODE 1: SUPERVISOR
# ============================================================
def supervisor_node(state: GraphState) -> GraphState:
    """Classify user intent and extract filters."""
    print("\n[SUPERVISOR] Classifying intent...")

    user_query = state["user_query"]

    # Handle off-topic early
    result = classify_intent(user_query)

    print(f"   Intent:  {result['intent']}")
    print(f"   Filters: {result['filters']}")
    print(f"   Refined: {result['refined_query']}")

    return {
        **state,
        "intent": result["intent"],
        "filters": result["filters"],
        "refined_query": result["refined_query"],
    }

# ============================================================
# NODE 2: RETRIEVER
# ============================================================
def retriever_node(state: GraphState) -> GraphState:
    """Query ChromaDB for relevant books."""
    print("\n[RETRIEVER] Searching ChromaDB...")

    query = state.get("refined_query", state["user_query"])
    filters = state.get("filters", {})

    # Retrieve books
    retrieved = retrieve_books(query, filters=filters, top_k=5)

    # Extract source IDs
    sources = [book["id"] for book in retrieved]

    # Format context for Specialist
    context = format_context(retrieved)

    print(f"   Found {len(retrieved)} relevant books")
    for b in retrieved:
        m = b["metadata"]
        print(f"   {m['title']} by {m['author']} (sim: {b['similarity']})")

    return {
        **state,
        "retrieved_books": retrieved,
        "source_context": context,
        "sources_used": sources,
    }

# ============================================================
# NODE 3: SPECIALIST
# ============================================================
def specialist_node(state: GraphState) -> GraphState:
    """Generate recommendation using retrieved context."""
    print("\n[SPECIALIST] Generating recommendation...")

    user_query = state["user_query"]
    context = state.get("source_context", "")
    intent = state.get("intent", "recommend")
    retry_count = state.get("retry_count", 0)

    # If retrying, add validator feedback to context
    if retry_count > 0 and state.get("validation_result"):
        val = state["validation_result"]
        feedback = (
            f"\n\n--- VALIDATOR FEEDBACK (Retry #{retry_count}) ---\n"
            f"Previous response had issues:\n"
        )
        if val.get("issues"):
            feedback += "Issues: " + "; ".join(val["issues"]) + "\n"
        if val.get("suggestions"):
            feedback += "Suggestions: " + "; ".join(val["suggestions"]) + "\n"
        feedback += "Please fix these issues in your new response.\n"
        context = context + feedback

    response = generate_recommendation(user_query, context, intent)

    print(f"   Response length: {len(response)} chars")
    print(f"   Preview: {response[:100]}...")

    return {
        **state,
        "specialist_response": response,
    }

# ============================================================
# NODE 4: VALIDATOR
# ============================================================
def validator_node(state: GraphState) -> GraphState:
    """Validate the Specialist's response against sources."""
    print("\n[VALIDATOR] Checking response...")

    result = validate_response(
        user_query=state["user_query"],
        specialist_response=state["specialist_response"],
        source_context=state["source_context"],
    )

    decision = result.get("validation_result", "PASS")
    confidence = result.get("overall_confidence", 0)

    print(f"   Decision:   {decision}")
    print(f"   Confidence: {confidence}%")
    if result.get("issues"):
        print(f"   Issues:     {result['issues']}")

    return {
        **state,
        "validation_result": result,
        "validation_decision": decision,
    }

# ============================================================
# NODE 5: ACCURACY CHECKER
# ============================================================
def accuracy_checker_node(state: GraphState) -> GraphState:
    """Score accuracy and log to SQLite."""
    print("\n[ACCURACY CHECKER] Scoring response...")

    result = check_accuracy(
        user_query=state["user_query"],
        specialist_response=state["specialist_response"],
        source_context=state["source_context"],
        validation_result=state.get("validation_decision", "PASS"),
        sources_used=state.get("sources_used", []),
    )

    display = format_accuracy_display(result)

    # Build final response
    final = state["specialist_response"]

    # Add disclaimer if LOW confidence
    if result.get("disclaimer"):
        final += f"\n\n{result['disclaimer']}"

    return {
        **state,
        "accuracy_result": result,
        "accuracy_display": display,
        "final_response": final,
    }

# ============================================================
# NODE 6: OFF-TOPIC HANDLER
# ============================================================
def off_topic_node(state: GraphState) -> GraphState:
    """Handle off-topic queries gracefully."""
    print("\n[OFF-TOPIC] Query not related to books.")

    response = (
        "I'm a Book Recommendation Engine 📚 and I can help you with:\n\n"
        "• **Recommendations** — \"Suggest a sci-fi book for beginners\"\n"
        "• **Book search** — \"Do you have books by Andy Weir?\"\n"
        "• **Book info** — \"Tell me about The Martian\"\n"
        "• **Genre questions** — \"What is magical realism?\"\n\n"
        "Please ask me something about books!"
    )

    return {
        **state,
        "final_response": response,
        "accuracy_display": "",
    }

# ============================================================
# ROUTING FUNCTIONS
# ============================================================
def route_after_supervisor(state: GraphState) -> Literal["retriever", "off_topic"]:
    """Route based on Supervisor's intent classification."""
    intent = state.get("intent", "recommend")

    if intent == "off_topic":
        return "off_topic"
    else:
        return "retriever"

def route_after_validator(state: GraphState) -> Literal["accuracy_checker", "specialist_retry"]:
    """Route based on Validator's decision."""
    decision = state.get("validation_decision", "PASS")
    retry_count = state.get("retry_count", 0)

    # If PASS or already retried once → move to Accuracy Checker
    if decision == "PASS" or retry_count >= 1:
        return "accuracy_checker"

    # If REVISE or REJECT and haven't retried → retry Specialist
    if decision in ("REVISE", "REJECT"):
        print(f"   ↩️  Routing back to Specialist (retry #{retry_count + 1})")
        return "specialist_retry"

    return "accuracy_checker"

# ============================================================
# RETRY NODE (increments counter before re-entering Specialist)
# ============================================================
def increment_retry_node(state: GraphState) -> GraphState:
    """Increment retry counter before re-entering Specialist."""
    return {
        **state,
        "retry_count": state.get("retry_count", 0) + 1,
    }

# ============================================================
# BUILD THE GRAPH
# ============================================================
def build_graph() -> StateGraph:
    """Construct the LangGraph multi-agent workflow."""

    graph = StateGraph(GraphState)

    # --- Add nodes ---
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("retriever", retriever_node)
    graph.add_node("specialist", specialist_node)
    graph.add_node("validator", validator_node)
    graph.add_node("accuracy_checker", accuracy_checker_node)
    graph.add_node("off_topic", off_topic_node)
    graph.add_node("specialist_retry", increment_retry_node)

    # --- Set entry point ---
    graph.set_entry_point("supervisor")

    # --- Add edges ---

    # Supervisor → Retriever or Off-Topic
    graph.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "retriever": "retriever",
            "off_topic": "off_topic",
        }
    )

    # Retriever → Specialist
    graph.add_edge("retriever", "specialist")

    # Specialist → Validator
    graph.add_edge("specialist", "validator")

    # Validator → Accuracy Checker or Retry
    graph.add_conditional_edges(
        "validator",
        route_after_validator,
        {
            "accuracy_checker": "accuracy_checker",
            "specialist_retry": "specialist_retry",
        }
    )

    # Retry → Specialist (loop back)
    graph.add_edge("specialist_retry", "specialist")

    # Terminal nodes
    graph.add_edge("accuracy_checker", END)
    graph.add_edge("off_topic", END)

    return graph.compile()

# ============================================================
# RUN PIPELINE (main entry point)
# ============================================================
# Build once at module level
pipeline = build_graph()

def run_pipeline(user_query: str) -> dict:
    """
    Run the full multi-agent pipeline for a user query.

    Args:
        user_query: The user's book-related question.

    Returns:
        Dict with final_response, accuracy_display, accuracy_result, etc.
    """
    print("=" * 60)
    print(f"PIPELINE START: \"{user_query}\"")
    print("=" * 60)

    # Initial state
    initial_state = {
        "user_query": user_query,
        "intent": "",
        "filters": {},
        "refined_query": "",
        "retrieved_books": [],
        "source_context": "",
        "sources_used": [],
        "specialist_response": "",
        "validation_result": {},
        "validation_decision": "",
        "accuracy_result": {},
        "accuracy_display": "",
        "retry_count": 0,
        "final_response": "",
        "error": "",
    }

    # Run the graph
    result = pipeline.invoke(initial_state)

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)

    return result

# ============================================================
# MAIN — Test the full pipeline
# ============================================================
if __name__ == "__main__":

    test_queries = [
        "Recommend a beginner-friendly sci-fi book about space exploration",
    ]

    for query in test_queries:
        result = run_pipeline(query)

        print(f"\nQuery: {query}")
        print(f"\nResponse:\n{result['final_response']}")

        if result.get("accuracy_display"):
            print(result["accuracy_display"])

        print("\n" + "-" * 60 + "\n")

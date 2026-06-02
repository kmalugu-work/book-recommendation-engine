"""
app.py
Streamlit UI for the Book Recommendation Engine.

Run:  streamlit run app.py
"""

import streamlit as st
import time
from graph import run_pipeline
from db_setup import init_db, update_user_rating, get_average_scores, get_all_logs

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="📚 Book Recommendation Engine",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# INITIALISE
# ============================================================
init_db()

# Session state defaults
if "messages" not in st.session_state:
    st.session_state.messages = []

if "results" not in st.session_state:
    st.session_state.results = []  # Stores full pipeline results per message

# ============================================================
# SIDEBAR — Info + Analytics Dashboard
# ============================================================
with st.sidebar:
    st.title("📚 Book Recommendation Engine")
    st.caption("Multi-Agent RAG | Azure AI Foundry | GPT-4o-mini")

    st.divider()

    # --- How It Works ---
    with st.expander("🧠 How It Works", expanded=False):
        st.markdown("""
        **Multi-Agent Pipeline:**

        1. 🔷 **Supervisor** — Classifies your intent & extracts filters
        2. 🔍 **Retriever** — Searches 100 books in ChromaDB
        3. 📖 **Specialist** — Generates recommendations from context
        4. ✅ **Validator** — Cross-checks against source documents
        5. 📊 **Accuracy Checker** — Scores & logs response quality

        **Tech Stack:**
        - LLM: GPT-4o-mini (Azure AI Foundry)
        - Vector DB: ChromaDB + all-MiniLM-L6-v2
        - Framework: LangGraph + LangChain
        - Logging: SQLite
        """)

    # --- Try These Queries ---
    with st.expander("💡 Try These Queries", expanded=True):
        example_queries = [
            "Recommend a beginner sci-fi book about space",
            "I want a dark, thrilling mystery novel",
            "Suggest a fantasy book with great world-building",
            "Books by Andy Weir",
            "What is 1984 about?",
            "I feel sad, suggest something uplifting",
            "Best non-fiction for self-improvement",
            "Easy romance book for a beach vacation",
        ]
        for eq in example_queries:
            if st.button(eq, key=f"ex_{eq}", use_container_width=True):
                st.session_state.example_query = eq

    st.divider()

    # --- Analytics Dashboard ---
    st.subheader("📊 Analytics Dashboard")

    scores = get_average_scores()

    if scores["total_queries"] > 0:
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Queries", scores["total_queries"])
            st.metric("Avg Faithfulness", f"{scores['avg_faithfulness']}%")
            st.metric("Avg Relevance", f"{scores['avg_relevance']}%")
        with col2:
            avg_rating = scores['avg_user_rating']
            st.metric("Avg User Rating", f"{avg_rating} ⭐" if avg_rating else "No ratings")
            st.metric("✅ PASS", scores.get("pass_count", 0))
            st.metric("🔴 REJECT", scores.get("reject_count", 0))

        # Confidence distribution
        st.markdown("**Confidence Distribution:**")
        total = scores["total_queries"]
        high = scores.get("high_confidence", 0)
        med = scores.get("medium_confidence", 0)
        low = scores.get("low_confidence", 0)

        if total > 0:
            st.progress(high / total, text=f"🟢 HIGH: {high}")
            st.progress(med / total if med > 0 else 0, text=f"🟡 MEDIUM: {med}")
            st.progress(low / total if low > 0 else 0, text=f"🔴 LOW: {low}")
    else:
        st.info("No queries yet. Ask me something!")

    st.divider()

    # --- Recent Logs ---
    with st.expander("📋 Recent Query Logs", expanded=False):
        logs = get_all_logs(limit=10)
        if logs:
            for log in logs:
                confidence = log.get("confidence_level", "N/A")
                if confidence == "HIGH":
                    emoji = "🟢"
                elif confidence == "MEDIUM":
                    emoji = "🟡"
                else:
                    emoji = "🔴"

                st.markdown(
                    f"**{log['query'][:50]}...**\n\n"
                    f"{emoji} {confidence} | "
                    f"F: {log.get('faithfulness_score', 'N/A')}% | "
                    f"R: {log.get('relevance_score', 'N/A')}% | "
                    f"Rating: {log.get('user_rating', '—')} ⭐"
                )
                st.divider()
        else:
            st.caption("No logs yet.")

    # --- Clear Chat ---
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.results = []
        st.rerun()

# ============================================================
# MAIN CHAT AREA
# ============================================================
st.title("📚 Book Recommendation Engine")
st.caption(
    "Powered by Multi-Agent RAG — Azure AI Foundry (GPT-4o-mini) + "
    "ChromaDB + LangGraph"
)

# --- Display chat history ---
for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        # If it's an assistant message, show accuracy + rating
        if message["role"] == "assistant" and i < len(st.session_state.results):
            result = st.session_state.results[i]

            if result and result.get("accuracy_result"):
                acc = result["accuracy_result"]
                confidence = acc.get("confidence_level", "N/A")

                if confidence == "HIGH":
                    conf_emoji = "🟢"
                elif confidence == "MEDIUM":
                    conf_emoji = "🟡"
                else:
                    conf_emoji = "🔴"

                # Accuracy metrics in columns
                st.divider()
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Faithfulness", f"{acc.get('faithfulness_score', 0)}%")
                c2.metric("Relevance", f"{acc.get('relevance_score', 0)}%")
                c3.metric("Coverage", f"{acc.get('source_coverage', 0)}%")
                c4.metric("Confidence", f"{conf_emoji} {confidence}")

                # Disclaimer if LOW
                if acc.get("disclaimer"):
                    st.warning(acc["disclaimer"])

                # Star rating
                log_id = acc.get("log_id")
                if log_id:
                    st.markdown("**Was this recommendation helpful? Rate 1–5 ⭐**")
                    rating = st.feedback(
                        "stars",
                        key=f"rating_{i}_{log_id}",
                    )
                    if rating is not None:
                        actual_rating = rating + 1  # feedback returns 0-4
                        update_user_rating(log_id, actual_rating)
                        st.success(f"Thanks! You rated this {actual_rating} ⭐")

# ============================================================
# CHAT INPUT
# ============================================================
# Check for example query from sidebar
if "example_query" in st.session_state:
    user_input = st.session_state.example_query
    del st.session_state.example_query
else:
    user_input = st.chat_input("Ask me for a book recommendation...")

if user_input:
    # --- Add user message ---
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.session_state.results.append(None)  # Placeholder for user message

    with st.chat_message("user"):
        st.markdown(user_input)

    # --- Generate response ---
    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching books & generating recommendation..."):
            start_time = time.time()

            try:
                result = run_pipeline(user_input)
                elapsed = time.time() - start_time

                final_response = result.get("final_response", "Sorry, something went wrong.")

                # Display response
                st.markdown(final_response)

                # Display accuracy metrics if available
                acc = result.get("accuracy_result", {})

                if acc and acc.get("confidence_level"):
                    confidence = acc.get("confidence_level", "N/A")

                    if confidence == "HIGH":
                        conf_emoji = "🟢"
                    elif confidence == "MEDIUM":
                        conf_emoji = "🟡"
                    else:
                        conf_emoji = "🔴"

                    st.divider()
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Faithfulness", f"{acc.get('faithfulness_score', 0)}%")
                    c2.metric("Relevance", f"{acc.get('relevance_score', 0)}%")
                    c3.metric("Coverage", f"{acc.get('source_coverage', 0)}%")
                    c4.metric("Confidence", f"{conf_emoji} {confidence}")

                    if acc.get("disclaimer"):
                        st.warning(acc["disclaimer"])

                    # Star rating
                    log_id = acc.get("log_id")
                    if log_id:
                        st.markdown("**Was this recommendation helpful? Rate 1–5 ⭐**")
                        rating = st.feedback(
                            "stars",
                            key=f"rating_new_{log_id}",
                        )
                        if rating is not None:
                            actual_rating = rating + 1
                            update_user_rating(log_id, actual_rating)
                            st.success(f"Thanks! You rated this {actual_rating} ⭐")

                    # Processing time
                    st.caption(f"⏱️ Processed in {elapsed:.1f}s | "
                              f"Pipeline: Supervisor → Retriever → Specialist → "
                              f"Validator → Accuracy Checker")

                # Save to session
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": final_response,
                })
                st.session_state.results.append(result)

            except Exception as e:
                error_msg = f"❌ An error occurred: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg,
                })
                st.session_state.results.append(None)
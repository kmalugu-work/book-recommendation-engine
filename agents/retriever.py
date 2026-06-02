"""
agents/retriever.py
Retriever Agent - queries ChromaDB and returns top-K relevant book chunks.
"""

from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIG
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "books"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
TOP_K = 5
SIMILARITY_THRESHOLD = 0.3  # Minimum similarity (1 - distance)

_client = None
_collection = None
_model = None

GENRE_ALIASES = {
    "sci-fi": "Science Fiction",
    "sci fi": "Science Fiction",
    "scifi": "Science Fiction",
    "science fiction": "Science Fiction",
    "sf": "Science Fiction",
    "fantasy": "Fantasy",
    "mystery": "Mystery & Thriller",
    "thriller": "Mystery & Thriller",
    "mystery & thriller": "Mystery & Thriller",
    "romance": "Romance",
    "historical": "Historical Fiction",
    "historical fiction": "Historical Fiction",
    "non-fiction": "Non-Fiction",
    "nonfiction": "Non-Fiction",
}

READING_LEVEL_ALIASES = {
    "beginner": "Beginner",
    "beginner-friendly": "Beginner",
    "easy": "Beginner",
    "intermediate": "Intermediate",
    "advanced": "Advanced",
}


# ============================================================
# LOAD RESOURCES LAZILY
# ============================================================
def _get_collection():
    global _client, _collection

    if _collection is not None:
        return _collection

    try:
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = _client.get_collection(name=COLLECTION_NAME)
    except Exception as e:
        raise RuntimeError(
            "Could not open the local ChromaDB store at "
            f"{CHROMA_DIR}. The database may be locked or corrupted. "
            "Run `python ingest.py` to rebuild it from data/books.csv."
        ) from e

    print(f"Retriever Agent loaded - {_collection.count()} books in ChromaDB")
    return _collection


def _get_model():
    global _model

    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)

    return _model


def _normalise_filter_value(value: str, aliases: dict[str, str]) -> str:
    normalised = value.strip().lower()
    return aliases.get(normalised, value)


def _normalise_filters(filters: dict | None) -> dict:
    """Convert LLM-friendly filter names to exact catalog metadata values."""
    if not filters:
        return {}

    normalised = {key: value for key, value in filters.items() if value not in (None, "")}

    if normalised.get("genre"):
        normalised["genre"] = _normalise_filter_value(
            str(normalised["genre"]),
            GENRE_ALIASES,
        )

    if normalised.get("reading_level"):
        normalised["reading_level"] = _normalise_filter_value(
            str(normalised["reading_level"]),
            READING_LEVEL_ALIASES,
        )

    return normalised


# ============================================================
# BUILD CHROMA FILTER FROM SUPERVISOR FILTERS
# ============================================================
def _build_where_filter(filters: dict) -> dict | None:
    """
    Convert supervisor filters to ChromaDB's where clause.
    ChromaDB supports: $eq, $ne, $gt, $gte, $lt, $lte, $in, $and, $or.
    """
    filters = _normalise_filters(filters)
    conditions = []

    if filters.get("genre"):
        conditions.append({"genre": {"$eq": filters["genre"]}})

    if filters.get("reading_level"):
        conditions.append({"reading_level": {"$eq": filters["reading_level"]}})

    if filters.get("author"):
        conditions.append({"author": {"$eq": filters["author"]}})

    if filters.get("min_rating"):
        conditions.append({"rating": {"$gte": float(filters["min_rating"])}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


# ============================================================
# RETRIEVE BOOKS
# ============================================================
def retrieve_books(query: str, filters: dict = None, top_k: int = TOP_K) -> list[dict]:
    """
    Query ChromaDB for the most relevant books.

    Args:
        query: The search query refined by Supervisor.
        filters: Filters from Supervisor (genre, level, etc.).
        top_k: Number of results to return.

    Returns:
        List of dicts containing id, document, metadata, distance, similarity.
    """
    collection = _get_collection()
    model = _get_model()

    query_embedding = model.encode([query]).tolist()

    filters = _normalise_filters(filters)
    where_filter = _build_where_filter(filters)

    try:
        results = collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as e:
        print(f"WARNING: Filtered query failed ({e}), retrying without filters...")
        results = collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

    retrieved = _format_results(results)

    if where_filter and not retrieved:
        print("No matches with strict filters; retrying semantic search without filters...")
        results = collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        retrieved = _format_results(results)

    print(f"Retrieved {len(retrieved)} books (query: '{query[:50]}...')")
    return retrieved


def _format_results(results: dict) -> list[dict]:
    retrieved = []
    for i in range(len(results["ids"][0])):
        distance = results["distances"][0][i]
        similarity = max(0, 1 - (distance / 2))

        if similarity >= SIMILARITY_THRESHOLD:
            retrieved.append(
                {
                    "id": results["ids"][0][i],
                    "document": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": round(distance, 4),
                    "similarity": round(similarity, 4),
                }
            )

    return retrieved


# ============================================================
# FORMAT CONTEXT FOR SPECIALIST AGENT
# ============================================================
def format_context(retrieved_books: list[dict]) -> str:
    """
    Format retrieved books into a structured context string for Specialist.
    """
    if not retrieved_books:
        return "No relevant books found in the catalog."

    context_parts = []
    for i, book in enumerate(retrieved_books, 1):
        meta = book["metadata"]
        context_parts.append(
            f"[Source {i}: {book['id']}]\n"
            f"Title: {meta['title']}\n"
            f"Author: {meta['author']}\n"
            f"Genre: {meta['genre']} - {meta['sub_genre']}\n"
            f"Year: {meta['publication_year']} | Pages: {meta['pages']} | "
            f"Level: {meta['reading_level']} | Rating: {meta['rating']}/5\n"
            f"Tags: {meta['tags']}\n"
            f"Full Record:\n{book['document']}\n"
            f"Similarity: {book['similarity']}"
        )

    return "\n\n" + "=" * 40 + "\n\n".join(context_parts)


# ============================================================
# MAIN - Test
# ============================================================
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("RETRIEVER AGENT - TEST")
    print("=" * 60)

    print("\nTest 1: 'space survival adventure'")
    books = retrieve_books("space survival adventure")
    for b in books:
        m = b["metadata"]
        print(f"   {m['title']} by {m['author']} (sim: {b['similarity']})")

    print("\nTest 2: 'dark thrilling story' + genre=Mystery & Thriller")
    books = retrieve_books(
        "dark thrilling story",
        filters={"genre": "Mystery & Thriller"},
    )
    for b in books:
        m = b["metadata"]
        print(f"   {m['title']} by {m['author']} (sim: {b['similarity']})")

    print("\nTest 3: 'easy fun book' + reading_level=Beginner")
    books = retrieve_books(
        "easy fun book",
        filters={"reading_level": "Beginner"},
    )
    for b in books:
        m = b["metadata"]
        print(f"   {m['title']} by {m['author']} (sim: {b['similarity']})")

    print("\nTest 4: Formatted context (first 500 chars)")
    context = format_context(books)
    print(context[:500])

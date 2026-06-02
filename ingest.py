"""
ingest.py
Loads books.csv, creates rich text chunks, embeds with all-MiniLM-L6-v2,
and stores in persistent ChromaDB.

Run once:  python ingest.py
Output:    chroma_db/ (persistent vector database)
"""

import csv
import os
import shutil
import chromadb
from sentence_transformers import SentenceTransformer

# ============================================================
# CONFIG
# ============================================================
CSV_PATH = "data/books.csv"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "books"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# ============================================================
# STEP 1: Load books from CSV
# ============================================================
def load_books(csv_path: str) -> list[dict]:
    """Load all books from CSV into a list of dictionaries."""
    books = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            books.append(row)
    print(f"📖 Loaded {len(books)} books from {csv_path}")
    return books

# ============================================================
# STEP 2: Create rich text document for each book
# ============================================================
def create_book_document(book: dict) -> str:
    """
    Combine all book fields into a single rich text document.
    This is what gets embedded and searched against.
    """
    doc = (
        f"Title: {book['title']}\n"
        f"Author: {book['author']}\n"
        f"Genre: {book['genre']} — {book['sub_genre']}\n"
        f"Publication Year: {book['publication_year']}\n"
        f"Pages: {book['pages']}\n"
        f"Reading Level: {book['reading_level']}\n"
        f"Rating: {book['rating']}/5\n"
        f"Language: {book['language']}\n"
        f"Tags: {book['tags']}\n"
        f"Summary: {book['summary']}\n"
        f"Review: {book['review']}"
    )
    return doc

# ============================================================
# STEP 3: Build metadata dict for each book (for filtering)
# ============================================================
def create_book_metadata(book: dict) -> dict:
    """
    Extract structured metadata for ChromaDB filtering.
    ChromaDB metadata values must be str, int, float, or bool.
    """
    return {
        "title": book["title"],
        "author": book["author"],
        "genre": book["genre"],
        "sub_genre": book["sub_genre"],
        "publication_year": int(book["publication_year"]),
        "pages": int(book["pages"]),
        "reading_level": book["reading_level"],
        "rating": float(book["rating"]),
        "language": book["language"],
        "tags": book["tags"],
    }

# ============================================================
# STEP 4: Embed and store in ChromaDB
# ============================================================
def ingest_to_chromadb(books: list[dict]):
    """Embed book documents and store in persistent ChromaDB."""

    # --- Load embedding model ---
    print(f"🤖 Loading embedding model: {EMBEDDING_MODEL} ...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    print("✅ Embedding model loaded!\n")

    # --- Prepare documents, metadata, IDs ---
    documents = []
    metadatas = []
    ids = []

    for i, book in enumerate(books):
        doc = create_book_document(book)
        meta = create_book_metadata(book)
        book_id = f"book_{i+1:03d}"

        documents.append(doc)
        metadatas.append(meta)
        ids.append(book_id)

    # --- Generate embeddings ---
    print(f"🔢 Generating embeddings for {len(documents)} books ...")
    embeddings = model.encode(documents, show_progress_bar=True).tolist()
    print("✅ Embeddings generated!\n")

    # --- Clear old DB if exists ---
    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)
        print(f"🗑️  Cleared old ChromaDB at {CHROMA_DIR}/")

    # --- Create persistent ChromaDB client ---
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # --- Create collection ---
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"description": "Book catalog for recommendation engine"}
    )

    # --- Add all books in one batch ---
    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    print(f"✅ Stored {collection.count()} books in ChromaDB collection '{COLLECTION_NAME}'")
    print(f"📁 Persistent DB saved at: {CHROMA_DIR}/\n")

    return collection

# ============================================================
# STEP 5: Verify with a test query
# ============================================================
def test_query(collection, model):
    """Run a sample query to verify everything works."""
    print("=" * 60)
    print("🧪 TEST QUERY: 'I want a sci-fi book about survival on Mars'")
    print("=" * 60)

    query = "I want a sci-fi book about survival on Mars"
    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=3,
        include=["documents", "metadatas", "distances"]
    )

    for i in range(len(results["ids"][0])):
        meta = results["metadatas"][0][i]
        distance = results["distances"][0][i]
        similarity = 1 - distance  # ChromaDB uses L2 by default; approximate

        print(f"\n📚 Result {i+1}:")
        print(f"   Title:    {meta['title']}")
        print(f"   Author:   {meta['author']}")
        print(f"   Genre:    {meta['genre']} — {meta['sub_genre']}")
        print(f"   Rating:   {meta['rating']}/5")
        print(f"   Level:    {meta['reading_level']}")
        print(f"   Distance: {distance:.4f}")

    print("\n✅ Test query successful! ChromaDB is ready.\n")

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("📚 BOOK RECOMMENDATION ENGINE — DATA INGESTION")
    print("=" * 60 + "\n")

    # Load
    books = load_books(CSV_PATH)

    # Ingest
    collection = ingest_to_chromadb(books)

    # Test
    model = SentenceTransformer(EMBEDDING_MODEL)
    test_query(collection, model)

    print("🎉 Ingestion complete! You can now run the recommendation engine.")
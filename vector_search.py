"""
Step 2: Build (or load) a Chroma vector store over book descriptions,
and expose semantic search over it. Uses a local embedding model
(BAAI/bge-m3) so no API key is needed.
"""
import pandas as pd
from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import CharacterTextSplitter

import config

_embeddings = None


def get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    return _embeddings


def build_vector_store(force_rebuild: bool = False) -> Chroma:
    """Build the Chroma store from tagged_description.txt, or load it if it already exists."""
    embeddings = get_embeddings()

    if config.CHROMA_PERSIST_DIR.exists() and not force_rebuild:
        return Chroma(
            persist_directory=str(config.CHROMA_PERSIST_DIR),
            embedding_function=embeddings,
        )

    raw_documents = TextLoader(str(config.TAGGED_DESCRIPTIONS_TXT), encoding="utf-8").load()
    # Each tagged description is one line; chunk_size just needs to be
    # larger than the longest line so the "\n" separator does the actual splitting.
    text_splitter = CharacterTextSplitter(chunk_size=5000, chunk_overlap=0, separator="\n")
    documents = text_splitter.split_documents(raw_documents)

    return Chroma.from_documents(
        documents,
        embedding=embeddings,
        persist_directory=str(config.CHROMA_PERSIST_DIR),
    )


def retrieve_semantic_recommendations(
    db_books: Chroma,
    books: pd.DataFrame,
    query: str,
    category: str = "All",
    tone: str = "All",
    initial_top_k: int = 50,
    final_top_k: int = 16,
) -> pd.DataFrame:
    recs = db_books.similarity_search(query, k=initial_top_k)

    isbns = []
    for rec in recs:
        try:
            isbns.append(int(rec.page_content.strip('"').split()[0]))
        except (ValueError, IndexError):
            continue

    book_recs = books[books["isbn13"].isin(isbns)].head(initial_top_k)

    if category != "All":
        book_recs = book_recs[book_recs["simple_categories"] == category]
    book_recs = book_recs.head(final_top_k)

    if tone in config.TONE_TO_EMOTION:
        book_recs = book_recs.sort_values(by=config.TONE_TO_EMOTION[tone], ascending=False)

    return book_recs


if __name__ == "__main__":
    books = pd.read_csv(config.CLEANED_BOOKS_CSV)
    store = build_vector_store()
    print(retrieve_semantic_recommendations(store, books, "A book to teach children about nature")[["title", "authors"]])
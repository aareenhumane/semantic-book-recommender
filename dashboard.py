"""
Streamlit dashboard for browsing semantic book recommendations by
description, category, and emotional tone.

Run with: streamlit run dashboard.py
This automatically runs any missing pipeline steps (data cleaning,
classification, sentiment scoring, vector indexing) on first launch.
"""
import pandas as pd
import streamlit as st

import config
import data_exploration
import text_classification
import sentiment_analysis
from vector_search import build_vector_store, retrieve_semantic_recommendations


def ensure_pipeline_ran():
    if not config.CLEANED_BOOKS_CSV.exists():
        with st.spinner("Downloading and cleaning book data..."):
            books = data_exploration.download_dataset()
            cleaned = data_exploration.clean_books(books)
            cleaned.to_csv(config.CLEANED_BOOKS_CSV, index=False)
            cleaned["tagged_description"].to_csv(
                config.TAGGED_DESCRIPTIONS_TXT, sep="\n", index=False, header=False
            )

    if not config.CATEGORIZED_BOOKS_CSV.exists():
        with st.spinner("Classifying book categories (first run only, this takes a while)..."):
            books = pd.read_csv(config.CLEANED_BOOKS_CSV)
            books["simple_categories"] = books["categories"].map(config.CATEGORY_MAPPING)
            classifier = text_classification.get_classifier()
            books = text_classification.classify_missing_categories(books, classifier)
            books.to_csv(config.CATEGORIZED_BOOKS_CSV, index=False)

    if not config.EMOTIONS_BOOKS_CSV.exists():
        with st.spinner("Scoring emotional tone of descriptions (first run only, this takes a while)..."):
            books = pd.read_csv(config.CATEGORIZED_BOOKS_CSV)
            classifier = sentiment_analysis.get_classifier()
            books = sentiment_analysis.score_book_emotions(books, classifier)
            books.to_csv(config.EMOTIONS_BOOKS_CSV, index=False)


@st.cache_data
def load_books() -> pd.DataFrame:
    return pd.read_csv(config.EMOTIONS_BOOKS_CSV)


@st.cache_resource
def load_vector_store():
    with st.spinner("Building vector index (first run only)..."):
        return build_vector_store()


def format_authors(authors: str) -> str:
    parts = str(authors).split(";")
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    return f"{', '.join(parts[:-1])}, and {parts[-1]}"


def main():
    st.set_page_config(page_title="Semantic Book Recommender", layout="wide")
    st.title("Semantic book recommender")

    ensure_pipeline_ran()
    books = load_books()
    db_books = load_vector_store()

    categories = ["All"] + sorted(books["simple_categories"].dropna().unique())
    tones = ["All", "Happy", "Surprising", "Angry", "Suspenseful", "Sad"]

    with st.form("search_form"):
        col1, col2, col3 = st.columns([3, 1, 1])
        query = col1.text_input("Describe a book:", placeholder="e.g., A story about forgiveness")
        category = col2.selectbox("Category", categories)
        tone = col3.selectbox("Emotional tone", tones)
        submitted = st.form_submit_button("Find recommendations")

    if submitted and query.strip():
        recommendations = retrieve_semantic_recommendations(db_books, books, query, category, tone)

        st.subheader("Recommendations")
        cols = st.columns(4)
        for i, (_, row) in enumerate(recommendations.iterrows()):
            description_words = str(row["description"]).split()
            truncated = " ".join(description_words[:30]) + ("..." if len(description_words) > 30 else "")

            with cols[i % 4]:
                thumbnail = row.get("thumbnail")
                if pd.notna(thumbnail):
                    st.image(thumbnail, use_container_width=True)
                st.markdown(f"**{row['title']}**")
                st.caption(f"by {format_authors(row['authors'])}")
                st.write(truncated)


if __name__ == "__main__":
    main()
"""Shared configuration for the semantic book recommender pipeline."""
from pathlib import Path

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

CLEANED_BOOKS_CSV = DATA_DIR / "books_cleaned.csv"
CATEGORIZED_BOOKS_CSV = DATA_DIR / "books_with_categories.csv"
EMOTIONS_BOOKS_CSV = DATA_DIR / "books_with_emotions.csv"
TAGGED_DESCRIPTIONS_TXT = DATA_DIR / "tagged_description.txt"

CHROMA_PERSIST_DIR = DATA_DIR / "chroma_db"

KAGGLE_DATASET = "dylanjcastillo/7k-books-with-metadata"

# --- Data cleaning ---
MIN_DESCRIPTION_WORDS = 25

CATEGORY_MAPPING = {
    "Fiction": "Fiction",
    "Juvenile Fiction": "Children's Fiction",
    "Biography & Autobiography": "Nonfiction",
    "History": "Nonfiction",
    "Literary Criticism": "Nonfiction",
    "Philosophy": "Nonfiction",
    "Religion": "Nonfiction",
    "Comics & Graphic Novels": "Fiction",
    "Drama": "Fiction",
    "Juvenile Nonfiction": "Children's Nonfiction",
    "Science": "Nonfiction",
    "Poetry": "Fiction",
}

# --- Text classification ---
FICTION_LABELS = ["Fiction", "Nonfiction"]
ZERO_SHOT_MODEL = "facebook/bart-large-mnli"

# --- Sentiment analysis ---
EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"
EMOTION_LABELS = ["anger", "disgust", "fear", "joy", "sadness", "surprise", "neutral"]

# --- Vector search ---
EMBEDDING_MODEL = "BAAI/bge-m3"

# --- Dashboard ---
TONE_TO_EMOTION = {
    "Happy": "joy",
    "Surprising": "surprise",
    "Angry": "anger",
    "Suspenseful": "fear",
    "Sad": "sadness",
}
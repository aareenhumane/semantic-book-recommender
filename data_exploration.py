"""
Step 1: Download, clean, and prepare the raw book metadata.
Produces data/books_cleaned.csv and data/tagged_description.txt
"""
import pandas as pd
import kagglehub

import config


def download_dataset() -> pd.DataFrame:
    path = kagglehub.dataset_download(config.KAGGLE_DATASET)
    return pd.read_csv(f"{path}/books.csv")


def _combine_title_subtitle(row) -> str:
    if pd.isna(row["subtitle"]):
        return str(row["title"])
    return f"{row['title']}: {row['subtitle']}"


def clean_books(books: pd.DataFrame) -> pd.DataFrame:
    books = books.copy()

    books = books[
        books["description"].notna()
        & books["num_pages"].notna()
        & books["average_rating"].notna()
        & books["published_year"].notna()
    ].copy()

    books["words_in_description"] = books["description"].str.split().str.len()
    books = books[books["words_in_description"] >= config.MIN_DESCRIPTION_WORDS].copy()

    books["title_and_subtitle"] = books.apply(_combine_title_subtitle, axis=1)

    books["tagged_description"] = (
        books["isbn13"].astype(str) + " " + books["description"].astype(str)
    )

    return books.drop(columns=["words_in_description"])


def main():
    books = download_dataset()
    cleaned = clean_books(books)

    cleaned.to_csv(config.CLEANED_BOOKS_CSV, index=False)
    cleaned["tagged_description"].to_csv(
        config.TAGGED_DESCRIPTIONS_TXT, sep="\n", index=False, header=False
    )
    print(f"Saved {len(cleaned)} cleaned rows.")


if __name__ == "__main__":
    main()
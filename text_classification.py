"""
Step 3: Fill in a simplified Fiction / Nonfiction / Children's (Fiction|Nonfiction)
category for every book, using a hand-written mapping plus zero-shot
classification (facebook/bart-large-mnli) for whatever the mapping doesn't cover.

Produces: data/books_with_categories.csv
"""
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import pipeline

import config


def get_classifier():
    device = 0 if torch.cuda.is_available() else -1
    return pipeline("zero-shot-classification", model=config.ZERO_SHOT_MODEL, device=device)


def classify_missing_categories(books: pd.DataFrame, classifier) -> pd.DataFrame:
    missing = books.loc[books["simple_categories"].isna(), ["isbn13", "description"]].reset_index(drop=True)
    if missing.empty:
        return books

    predicted = []
    for description in tqdm(missing["description"], desc="Classifying missing categories"):
        result = classifier(description, config.FICTION_LABELS)
        predicted.append(result["labels"][int(np.argmax(result["scores"]))])

    missing_predicted = pd.DataFrame({"isbn13": missing["isbn13"], "predicted_categories": predicted})
    books = books.merge(missing_predicted, on="isbn13", how="left")
    books["simple_categories"] = books["simple_categories"].fillna(books["predicted_categories"])
    return books.drop(columns=["predicted_categories"])


def main():
    books = pd.read_csv(config.CLEANED_BOOKS_CSV)
    books["simple_categories"] = books["categories"].map(config.CATEGORY_MAPPING)

    classifier = get_classifier()
    books = classify_missing_categories(books, classifier)

    books.to_csv(config.CATEGORIZED_BOOKS_CSV, index=False)
    print(f"Saved categorized data to {config.CATEGORIZED_BOOKS_CSV}")


if __name__ == "__main__":
    main()
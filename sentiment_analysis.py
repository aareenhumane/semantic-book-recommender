"""
Step 4: Score each book description's emotional content (anger, disgust,
fear, joy, sadness, surprise, neutral) so the dashboard can sort
recommendations by tone.

Produces: data/books_with_emotions.csv
"""
import pandas as pd
import torch
from tqdm import tqdm
from transformers import pipeline

import config


def get_classifier():
    device = 0 if torch.cuda.is_available() else -1
    return pipeline("text-classification", model=config.EMOTION_MODEL, top_k=None, device=device)


def max_emotion_scores(sentence_predictions) -> dict:
    per_emotion = {label: [] for label in config.EMOTION_LABELS}
    for prediction in sentence_predictions:
        for entry in prediction:
            per_emotion[entry["label"]].append(entry["score"])
    return {label: (max(scores) if scores else 0.0) for label, scores in per_emotion.items()}


def score_book_emotions(books: pd.DataFrame, classifier) -> pd.DataFrame:
    isbns, emotion_scores = [], {label: [] for label in config.EMOTION_LABELS}

    for _, row in tqdm(books.iterrows(), total=len(books), desc="Scoring emotions"):
        isbns.append(row["isbn13"])
        sentences = [s for s in str(row["description"]).split(".") if s.strip()]
        predictions = classifier(sentences) if sentences else []
        scores = max_emotion_scores(predictions)
        for label in config.EMOTION_LABELS:
            emotion_scores[label].append(scores[label])

    emotions_df = pd.DataFrame(emotion_scores)
    emotions_df["isbn13"] = isbns
    return books.merge(emotions_df, on="isbn13")


def main():
    books = pd.read_csv(config.CATEGORIZED_BOOKS_CSV)
    classifier = get_classifier()
    books = score_book_emotions(books, classifier)
    books.to_csv(config.EMOTIONS_BOOKS_CSV, index=False)
    print(f"Saved emotion-scored data to {config.EMOTIONS_BOOKS_CSV}")


if __name__ == "__main__":
    main()
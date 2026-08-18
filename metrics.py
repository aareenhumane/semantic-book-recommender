"""
Pipeline metrics — classification accuracy, retrieval latency, and
dataset stats. Useful for quantifying the project (e.g. for a resume).

Run standalone: python metrics.py
Outputs metrics_report.json
"""
import json
import time

import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from text_classification import get_classifier as get_zero_shot_classifier
from vector_search import build_vector_store, retrieve_semantic_recommendations

SAMPLE_QUERIES = [
    "A book to teach children about nature",
    "A thrilling detective mystery",
    "A heartfelt story about family and loss",
    "An epic fantasy adventure",
    "A guide to personal finance",
]


def dataset_stats(books: pd.DataFrame) -> dict:
    return {
        "total_books": len(books),
        "category_distribution": books["simple_categories"].value_counts().to_dict(),
        "avg_description_words": round(books["description"].str.split().str.len().mean(), 1),
    }


def zero_shot_accuracy(books: pd.DataFrame, n_per_class: int = 300, batch_size: int = 16) -> dict:
    """Evaluate the zero-shot classifier against books whose category is already
    known from the hand-written mapping, used here as ground truth."""
    classifier = get_zero_shot_classifier()
    actual, predicted = [], []

    for label in config.FICTION_LABELS:
        descriptions = (
            books.loc[books["simple_categories"] == label, "description"]
            .reset_index(drop=True)
            .head(n_per_class)
            .tolist()
        )
        results = classifier(descriptions, config.FICTION_LABELS, batch_size=batch_size)
        for result in tqdm(results, desc=f"Evaluating on {label}", total=len(descriptions)):
            predicted.append(result["labels"][int(np.argmax(result["scores"]))])
            actual.append(label)

    correct = sum(a == p for a, p in zip(actual, predicted))
    accuracy = correct / len(actual) if actual else 0.0
    return {"n_evaluated": len(actual), "accuracy": round(accuracy, 4)}


def retrieval_latency(db_books, books: pd.DataFrame, queries: list, k: int = 16) -> dict:
    times = []
    for query in queries:
        start = time.perf_counter()
        retrieve_semantic_recommendations(db_books, books, query, final_top_k=k)
        times.append(time.perf_counter() - start)
    return {
        "n_queries": len(queries),
        "avg_latency_ms": round(float(np.mean(times)) * 1000, 1),
        "p95_latency_ms": round(float(np.percentile(times, 95)) * 1000, 1),
    }


def main():
    books = pd.read_csv(config.EMOTIONS_BOOKS_CSV)
    db_books = build_vector_store()

    metrics = {
        "dataset": dataset_stats(books),
        "zero_shot_classification": zero_shot_accuracy(books),
        "retrieval_latency": retrieval_latency(db_books, books, SAMPLE_QUERIES),
    }

    print(json.dumps(metrics, indent=2))
    with open("metrics_report.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("\nSaved to metrics_report.json")


if __name__ == "__main__":
    main()
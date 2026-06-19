# tests/test_evaluator.py

from app.clustering.vectorizer import create_tfidf_vectors
from app.clustering.model import cluster_headlines
from app.clustering.evaluator import evaluate_clustering


def test_silhouette_score():

    headlines = [
        "Apple launches AI assistant",
        "Google releases Gemini model",
        "Pakistan wins cricket match",
        "Babar Azam scores century",
        "Stock market rises today",
        "Investors react to inflation"
    ]

    vectors, _ = create_tfidf_vectors(headlines)

    labels, _ = cluster_headlines(
        vectors,
        n_clusters=3
    )

    score = evaluate_clustering(vectors, labels)

    assert isinstance(score, float)
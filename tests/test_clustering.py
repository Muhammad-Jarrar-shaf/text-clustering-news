from app.clustering.vectorizer import create_tfidf_vectors
from app.clustering.model import cluster_headlines


def test_kmeans_clustering():

    headlines = [
        "Apple launches AI assistant",
        "Google releases Gemini model",
        "Pakistan wins cricket match",
        "Babar Azam scores century"
    ]

    vectors, _ = create_tfidf_vectors(headlines)

    labels, _ = cluster_headlines(
        vectors,
        n_clusters=2
    )

    assert len(labels) == 4
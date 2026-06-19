from app.clustering.vectorizer import create_tfidf_vectors


def test_tfidf_vectorization():
    headlines = [
        "Apple launches AI",
        "Microsoft launches cloud service"
    ]

    vectors, vectorizer = create_tfidf_vectors(headlines)

    assert vectors.shape[0] == 2
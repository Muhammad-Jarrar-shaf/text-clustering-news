from sklearn.feature_extraction.text import TfidfVectorizer


def create_tfidf_vectors(headlines):
    """
    Convert headlines into TF-IDF vectors.
    """

    vectorizer = TfidfVectorizer(stop_words="english")

    vectors = vectorizer.fit_transform(headlines)

    return vectors, vectorizer
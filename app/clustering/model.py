from sklearn.cluster import KMeans


def cluster_headlines(vectors, n_clusters=3):
    """
    Cluster TF-IDF vectors using K-Means.
    """

    model = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(vectors)

    return labels, model
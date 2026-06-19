from sklearn.metrics import silhouette_score


def evaluate_clustering(vectors, labels):
    """
    Calculate clustering quality using Silhouette Score.
    """

    score = silhouette_score(vectors, labels)

    return score
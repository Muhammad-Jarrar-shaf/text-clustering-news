import numpy as np


def extract_cluster_keywords(model, vectorizer, top_n=3):
    """
    Extract top keywords from each cluster centroid.
    """

    terms = vectorizer.get_feature_names_out()

    cluster_keywords = {}

    for cluster_id in range(len(model.cluster_centers_)):
        center = model.cluster_centers_[cluster_id]

        top_indices = np.argsort(center)[::-1][:top_n]

        keywords = [terms[i] for i in top_indices]

        cluster_keywords[cluster_id] = keywords

    return cluster_keywords
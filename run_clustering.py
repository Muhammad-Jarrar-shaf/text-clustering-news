import pandas as pd

from app.visualization.plots import plot_clusters
from app.clustering.preprocess import clean_text
from app.clustering.vectorizer import create_tfidf_vectors
from app.clustering.model import cluster_headlines
from app.clustering.evaluator import evaluate_clustering
from app.clustering.topic_extractor import extract_cluster_keywords


def main():
    # Load data
    df = pd.read_csv("data/headlines.csv")

    # Clean text
    headlines = df["headline"].apply(clean_text)

    # Vectorize
    vectors, vectorizer = create_tfidf_vectors(headlines)

    # Cluster
    labels, model = cluster_headlines(
        vectors,
        n_clusters=4
    )

    # Visualization
    plot_clusters(vectors, labels)

    # Evaluation
    score = evaluate_clustering(
        vectors,
        labels
    )

    # Topic extraction
    keywords = extract_cluster_keywords(
        model,
        vectorizer
    )

    # Attach clusters
    df["cluster"] = labels

    # Output
    print(df[["headline", "cluster"]])

    print(f"\nSilhouette Score: {score:.4f}")

    print("\nCluster Keywords:")

    for cluster_id, words in keywords.items():
        print(
            f"Cluster {cluster_id}: {', '.join(words)}"
        )

    print("\nCluster visualization saved as clusters.png")


if __name__ == "__main__":
    main()
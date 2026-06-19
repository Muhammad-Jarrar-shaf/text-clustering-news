from sklearn.decomposition import PCA
import matplotlib.pyplot as plt


def plot_clusters(vectors, labels):
    pca = PCA(n_components=2)

    reduced = pca.fit_transform(
        vectors.toarray()
    )

    plt.figure(figsize=(8, 6))

    plt.scatter(
        reduced[:, 0],
        reduced[:, 1],
        c=labels
    )

    plt.title("News Article Clusters")

    plt.savefig("clusters.png")

    plt.close()
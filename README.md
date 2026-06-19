# Text Clustering of News Headlines

A machine learning project that automatically groups news headlines into clusters using Natural Language Processing (NLP), TF-IDF vectorization, and K-Means clustering.

## Features

* Text preprocessing and cleaning
* TF-IDF vectorization
* K-Means clustering
* Cluster evaluation using Silhouette Score
* Automatic cluster keyword extraction
* PCA-based cluster visualization
* Unit testing with Pytest

## Project Structure

```
text-clustering-news/
│
├── app/
│   ├── clustering/
│   ├── visualization/
│   └── api/
│
├── data/
│   └── headlines.csv
│
├── tests/
│
├── run_clustering.py
├── requirements.txt
├── pytest.ini
└── README.md
```

## Installation

```bash
git clone <repository-url>
cd text-clustering-news

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

## Run

```bash
python run_clustering.py
```

## Output

The application:

* Assigns a cluster to each headline
* Calculates a Silhouette Score
* Extracts representative keywords for each cluster
* Generates a PCA visualization

Output file:

```
clusters.png
```

## Testing

```bash
pytest -v
```

## Technologies Used

* Python
* Pandas
* Scikit-learn
* NumPy
* Matplotlib
* Pytest

## Learning Outcomes

This project demonstrates:

* Text preprocessing
* Feature extraction with TF-IDF
* Unsupervised learning with K-Means
* Cluster evaluation
* Topic discovery
* Data visualization

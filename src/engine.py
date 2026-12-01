import numpy as np
import pandas as pd
from src.encoder import encode_query
from src.comparator import compare_texts
from sklearn.feature_extraction.text import CountVectorizer
from scipy.sparse import find, spmatrix
from sentence_transformers import SentenceTransformer


def search_engine(
    corpus: dict,
    X_corpus: spmatrix,
    vectorizer: CountVectorizer,
    doc_ids: list[str],
    query: str,
    top_k: int = 10,
) -> pd.DataFrame:

    X_query = encode_query(query, vectorizer)
    scores, _ = compare_texts(X_query, X_corpus)
    scores = scores.ravel()
    top_indices = np.argsort(scores)[::-1][:top_k]

    return pd.DataFrame(
        {
            "doc_id": [doc_ids[i] for i in top_indices],
            "score": [np.round(float(scores[i]), 3) for i in top_indices],
            "title": [corpus[doc_ids[i]]["title"] for i in top_indices],
        }
    )


def search_engine_transformer(
    model: SentenceTransformer,
    query: str,
    X: np.ndarray,
    doc_ids: list[str],
    doc_titles: list[str],
    top_k: int = 25,
) -> pd.DataFrame:
    """Performs the search on the corpus for the given query.

    Args:
        model (SentenceTransformer): the model used to encode data.
        query (str): the query.
        X (np.ndarray): the corpus embedding.
        doc_ids (list[str]): the documents' ids.
        doc_titles (list[str]): the documents' titles.
        top_k (int, optional): the number of documents to return.. Defaults to 25.

    Returns:
        pd.DataFrame: the top_k results with their score.
    """
    q_vec = model.encode([query])
    sims = model.similarity(q_vec, X).ravel()
    top = np.argsort(-sims)[:top_k]
    return pd.DataFrame(
        {
            "id": [doc_ids[i] for i in top],
            "score": np.round(sims[top], 3),
            "title": [doc_titles[i] for i in top],
        }
    )


if __name__ == "__main__":
    results = search_engine(
        query="Efficient Training and Evaluation of Recurrent Neural Network Language Models for Automatic Speech Recognition"
    )
    print(results)

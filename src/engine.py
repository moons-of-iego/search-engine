import numpy as np
import pandas as pd
from src.encoder import encode_query
from src.comparator import compare_texts
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from scipy.sparse import find, spmatrix
from sentence_transformers import SentenceTransformer


def search_engine_sparse(
    corpus: dict,
    X_corpus: spmatrix,
    encoder: CountVectorizer | TfidfTransformer,
    doc_ids: list[str],
    query: str,
    top_k: int = 10,
) -> pd.DataFrame:

    X_query = encode_query(query, encoder)
    scores, _ = compare_texts(X_query, X_corpus)
    scores = scores.ravel()
    top_indices = np.argsort(scores)[::-1][:top_k]

    return pd.DataFrame(
        {
            "id": [doc_ids[i] for i in top_indices],
            "score": [np.round(float(scores[i]), 3) for i in top_indices],
            "title": [corpus[doc_ids[i]]["title"] for i in top_indices],
        }
    )


def search_engine_transformer(
    corpus: dict,
    X_corpus: np.ndarray,
    encoder: SentenceTransformer,
    doc_ids: list[str],
    query: str,
    top_k: int = 10,
) -> pd.DataFrame:

    q_vec = encoder.encode([query], normalize_embeddings=True)
    sims = encoder.similarity(q_vec, X_corpus).ravel()
    top_indices = np.argsort(-sims)[:top_k]
    return pd.DataFrame(
        {
            "id": [doc_ids[i] for i in top_indices],
            "score": np.round(sims[top_indices], 3),
            "title": [corpus[doc_ids[i]]["title"] for i in top_indices],
        }
    )


if __name__ == "__main__":
    pass

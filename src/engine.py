import numpy as np
import pandas as pd
from src.encoder import encode_query, get_neighbors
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


def search_engine_transformer_enriched(
    corpus: dict,
    X_corpus: np.ndarray,
    encoder: SentenceTransformer,
    doc_ids: list[str],
    query: dict,
    top_k: int = 10,
    alpha: float = 0.5,
) -> pd.DataFrame:

    q_vec = encoder.encode([query["text"]], normalize_embeddings=True)

    # --- enrich the query with its neighbors in the corpus (references and citers given in queries.jsonl) ---
    neighbors = get_neighbors(query, corpus)
    if len(neighbors) > 0:
        neighbors_titles = [corpus[doc_id]["title"] for doc_id in neighbors]
        neighbors_vecs = encoder.encode(neighbors_titles, normalize_embeddings=True)
        q_vec = alpha * q_vec + (1 - alpha) * neighbors_vecs.mean(axis=0, keepdims=True)
        q_vec = q_vec / np.linalg.norm(q_vec)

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

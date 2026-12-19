from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer,
    ENGLISH_STOP_WORDS,
)
from sentence_transformers import SentenceTransformer
import re
from nltk.stem import SnowballStemmer
from scipy.sparse import find, spmatrix
from src.loader import load_dataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import torch
import torch.nn.functional as F
from src.gnn import build_edges, SAGE, mean_adjacency, GNNQueryEncoder

CACHE_DIR = Path(".cache")
stemmer = SnowballStemmer(language="english")
token_pattern = re.compile(r"(?u)\b\w\w+\b")


def encode_matrix(
    corpus: dict, add_text: bool = True, **kwargs
) -> tuple[spmatrix, CountVectorizer, list[str]]:
    """
    Encode corpus data on a Bag-of_words matrix. Each line represent a corpus document title and each column is a word.
    Each cell count the number of apparitions of the word on the title.
    Args:
        add_text (bool): Set to True to include the abstract on the data to encode. If False, only the titles are considered. Defaults to False.

    Returns:
        spmatrix: the sparse matrix Terms x Documents (a row is a term, a col is a document)
        CountVectorizer: the vectorizer
        list[str]: the document's ids.
    """
    doc_ids = list(corpus.keys())
    if add_text:
        doc_data = [
            f"{corpus[doc_id]['title']}. {corpus[doc_id].get('text', '')}"
            for doc_id in corpus
        ]
        print("* Encoding of titles + asbtracts")
    else:
        doc_data = [corpus[doc_id]["title"] for doc_id in corpus]
        print("* Encoding of titles only")
    vectorizer = CountVectorizer()
    X_corpus = vectorizer.fit_transform(doc_data)

    return X_corpus, vectorizer, doc_ids


def tokeniser(text: str) -> list[str]:
    """
    Performs tokenization for the sparse TFxIDF matrix implementation.
    Tokenizes the text, filters the stop-words and applies stemming using the SnowBall algorithm.
    Args:
        text (str): the text to tokenize.

    Returns:
        list[str]: the list of the tokenized words (or semantic units, considering that the stemming step produces non-english words) from the text.
    """
    tokens = token_pattern.findall(text.lower())
    return [stemmer.stem(token) for token in tokens if token not in ENGLISH_STOP_WORDS]


def encode_matrix_tfidf(corpus: dict, add_text: bool = False, **kwargs) -> tuple:
    """
    Encode corpus data on a TFxIDF matrix. Each line represent a corpus document title and each column is a word.
    Each cell is the TFxIDF score of the col word in the row document.
    This encoding remove the english stop words and the hapax (less than 2 occcurences).

    Returns:
        spmatrix: the sparse matrix Terms x Documents (a row is a term, a col is a document)
        CountVectorizer: the vectorizer
        list[str]: the document's ids.
    """
    doc_ids = list(corpus.keys())
    if add_text:
        doc_data = [
            f"{corpus[doc_id]['title']}. {corpus[doc_id].get('text', '')}"
            for doc_id in corpus
        ]
        print("* Encoding of titles + asbtracts")
    else:
        doc_data = [corpus[doc_id]["title"] for doc_id in corpus]
        print("* Encoding of titles only")
    vectorizer = TfidfVectorizer(tokenizer=tokeniser, token_pattern=None, min_df=2)
    X_corpus = vectorizer.fit_transform(doc_data)

    return X_corpus, vectorizer, doc_ids, doc_data


def print_feats(v, features, top_n=30):
    """Function given by the instructions."""
    _, ids, values = find(v)
    feats = [(ids[i], values[i], features[ids[i]]) for i in range(len(list(ids)))]
    top_feats = sorted(feats, key=lambda x: x[1], reverse=True)[0:top_n]
    return pd.DataFrame(
        {"word": [t[2] for t in top_feats], "value": [t[1] for t in top_feats]}
    )


def corpus_words_freq_distrib(
    X_corpus: spmatrix, features: np.ndarray, top_n: int = 30
):
    """Returns the top_n most used words in the corpus as a vector and as a plot."""
    v = np.sum(X_corpus, axis=0)

    # 2. Affichage du tableau des top_n mots les plus fréquents
    feats = print_feats(v, features, top_n=top_n)
    print(feats)

    plt.figure(figsize=(10, 7))
    # On inverse l'ordre ([::-1]) pour avoir le mot le plus fréquent tout en haut
    plt.barh(
        feats["word"][::-1], feats["value"][::-1], color="#66c2a5", edgecolor="white"
    )
    plt.title(
        f"Top {top_n} des mots les plus fréquents dans le corpus", fontweight="bold"
    )
    plt.xlabel("Nombre total d'occurrences")
    plt.ylabel("Mots")
    plt.grid(axis="x", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()


def encode_query(query: str, vectorizer: CountVectorizer | TfidfVectorizer) -> spmatrix:
    """Encode a query of multiple keywords using the vectorizer of the corpus."""
    return vectorizer.transform([query])


def encode_dense_matrix(
    corpus: dict,
    add_text: bool = False,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
):
    """Encode corpus data on a sentence-transforme embedding using an available model.
    Args:
        add_text (bool): Set to True to include the abstract on the data to encode. If False, only the titles are considered. Defaults to False.
        model_name (str): The model to use. Defaults to `sentence-transformers/all-MiniLM-L6-v2`.

    Returns:
        np.ndarray: the embedding converting in numpy format.
        SentenceTransformer: the model.
        list[str]: the document's ids.
        list[str]: the document's data (only the title, or the title + the text)
    """
    print("* Dense matrix encoding ...")
    print(f"* Model chosen : {model_name}")

    doc_ids = list(corpus.keys())
    if add_text:
        doc_data = [
            f"{corpus[doc_id]['title']}. {corpus[doc_id].get('text', '')}"
            for doc_id in corpus
        ]
        print("* Encoding of titles + asbtracts")
    else:
        doc_data = [corpus[doc_id]["title"] for doc_id in corpus]
        print("* Encoding of titles only")
    cache_path = (
        CACHE_DIR / f"dense_matrix_data_{model_name.split("/")[-1]}.npy"
        if add_text
        else CACHE_DIR / f"dense_matrix_titles_{model_name.split("/")[-1]}.npy"
    )
    model = SentenceTransformer(model_name)

    if cache_path.exists():
        X_corpus = np.load(cache_path)
        print("* Cache file found and loaded.")
        return X_corpus, model, doc_ids, doc_data

    print("* Encoding dense matrix embedding ...")
    X_corpus = model.encode(
        doc_data,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    print("* Embedding saved in cache.")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, X_corpus)

    return X_corpus, model, doc_ids, doc_data



def get_neighbors(doc: dict, corpus: dict) -> list[str]:
    """Get the neighbors of a document in the citation graph (the documents it cites and the documents citing it) which are in the corpus.

    Args:
        doc (dict): the document (from corpus.jsonl or queries.jsonl).
        corpus (dict): the corpus documents.

    Returns:
        list[str]: the ids of the neighbors which are in the corpus.
    """
    neighbors = doc["metadata"]["references"] + doc["metadata"]["cited_by"]
    return [doc_id for doc_id in neighbors if doc_id in corpus]


def encode_dense_matrix_enriched(
    corpus: dict,
    add_text: bool = False,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    alpha: float = 0.5,
):
    """Encode corpus data on a sentence-transformer embedding enriched with the citation graph.
    The embedding of each document becomes: alpha * its own embedding + (1 - alpha) * the mean embedding of its neighbors in the corpus.

    Args:
        add_text (bool): Set to True to include the abstract on the data to encode. If False, only the titles are considered. Defaults to False.
        model_name (str): The model to use. Defaults to `sentence-transformers/all-MiniLM-L6-v2`.
        alpha (float, optional): the weight of the document's own embedding (1 means no enrichment). Defaults to 0.5.

    Returns:
        np.ndarray: the enriched embedding.
        SentenceTransformer: the model.
        list[str]: the document's ids.
        list[str]: the document's data (only the title, or the title + the text)
    """
    X_corpus, model, doc_ids, doc_data = encode_dense_matrix(
        corpus, add_text, model_name
    )
    id_to_idx = {doc_id: idx for idx, doc_id in enumerate(doc_ids)}

    print("* Enriching dense matrix embedding with the citation graph ...")
    X_enriched = X_corpus.copy()
    for idx, doc_id in enumerate(doc_ids):
        neighbors = get_neighbors(corpus[doc_id], corpus)
        if len(neighbors) > 0:
            neighbors_indices = [id_to_idx[neighbor] for neighbor in neighbors]
            neighbors_mean = X_corpus[neighbors_indices].mean(axis=0)
            X_enriched[idx] = alpha * X_corpus[idx] + (1 - alpha) * neighbors_mean

    # --- normalize again, so that the dot product is still the cosine similarity ---
    X_enriched = X_enriched / np.linalg.norm(X_enriched, axis=1, keepdims=True)

    return X_enriched, model, doc_ids, doc_data

if __name__ == "__main__":
    corpus, _, _ = load_dataset()
    X_corpus, vectoriser, doc_ids = encode_matrix(corpus)
    print(f"Forme de la matrice: {X_corpus.shape}")
    features = vectoriser.get_feature_names_out()

    print("--")
    print("Example of a line of the sparse matrix:")
    k = 1
    print(f"Title: {corpus[doc_ids[k]]["title"]}")
    print("Vector", print_feats(X_corpus[k], features))

    print("--")
    n = 30
    print(f"{n} most commons words of the corpus:")
    corpus_words_freq_distrib(X_corpus, features, n)


def encode_gnn(
    corpus: dict,
    add_text: bool = True,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    steps: int = 200,
    batch_size: int = 1024,
    seed: int = 42,
):
    """Même signature de sortie que encode_dense_matrix."""
    torch.manual_seed(seed)
    X_docs, text_model, doc_ids, doc_data = encode_dense_matrix(
        corpus, add_text, model_name
    )
    X_titles = encode_dense_matrix(corpus, False, model_name)[0]
    x = torch.from_numpy(X_docs).float()
    titles = torch.from_numpy(X_titles).float()

    edges = build_edges(corpus, doc_ids)
    n, m = len(doc_ids), edges.shape[1]
    print(f"* Graphe : {n} noeuds, {m} arêtes")
    if m < 2:
        raise ValueError("Pas assez d'arêtes entre documents du corpus.")

    gnn = SAGE(x.shape[1])
    optimizer = torch.optim.Adam(gnn.parameters(), lr=1e-4, weight_decay=1e-4)

    for step in range(steps):
        perm = torch.randperm(m)
        n_sup = max(1, int(0.3 * m))
        sup = edges[:, perm[:n_sup][:batch_size]]
        adj = mean_adjacency(edges[:, perm[n_sup:]], n)

        flip = torch.rand(sup.shape[1]) < 0.5
        src = torch.where(flip, sup[1], sup[0])
        dst = torch.where(flip, sup[0], sup[1])

        query_z = gnn(titles[src])
        doc_z = gnn(x, adj)[dst]
        logits = query_z @ doc_z.T / 0.05
        loss = F.cross_entropy(logits, torch.arange(len(src)))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 20 == 0:
            print(f"* étape {step:3d}  loss {loss.item():.3f}")

    gnn.eval()
    with torch.no_grad():
        Z = gnn(x, mean_adjacency(edges, n)).numpy()
    return Z, GNNQueryEncoder(text_model, gnn), doc_ids, doc_data

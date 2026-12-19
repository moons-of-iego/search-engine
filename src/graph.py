import networkx as nx
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from src.loader import load_dataset

CACHE_DIR = Path(".cache")


def build_graph(corpus: dict, queries: dict) -> nx.DiGraph:
    """Build the citation graph from the metadata of the corpus and of the queries. An edge u -> v means "u cites v".

    The outside documents (only known by their id) linked to a single document of the dataset are not kept:
    they do not connect anything, and keeping them makes the graph too heavy (~5 millions edges).

    Returns:
        nx.DiGraph: the citation graph.
    """
    edges = []
    for documents in (corpus, queries):
        for doc_id, doc in documents.items():
            for ref_id in doc["metadata"]["references"]:
                edges.append((doc_id, ref_id))
            for citer_id in doc["metadata"]["cited_by"]:
                edges.append((citer_id, doc_id))

    nb_links = {}
    for u, v in edges:
        for node in (u, v):
            if node not in corpus and node not in queries:
                nb_links[node] = nb_links.get(node, 0) + 1

    kept_nodes = set(corpus) | set(queries)
    kept_nodes |= {node for node, n in nb_links.items() if n >= 2}

    G = nx.DiGraph()
    G.add_nodes_from(corpus)
    G.add_nodes_from(queries)
    G.add_edges_from([(u, v) for u, v in edges if u in kept_nodes and v in kept_nodes])

    return G


def load_graph(corpus: dict, queries: dict) -> nx.DiGraph:
    """Load the citation graph from the cache if it exists, else build it and save it in the cache.

    Returns:
        nx.DiGraph: the citation graph.
    """
    cache_path = CACHE_DIR / "graph.pkl"

    if cache_path.exists():
        with cache_path.open("rb") as f:
            G = pickle.load(f)
        print("Cache file found and loaded.")
        return G

    print("building citation graph ...")
    G = build_graph(corpus, queries)

    print("graph saved in cache.")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as f:
        pickle.dump(G, f, protocol=pickle.HIGHEST_PROTOCOL)

    return G


def graph_stats(G: nx.DiGraph) -> dict:
    """Computes the elementary indicators of the graph: size, density and degrees."""
    in_degrees = [degree for _, degree in G.in_degree()]
    out_degrees = [degree for _, degree in G.out_degree()]

    return {
        "Nodes": G.number_of_nodes(),
        "Edges": G.number_of_edges(),
        "Density": nx.density(G),
        "In-degree mean": float(np.mean(in_degrees)),
        "In-degree variance": float(np.var(in_degrees)),
        "Out-degree mean": float(np.mean(out_degrees)),
        "Out-degree variance": float(np.var(out_degrees)),
    }


def compute_centralities(G: nx.DiGraph, corpus: dict) -> pd.DataFrame:
    """Computes 3 centrality measures for the documents of the corpus.

    - in_degree: number of citations received (read in the metadata, i.e. in the full graph).
    - pagerank: a document is central if it is cited by central documents.
    - authority (HITS): a document is an authority if it is cited by good hubs (documents citing many authorities).

    Returns:
        pd.DataFrame: one row per document of the corpus.
    """
    print("computing centralities ...")
    pagerank = nx.pagerank(G)
    _, authorities = nx.hits(G, max_iter=1000)

    doc_ids = list(corpus.keys())
    return pd.DataFrame(
        {
            "id": doc_ids,
            "title": [corpus[doc_id]["title"] for doc_id in doc_ids],
            "in_degree": [
                len(corpus[doc_id]["metadata"]["cited_by"]) for doc_id in doc_ids
            ],
            "pagerank": [pagerank[doc_id] for doc_id in doc_ids],
            "authority": [authorities[doc_id] for doc_id in doc_ids],
        }
    )


def print_top_documents(centralities: pd.DataFrame, measure: str, top_n: int = 10):
    """Print the top_n most central documents of the corpus for a given measure."""
    top = centralities.sort_values(measure, ascending=False).head(top_n)
    print(f"Top {top_n} des articles selon '{measure}' :")
    print(top[[measure, "title"]].to_string(index=False))


if __name__ == "__main__":
    corpus, queries, _ = load_dataset()
    G = load_graph(corpus, queries)

    print("Graph stats:")
    print(pd.Series(graph_stats(G)).to_string())

    centralities = compute_centralities(G, corpus)
    for measure in ["in_degree", "pagerank", "authority"]:
        print("")
        print_top_documents(centralities, measure)

    print("")
    print("Spearman correlation between the measures:")
    print(centralities[["in_degree", "pagerank", "authority"]].corr(method="spearman"))

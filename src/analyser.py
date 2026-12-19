from src.loader import load_dataset
from src.encoder import encode_matrix_tfidf
from pathlib import Path
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

os.environ["LOKY_MAX_CPU_COUNT"] = "4"  # avoids a warning of scikit-learn on Windows


def get_avg_score(qrels_valid: dict):
    """Get accuracy score for each query."""
    ratios = []
    for docs in qrels_valid.values():
        ratios.append(sum(docs.values()) / len(docs))
    return ratios


def plot_ratios_distribution(ratios: list[float]):
    """Plot the accuracy score distribution."""
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(8, 5))

    mean_ratio = np.mean(ratios)
    median_ratio = np.median(ratios)

    sns.histplot(ratios, bins=20, kde=False, color="#66c2a5", edgecolor="white")

    plt.axvline(
        mean_ratio,
        color="crimson",
        linestyle="--",
        linewidth=1.5,
        label=f"Moyenne : {mean_ratio:.3f} ({mean_ratio*100:.1f}%)",
    )
    plt.axvline(
        median_ratio,
        color="navy",
        linestyle=":",
        linewidth=1.5,
        label=f"Médiane : {median_ratio:.3f} ({median_ratio*100:.1f}%)",
    )

    plt.title(
        f"Distribution de la proportion de documents pertinents ({len(ratios)} requêtes)",
        fontweight="bold",
    )
    plt.xlabel("Proportion de documents pertinents par requête (ratio)")
    plt.ylabel("Nombre de requêtes")
    plt.legend()
    plt.tight_layout()
    plt.show()


def query_example(qrels: dict, corpus: dict, queries: dict):
    """Get an example of the query structure."""
    example_query_id = next(iter(qrels))
    candidates = qrels[example_query_id]
    positive_ids = [doc_id for doc_id, score in candidates.items() if score == 1]
    negative_ids = [doc_id for doc_id, score in candidates.items() if score == 0]

    query_title = queries[example_query_id]["text"]
    positive_titles = [corpus[doc_id]["title"] for doc_id in positive_ids]
    negative_titles = [corpus[doc_id]["title"] for doc_id in negative_ids]

    print(f"Requête : {query_title}\n")
    print("Articles cités (positifs) :")
    for title in positive_titles:
        print(f"  - {title}")

    print("\nArticles aléatoires (négatifs) :")
    for title in negative_titles[:5]:
        print(f"  - {title}")


def get_candidates_infos(corpus: dict, queries: dict, qrels: dict) -> pd.DataFrame:
    """Get information about the candidate of each (query, candidate) pair of valid.tsv.

    Returns:
        pd.DataFrame: one row per pair, with the columns:
            - relevant: 1 if the candidate is cited by the query, else 0.
            - citations: number of citations received by the candidate (its popularity).
            - year_gap: year of the query - year of the candidate (> 0 if the candidate is older).
            - known_reference: the candidate is already given in the references of the query (queries.jsonl).
            - two_hop_paths: number of references of the query citing the candidate (query -> reference -> candidate).
            - cocitations: number of documents citing both the query and the candidate.
    """
    rows = []
    for q_id, candidates in qrels.items():
        query = queries[q_id]
        query_references = set(query["metadata"]["references"])
        query_citers = set(query["metadata"]["cited_by"])

        for doc_id, relevant in candidates.items():
            doc = corpus[doc_id]
            doc_citers = set(doc["metadata"]["cited_by"])
            rows.append(
                {
                    "query_id": q_id,
                    "doc_id": doc_id,
                    "relevant": relevant,
                    "citations": len(doc_citers),
                    "query_year": query["metadata"]["year"],
                    "doc_year": doc["metadata"]["year"],
                    "known_reference": doc_id in query_references,
                    "two_hop_paths": len(query_references & doc_citers),
                    "cocitations": len(query_citers & doc_citers),
                }
            )

    infos = pd.DataFrame(rows)
    infos["year_gap"] = infos["query_year"] - infos["doc_year"]
    return infos


def plot_citations_distribution(infos: pd.DataFrame):
    """Plot the distribution of the number of citations received by the relevant and the not relevant candidates."""
    relevant = infos[infos["relevant"] == 1]["citations"] + 1
    not_relevant = infos[infos["relevant"] == 0]["citations"] + 1

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(8, 5))

    # log scale: binrange is given in powers of 10 (from 1 to 100 000 citations)
    sns.histplot(
        not_relevant,
        bins=40,
        binrange=(0, 5),
        log_scale=True,
        stat="proportion",
        color="#fc8d62",
        edgecolor="white",
        alpha=0.6,
        label="Non pertinents",
    )
    sns.histplot(
        relevant,
        bins=40,
        binrange=(0, 5),
        log_scale=True,
        stat="proportion",
        color="#66c2a5",
        edgecolor="white",
        alpha=0.6,
        label="Pertinents",
    )

    plt.axvline(
        relevant.median(),
        color="crimson",
        linestyle="--",
        linewidth=1.5,
        label=f"Médiane pertinents : {relevant.median() - 1:.0f} citations",
    )
    plt.axvline(
        not_relevant.median(),
        color="navy",
        linestyle=":",
        linewidth=1.5,
        label=f"Médiane non pertinents : {not_relevant.median() - 1:.0f} citations",
    )

    plt.title("Nombre de citations reçues par les candidats", fontweight="bold")
    plt.xlabel("Nombre de citations reçues + 1 (échelle log)")
    plt.ylabel("Proportion des candidats")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_publication_years(corpus: dict):
    """Plot the number of documents of the corpus published each year."""
    years = [
        doc["metadata"]["year"]
        for doc in corpus.values()
        if doc["metadata"]["year"] is not None
    ]

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(8, 5))
    sns.histplot(years, discrete=True, color="#66c2a5", edgecolor="white")
    plt.yscale("log")
    plt.title("Nombre d'articles du corpus par année de publication", fontweight="bold")
    plt.xlabel("Année de publication")
    plt.ylabel("Nombre d'articles (échelle log)")
    plt.tight_layout()
    plt.show()


def plot_year_gap_distribution(infos: pd.DataFrame):
    """Plot the distribution of the gap between the year of the query and the year of the candidate."""
    relevant = infos[infos["relevant"] == 1]["year_gap"].dropna()
    not_relevant = infos[infos["relevant"] == 0]["year_gap"].dropna()

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(8, 5))
    sns.histplot(
        not_relevant.clip(-15, 40),
        discrete=True,
        stat="proportion",
        color="#fc8d62",
        edgecolor="white",
        alpha=0.6,
        label=f"Non pertinents ({(not_relevant < 0).mean() * 100:.1f}% plus récents que la requête)",
    )
    sns.histplot(
        relevant.clip(-15, 40),
        discrete=True,
        stat="proportion",
        color="#66c2a5",
        edgecolor="white",
        alpha=0.6,
        label=f"Pertinents ({(relevant < 0).mean() * 100:.1f}% plus récents que la requête)",
    )
    plt.axvline(
        0, color="crimson", linestyle="--", linewidth=1.5, label="Année de la requête"
    )

    plt.title(
        "Écart entre l'année de la requête et celle du candidat", fontweight="bold"
    )
    plt.xlabel("Année de la requête - année du candidat")
    plt.ylabel("Proportion des candidats")
    plt.legend()
    plt.tight_layout()
    plt.show()


def print_graph_signals(infos: pd.DataFrame):
    """Print the share of the hidden relevant candidates (not given in the references of the query)
    and of the not relevant candidates which are linked to the query in the citation graph.
    """
    hidden = infos[(infos["relevant"] == 1) & ~infos["known_reference"]]
    not_relevant = infos[infos["relevant"] == 0]

    print(f"Pertinents absents des références fournies (cachés) : {len(hidden)}")
    print("Reliés par un chemin à 2 sauts (requête -> référence -> candidat) :")
    print(f"  - pertinents cachés : {(hidden['two_hop_paths'] > 0).mean() * 100:.1f}%")
    print(
        f"  - non pertinents : {(not_relevant['two_hop_paths'] > 0).mean() * 100:.1f}%"
    )
    print("Co-cités (un même article cite la requête et le candidat) :")
    print(f"  - pertinents cachés : {(hidden['cocitations'] > 0).mean() * 100:.1f}%")
    print(f"  - non pertinents : {(not_relevant['cocitations'] > 0).mean() * 100:.1f}%")


def plot_genealogy_tree(q_id: str, corpus: dict, queries: dict, qrels: dict):
    """Plot the 'genealogy tree' of a query: the query, its references (given in queries.jsonl) and its candidates
    (the hidden relevant ones and 6 not relevant ones). A green line joins a reference to a candidate it cites.
    """
    query = queries[q_id]
    references = query["metadata"]["references"]
    relevant_ids = [doc_id for doc_id, score in qrels[q_id].items() if score == 1]
    hidden_ids = [doc_id for doc_id in relevant_ids if doc_id not in references]
    not_relevant_ids = [doc_id for doc_id, score in qrels[q_id].items() if score == 0][
        :6
    ]
    candidate_ids = hidden_ids + not_relevant_ids

    # --- one level per generation, the documents of a level are spread regularly from left to right ---
    x_references = np.linspace(0, 1, len(references))
    x_candidates = np.linspace(0, 1, len(candidate_ids))

    sns.set_theme(style="white")
    plt.figure(figsize=(14, 7))

    for x in x_references:
        plt.plot([0.5, x], [2, 1], color="lightgray", zorder=1)

    for i, ref_id in enumerate(references):
        for j, doc_id in enumerate(candidate_ids):
            if ref_id in corpus[doc_id]["metadata"]["cited_by"]:
                plt.plot(
                    [x_references[i], x_candidates[j]],
                    [1, 0],
                    color="#66c2a5",
                    linewidth=2,
                    zorder=1,
                )

    references_colors = [
        "#66c2a5" if ref_id in relevant_ids else "gray" for ref_id in references
    ]
    plt.scatter([0.5], [2], s=400, color="black", zorder=2, label="Requête")
    plt.scatter(
        x_references, [1] * len(references), s=100, color=references_colors, zorder=2
    )
    plt.scatter(
        x_candidates[: len(hidden_ids)],
        [0] * len(hidden_ids),
        s=350,
        marker="*",
        color="#66c2a5",
        edgecolor="black",
        zorder=2,
        label="Pertinent caché",
    )
    plt.scatter(
        x_candidates[len(hidden_ids) :],
        [0] * len(not_relevant_ids),
        s=150,
        marker="X",
        color="#fc8d62",
        zorder=2,
        label="Non pertinent",
    )

    for x, doc_id in zip(x_candidates, candidate_ids):
        plt.text(
            x,
            -0.12,
            corpus[doc_id]["title"][:35],
            rotation=25,
            ha="right",
            va="top",
            fontsize=8,
        )

    plt.yticks([0, 1, 2], ["Candidats", "Références connues", "Requête"])
    plt.xticks([])
    plt.ylim(-1, 2.3)
    plt.title(f"Arbre généalogique de la requête : {query['text']}", fontweight="bold")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.show()


def get_topics(corpus: dict, queries: dict, nb_topics: int = 8):
    """Split the corpus into thematic groups: TFxIDF encoding of the titles (see src.encoder), reduced to 100 dimensions
    with a SVD, then grouped with k-means. Each group is named by the 3 most important words of its center.

    Returns:
        np.ndarray: the reduced embedding of the corpus (normalized: the dot product is the cosine similarity).
        np.ndarray: the group of each document of the corpus.
        np.ndarray: the reduced embedding of the queries (titles only).
        np.ndarray: the group of each query.
        list[str]: the names of the groups.
    """
    X_corpus, vectorizer, _, _ = encode_matrix_tfidf(corpus)
    svd = TruncatedSVD(n_components=100, random_state=0)
    X_corpus_reduced = normalize(svd.fit_transform(X_corpus))

    kmeans = KMeans(n_clusters=nb_topics, random_state=0, n_init=5)
    corpus_topics = kmeans.fit_predict(X_corpus_reduced)

    queries_titles = [query["text"] for query in queries.values()]
    X_queries_reduced = normalize(svd.transform(vectorizer.transform(queries_titles)))
    queries_topics = kmeans.predict(X_queries_reduced)

    features = vectorizer.get_feature_names_out()
    centers = svd.inverse_transform(kmeans.cluster_centers_)
    topics_names = [
        " / ".join(features[np.argsort(center)[::-1][:3]]) for center in centers
    ]

    return (
        X_corpus_reduced,
        corpus_topics,
        X_queries_reduced,
        queries_topics,
        topics_names,
    )


def plot_corpus_map(
    X_corpus_reduced: np.ndarray,
    corpus_topics: np.ndarray,
    topics_names: list[str],
    corpus: dict,
    queries: dict,
    qrels: dict,
    q_id: str,
):
    """Plot a map of the corpus with t-SNE (on 5000 random documents, t-SNE being slow), colored by thematic group.
    The candidates of the query q_id are shown on top: stars for the relevant ones, crosses for the others.
    """
    id_to_idx = {doc_id: idx for idx, doc_id in enumerate(corpus.keys())}
    candidates_indices = [id_to_idx[doc_id] for doc_id in qrels[q_id]]

    rng = np.random.default_rng(0)
    sample_indices = rng.choice(len(corpus), size=5000, replace=False)
    indices = np.unique(np.concatenate([sample_indices, candidates_indices]))

    print("computing t-SNE ...")
    X_2d = TSNE(n_components=2, random_state=0).fit_transform(X_corpus_reduced[indices])
    point = {
        idx: n for n, idx in enumerate(indices)
    }  # index in the corpus -> index on the map

    sns.set_theme(style="white")
    plt.figure(figsize=(11, 9))
    plt.scatter(
        X_2d[:, 0], X_2d[:, 1], c=corpus_topics[indices], cmap="Set2", s=5, alpha=0.6
    )

    for k, name in enumerate(topics_names):
        center = np.median(X_2d[corpus_topics[indices] == k], axis=0)
        plt.text(
            center[0],
            center[1],
            name,
            fontsize=10,
            fontweight="bold",
            ha="center",
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"),
        )

    for doc_id, score in qrels[q_id].items():
        x, y = X_2d[point[id_to_idx[doc_id]]]
        if score == 1:
            plt.scatter(
                x, y, marker="*", s=400, color="crimson", edgecolor="black", zorder=3
            )
        else:
            plt.scatter(
                x, y, marker="X", s=130, color="navy", edgecolor="white", zorder=3
            )

    plt.title(
        f"Carte du corpus (t-SNE) et candidats de la requête : {queries[q_id]['text']}",
        fontweight="bold",
    )
    plt.axis("off")
    plt.tight_layout()
    plt.show()


def plot_who_cites_whom(
    infos: pd.DataFrame,
    corpus: dict,
    queries: dict,
    corpus_topics: np.ndarray,
    queries_topics: np.ndarray,
    topics_names: list[str],
):
    """Plot, for each thematic group of query, the share of its citations (relevant candidates) in each thematic group."""
    corpus_idx = {doc_id: idx for idx, doc_id in enumerate(corpus.keys())}
    queries_idx = {q_id: idx for idx, q_id in enumerate(queries.keys())}
    relevant = infos[infos["relevant"] == 1]

    query_groups = [
        topics_names[queries_topics[queries_idx[q_id]]] for q_id in relevant["query_id"]
    ]
    cited_groups = [
        topics_names[corpus_topics[corpus_idx[doc_id]]] for doc_id in relevant["doc_id"]
    ]
    table = pd.crosstab(
        pd.Series(query_groups, name="Groupe de la requête"),
        pd.Series(cited_groups, name="Groupe de l'article cité"),
        normalize="index",
    )

    sns.set_theme(style="white")
    plt.figure(figsize=(11, 8))
    sns.heatmap(table, annot=True, fmt=".0%", cmap="Blues", cbar=False)
    plt.title("Qui cite qui ? (chaque ligne fait 100 %)", fontweight="bold")
    plt.xticks(rotation=40, ha="right")
    plt.tight_layout()
    plt.show()

    same_group = np.mean(np.array(query_groups) == np.array(cited_groups))
    print(f"Citations dans le même groupe que la requête : {same_group * 100:.1f}%")


def print_similarity_by_topic(
    infos: pd.DataFrame,
    corpus: dict,
    queries: dict,
    X_corpus_reduced: np.ndarray,
    X_queries_reduced: np.ndarray,
    corpus_topics: np.ndarray,
    queries_topics: np.ndarray,
):
    """Print the mean text similarity between a query and its citations, inside and outside the thematic group of the query."""
    corpus_idx = {doc_id: idx for idx, doc_id in enumerate(corpus.keys())}
    queries_idx = {q_id: idx for idx, q_id in enumerate(queries.keys())}
    relevant = infos[infos["relevant"] == 1]

    same_group_sims = []
    other_group_sims = []
    for q_id, doc_id in zip(relevant["query_id"], relevant["doc_id"]):
        q_idx, doc_idx = queries_idx[q_id], corpus_idx[doc_id]
        sim = float(X_queries_reduced[q_idx] @ X_corpus_reduced[doc_idx])
        if queries_topics[q_idx] == corpus_topics[doc_idx]:
            same_group_sims.append(sim)
        else:
            other_group_sims.append(sim)

    print("Similarité moyenne entre une requête et ses citations :")
    print(f"  - dans le même groupe : {np.mean(same_group_sims):.3f}")
    print(f"  - dans un autre groupe : {np.mean(other_group_sims):.3f}")


if __name__ == "__main__":
    # Load the dataset

    print("Loading dataset...")
    corpus, queries, qrels_valid = load_dataset()

    print(f"Loaded {len(corpus)} documents in corpus")
    print(f"Loaded {len(queries)} queries")
    print(f"Loaded relevance for {len(qrels_valid)} queries (dataset)")

    pair_query_nb = sum(len(docs) for docs in qrels_valid.values())
    print(f"Loaded {pair_query_nb} queries / documents pairs.")
    assert pair_query_nb == len(
        pd.read_csv(Path("dataset/valid.tsv"), sep="\t")
    ), "number of queries / documents pairs different than valid.tsv length."

    query_example(qrels_valid, corpus, queries)
    ratios = get_avg_score(qrels_valid)
    plot_ratios_distribution(ratios)

    # --- exploration of the citation graph (inspired by the "science of science") ---
    infos = get_candidates_infos(corpus, queries, qrels_valid)
    plot_citations_distribution(infos)
    plot_publication_years(corpus)
    plot_year_gap_distribution(infos)

    print("")
    print_graph_signals(infos)
    plot_genealogy_tree(
        "5b48f705f73ccdf32c314a7ad932ef7d51b84597", corpus, queries, qrels_valid
    )  # Massive MIMO Has Unlimited Capacity
    plot_genealogy_tree(
        "1a66df57f88e689438d505474eff73e3a9180c5b", corpus, queries, qrels_valid
    )  # Survey on modeling and indexing events in multimedia

    X_corpus_reduced, corpus_topics, X_queries_reduced, queries_topics, topics_names = (
        get_topics(corpus, queries)
    )
    plot_corpus_map(
        X_corpus_reduced,
        corpus_topics,
        topics_names,
        corpus,
        queries,
        qrels_valid,
        "5b48f705f73ccdf32c314a7ad932ef7d51b84597",
    )
    plot_who_cites_whom(
        infos, corpus, queries, corpus_topics, queries_topics, topics_names
    )
    print_similarity_by_topic(
        infos,
        corpus,
        queries,
        X_corpus_reduced,
        X_queries_reduced,
        corpus_topics,
        queries_topics,
    )

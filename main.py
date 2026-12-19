from src.loader import load_dataset
from src.encoder import (
    encode_matrix,
    encode_matrix_tfidf,
    encode_dense_matrix,
    encode_dense_matrix_enriched,
    encode_gnn,
)
from src.engine import (
    search_engine_sparse,
    search_engine_transformer,
    search_engine_transformer_enriched,
)
from src.metrics import compute_metrics, hidden_positives_results
import random

query = (
    "DC and RF breakdown voltage characteristics of SiGe HBTs for WiFi PA applications"
)
query2 = "Gaussian Process Regression Networks"


def search_v1(
    encode_fn, search_fn, query: str, add_text: bool = False, **encoder_kwargs
):
    """Performs the search for a particular query.

    Args:
        encode_fn: the corpus encoder function.
        search_fn: the search engine function.
        query (str): the query to search.
    """
    corpus, _, _ = load_dataset()
    X_corpus, encoder, doc_ids, _ = encode_fn(corpus, add_text, **encoder_kwargs)
    result = search_fn(corpus, X_corpus, encoder, doc_ids, query=query)
    print(f"query: {query}")
    print(result.to_string(index=False))


def search_v2(
    encode_fn,
    search_fn,
    nb_queries: int | None = 5,
    seed: int | None = None,
    add_text: bool = False,
    **encoder_kwargs,
) -> dict:
    """Evaluates a search engine on candidate subsets defined in qrels.

    Encodes the corpus using `encode_fn`, then ranks the candidate documents
    associated with each query using `search_fn`. If `nb_queries` is an integer,
    samples that many queries at random and prints their ranked results; if
    `None`, evaluates the entire query set silently.

    Args:
        encode_fn (Callable): Corpus encoding function returning `(X_corpus, encoder, doc_ids, doc_titles)`.
        search_fn (Callable): Search function scoring candidate documents for a query and returning a DataFrame with `"id"`, `"score"`, and `"title"` columns.
        nb_queries (int | None, optional): Number of random queries to sample and display in the terminal. Evaluates all queries without printing if `None`. Defaults to 5.
        seed (int | None, optional): a seed to always choose the same `nb_queries` queries. If None, the choice is completely random. Defaults to None.
        add_text (bool, optional): Whether to include document abstracts/texts in
            addition to titles during encoding. Defaults to False.
        **encoder_kwargs: Additional keyword arguments forwarded directly to
            `encode_fn` (e.g., `model_name`).

    Returns:
        dict[str, pd.DataFrame]: Mapping from query ID to a ranked DataFrame of
        candidate documents, enriched with a `"relevant"` ground-truth column.
    """
    corpus, queries, qrels = load_dataset()
    X_corpus, encoder, doc_ids, doc_titles = encode_fn(
        corpus, add_text, **encoder_kwargs
    )
    id_to_idx = {doc_id: idx for idx, doc_id in enumerate(doc_ids)}

    if nb_queries is None:
        query_keys = list(qrels.keys())
    else:  # get random keys``
        rng = random.Random(seed)
        query_keys = rng.sample(list(qrels.keys()), k=nb_queries)

    results = {}
    for q_id in query_keys:
        query = queries[q_id]
        query_title = query["text"]
        # --- reduce the dimension of the embedding to only consider the "mini-batch" provided by valid.tsv ---
        keys_batch_corpus = list(qrels[q_id].keys())
        batch_indices = [
            id_to_idx[key] for key in keys_batch_corpus
        ]  # indices of the embedding matrix rows corresponding to the batch corpus keys.

        doc_ids_batch = [doc_ids[idx] for idx in batch_indices]
        X_batch = X_corpus[batch_indices]

        result = search_fn(
            corpus=corpus,
            X_corpus=X_batch,
            encoder=encoder,
            doc_ids=doc_ids_batch,
            query=query_title,
            top_k=len(doc_ids_batch),
        )
        result["relevant"] = [qrels[q_id][doc_id] for doc_id in result["id"]]
        results[q_id] = result

        if isinstance(nb_queries, int):
            print("")
            print(f"=== Requête {q_id}: {query_title} ===")
            print("")
            print(result[["score", "title", "relevant"]].to_string(index=False))

    return results


def search_v3(
    encode_fn,
    search_fn,
    nb_queries: int | None = 5,
    seed: int | None = None,
    add_text: bool = False,
    **encoder_kwargs,
) -> dict:
    """Same as `search_v2`, but the whole query (title + metadata) is given to `search_fn`, and not only its title.
    It is used by the engines enriched with the citation graph, which need the references of the query
    (e.g. `search_engine_transformer_enriched`).

    Args:
        encode_fn (Callable): Corpus encoding function returning `(X_corpus, encoder, doc_ids, doc_titles)`.
        search_fn (Callable): Search function scoring candidate documents for a query (dict) and returning a DataFrame with `"id"`, `"score"`, and `"title"` columns.
        nb_queries (int | None, optional): Number of random queries to sample and display in the terminal. Evaluates all queries without printing if `None`. Defaults to 5.
        seed (int | None, optional): a seed to always choose the same `nb_queries` queries. If None, the choice is completely random. Defaults to None.
        add_text (bool, optional): Whether to include document abstracts/texts in
            addition to titles during encoding. Defaults to False.
        **encoder_kwargs: Additional keyword arguments forwarded directly to
            `encode_fn` (e.g., `model_name`).

    Returns:
        dict[str, pd.DataFrame]: Mapping from query ID to a ranked DataFrame of
        candidate documents, enriched with a `"relevant"` ground-truth column.
    """
    corpus, queries, qrels = load_dataset()
    X_corpus, encoder, doc_ids, doc_titles = encode_fn(
        corpus, add_text, **encoder_kwargs
    )
    id_to_idx = {doc_id: idx for idx, doc_id in enumerate(doc_ids)}

    if nb_queries is None:
        query_keys = list(qrels.keys())
    else:  # get random keys
        rng = random.Random(seed)
        query_keys = rng.sample(list(qrels.keys()), k=nb_queries)

    results = {}
    for q_id in query_keys:
        query = queries[q_id]
        # --- reduce the dimension of the embedding to only consider the "mini-batch" provided by valid.tsv ---
        keys_batch_corpus = list(qrels[q_id].keys())
        batch_indices = [id_to_idx[key] for key in keys_batch_corpus]

        doc_ids_batch = [doc_ids[idx] for idx in batch_indices]
        X_batch = X_corpus[batch_indices]

        result = search_fn(
            corpus=corpus,
            X_corpus=X_batch,
            encoder=encoder,
            doc_ids=doc_ids_batch,
            query=query,
            top_k=len(doc_ids_batch),
        )
        result["relevant"] = [qrels[q_id][doc_id] for doc_id in result["id"]]
        results[q_id] = result

        if isinstance(nb_queries, int):
            print("")
            print(f"=== Requête {q_id}: {query['text']} ===")
            print("")
            print(result[["score", "title", "relevant"]].to_string(index=False))

    return results


if __name__ == "__main__":
    # results_sparse = search_v2(
    #     encode_fn=encode_matrix_tfidf, search_fn=search_engine_sparse, nb_queries=None
    # )
    # print("==== Results TFxIDF (only titles) ====")
    # compute_metrics(results_sparse)

    # print("")

    # results_dense = search_v2(
    #     encode_fn=encode_dense_matrix,
    #     search_fn=search_engine_transformer,
    #     nb_queries=None,
    # )
    # print("===== Results Transformer (only titles) =====")
    # compute_metrics(results_dense)

    # results_gnn = search_v2(
    #     encode_fn=encode_gnn,
    #     search_fn=search_engine_transformer,
    #     nb_queries=None,
    #     add_text=False,
    #     model_name="BAAI/bge-base-en-v1.5",
    # )
    # print("===== Results GNN (only titles) =====")
    # compute_metrics(results_gnn)

    # print("")

    # results_sparse = search_v2(
    #     encode_fn=encode_matrix_tfidf,
    #     search_fn=search_engine_sparse,
    #     nb_queries=None,
    #     add_text=True,
    # )
    # print("==== Results TFxIDF (including abstracts) ====")
    # compute_metrics(results_sparse)

    # print("")

    # results_dense = search_v2(
    #     encode_fn=encode_dense_matrix,
    #     search_fn=search_engine_transformer,
    #     nb_queries=None,
    #     add_text=True,
    # )
    # print("===== Results Transformer (including abstracts) =====")
    # compute_metrics(results_dense)

    # results_gnn = search_v2(
    #     encode_fn=encode_gnn,
    #     search_fn=search_engine_transformer,
    #     nb_queries=None,
    #     add_text=True,
    #     model_name="BAAI/bge-base-en-v1.5",
    # )
    # print("===== Results GNN (including abstracts) =====")
    # compute_metrics(results_gnn)

    # --- citation graph: dense encoding enriched with the neighbors (parts 7 and 8) ---
    # results_dense = search_v2(
    #     encode_fn=encode_dense_matrix,
    #     search_fn=search_engine_transformer,
    #     nb_queries=None,
    # )
    # results_enriched = search_v3(
    #     encode_fn=encode_dense_matrix_enriched,
    #     search_fn=search_engine_transformer_enriched,
    #     nb_queries=None,
    # )
    # print("===== Results Transformer enriched with the citation graph (only titles) =====")
    # compute_metrics(results_enriched)

    # print("")

    # _, queries, _ = load_dataset()
    # print("===== Results Transformer (hidden relevant documents only) =====")
    # compute_metrics(hidden_positives_results(results_dense, queries))
    # print("===== Results Transformer enriched (hidden relevant documents only) =====")
    # compute_metrics(hidden_positives_results(results_enriched, queries))

    search_v1(
        encode_fn=encode_gnn,
        search_fn=search_engine_transformer,
        query=query,
        add_text=True,
        model_name="BAAI/bge-base-en-v1.5",
    )

    search_v2(
        encode_fn=encode_matrix_tfidf,
        search_fn=search_engine_sparse,
        nb_queries=5,
        seed=42,
        add_text=True,
        model_name="BAAI/bge-base-en-v1.5",
    )

    search_v2(
        encode_fn=encode_gnn,
        search_fn=search_engine_transformer,
        nb_queries=5,
        seed=42,
        add_text=True,
        model_name="BAAI/bge-base-en-v1.5",
    )

from src.loader import load_dataset
from src.encoder import encode_matrix, encode_matrix_tfidf, encode_dense_matrix
from src.engine import search_engine_sparse, search_engine_transformer
from src.metrics import compute_metrics
import random

query = (
    "DC and RF breakdown voltage characteristics of SiGe HBTs for WiFi PA applications"
)
query2 = "Gaussian Process Regression Networks"


def search_v1(encode_fn, search_fn, query: str, add_text: bool = False):
    """Performs the search for a particular query.

    Args:
        encode_fn: the corpus encoder function.
        search_fn: the search engine function.
        query (str): the query to search.
    """
    corpus, _, _ = load_dataset()
    X_corpus, encoder, doc_ids, _ = encode_fn(corpus, add_text)
    result = search_fn(corpus, X_corpus, encoder, doc_ids, query=query)
    print(result.to_string(index=False))


def search_v2(
    encode_fn, search_fn, nb_queries: int | None = 5, add_text: bool = False
) -> dict:
    """Performs the search using the given encoder and search engine. Allows the search for some random queries with plotting of the result or the search for the whole requests set.

    Args:
        encode_fn: the corpus encoder function.
        search_fn: the search engine function.
        nb_queries (int | None, optional): The number of queries to consider. If it is an integer k, it will search for k random queries among the dataset and print the results on the terminal. If it is None, it will search for the whole queries dataset. Defaults to 5.

    Returns:
        dict: the results of the search.
    """
    corpus, queries, qrels = load_dataset()
    X_corpus, encoder, doc_ids, doc_titles = encode_fn(corpus, add_text)
    id_to_idx = {doc_id: idx for idx, doc_id in enumerate(doc_ids)}

    if nb_queries is None:
        query_keys = list(qrels.keys())
    else:  # get random keys
        query_keys = random.sample(list(qrels.keys()), k=nb_queries)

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

    results_sparse = search_v2(
        encode_fn=encode_matrix_tfidf,
        search_fn=search_engine_sparse,
        nb_queries=None,
        add_text=True,
    )
    print("==== Results TFxIDF (including abstracts) ====")
    compute_metrics(results_sparse, True)

    print("")

    results_dense = search_v2(
        encode_fn=encode_dense_matrix,
        search_fn=search_engine_transformer,
        nb_queries=None,
        add_text=True,
    )
    print("===== Results Transformer (including abstracts) =====")
    compute_metrics(results_dense, True)

from sentence_transformers import MultiVectorEncoder

from src.loader import load_dataset
from src.metrics import compute_metrics, hidden_positives_results
import pandas as pd

def search_all(model, query_embeddings, document_embeddings, qid_to_pids: dict) -> dict:
    """Score the candidates of each query with the MaxSim of ColBERT (replaces searcher.search_all of the ColBERT documentation).
    Returns, for each query number, the list of (document number, score), sorted by decreasing score.
    """
    ranking = {}
    for query_number, candidates in qid_to_pids.items():
        candidate_embeddings = []
        for document_number in candidates:
            candidate_embeddings.append(document_embeddings[document_number])
        scores = model.similarity([query_embeddings[query_number]], candidate_embeddings)[0]

        scored_documents = []
        for document_number, score in zip(candidates, scores):
            scored_documents.append((document_number, float(score)))
        scored_documents.sort(key=lambda pair: pair[1], reverse=True)
        ranking[query_number] = scored_documents

    return ranking

def ranking_to_results(ranking, query_ids: list[str], document_ids: list[str], corpus: dict, qrels: dict) -> dict:
    """Convert the ranking of ColBERT into the results format of search_v2: one DataFrame per query,
    with the columns id, score, title and relevant, sorted by decreasing score.
    """
    results = {}
    for query_number, scored_documents in ranking.items():
        query_id = query_ids[query_number]

        ids = []
        scores = []
        titles = []
        relevants = []
        
        for document_number, score in scored_documents:
            document_id = document_ids[document_number]
            ids.append(document_id)
            scores.append(score)
            titles.append(corpus[document_id]["title"])
            relevants.append(qrels[query_id][document_id])

        results[query_id] = pd.DataFrame(
            {"id": ids, "score": scores, "title": titles, "relevant": relevants}
        )

    return results

if __name__=='__main__':

    corpus, queries_dataset, qrels = load_dataset()

    document_ids = list(corpus.keys()) 
    document_titles = []
    for document_id in document_ids:
        document_titles.append(corpus[document_id]["title"])

    query_ids = list(qrels.keys())
    query_titles = []
    for query_id in query_ids:
        query_titles.append(queries_dataset[query_id]["text"])

    document_number = {}
    for number, document_id in enumerate(document_ids):
        document_number[document_id] = number

    candidates_of_query = {}
    for query_number, query_id in enumerate(query_ids):
        candidates = []
        for document_id in qrels[query_id]:
            candidates.append(document_number[document_id])
        candidates_of_query[query_number] = candidates

# From ColBERT Website (adapted to sentence-transformers: the index is replaced by the embeddings of the titles)
    model = MultiVectorEncoder("colbert-ir/colbertv2.0")
    document_embeddings = model.encode_document(document_titles, batch_size=64, show_progress_bar=True)

    # ===== 2. Search (ColBERT documentation, adapted: we score the candidates of each query) =====
    query_embeddings = model.encode_query(query_titles, batch_size=64, show_progress_bar=True)
    ranking = search_all(model, query_embeddings, document_embeddings, candidates_of_query)

    results = ranking_to_results(ranking, query_ids, document_ids, corpus, qrels)

    print("===== Results ColBERT =====")
    compute_metrics(results)
    print("")
    print("===== Results ColBERT (hidden relevant documents only) =====")
    compute_metrics(hidden_positives_results(results, queries_dataset))

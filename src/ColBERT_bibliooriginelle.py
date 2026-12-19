from colbert.infra import Run, RunConfig, ColBERTConfig
from colbert import Indexer
from colbert.data import Queries
from colbert.infra import Run, RunConfig, ColBERTConfig
from colbert import Searcher

from src.loader import load_dataset
from src.metrics import compute_metrics, hidden_positives_results
import pandas as pd

def write_tsv(path: str, texts: list[str]):
    """Write a TSV file in the format of ColBERT: one line "number<TAB>text" per document, the number being 0, 1 etc"""
    with open(path, "w", encoding="utf-8") as f:
        for number, text in enumerate(texts):
            clean_text = " ".join(text.split()) 
            f.write(f"{number}\t{clean_text}\n")

def ranking_to_results(ranking, query_ids: list[str], document_ids: list[str], corpus: dict, qrels: dict) -> dict:
    """Convert the ranking of ColBERT into the results format of search_v2: one DataFrame per query,
    with the columns id, score, title and relevant, sorted by decreasing score.
    """
    results = {}
    for query_number, scored_documents in ranking.todict().items():
        query_id = query_ids[query_number]

        ids = []
        scores = []
        titles = []
        relevants = []
        
        for document_number, rank, score in scored_documents:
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
    write_tsv(".cache/collection.tsv", document_titles)

    query_ids = list(qrels.keys())
    query_titles = []
    for query_id in query_ids:
        query_titles.append(queries_dataset[query_id]["text"])
    write_tsv(".cache/queries.tsv", query_titles)

    document_number = {}
    for number, document_id in enumerate(document_ids):
        document_number[document_id] = number

    candidates_of_query = {}
    for query_number, query_id in enumerate(query_ids):
        candidates = []
        for document_id in qrels[query_id]:
            candidates.append(document_number[document_id])
        candidates_of_query[query_number] = candidates

# From ColBERT Website 
    with Run().context(RunConfig(nranks=1, experiment="documents-sci")):
        config = ColBERTConfig(
            nbits=2,
            root=".cache/experiments",
        )
        indexer = Indexer(checkpoint="colbert-ir/colbertv2.0", config=config)
        indexer.index(name="documents-sci.nbits=2", collection=".cache/collection.tsv", overwrite="reuse")

    # ===== 2. Search the index (ColBERT documentation) =====
    with Run().context(RunConfig(nranks=1, experiment="documents-sci")):
        config = ColBERTConfig(
            root=".cache/experiments",
        )
        searcher = Searcher(index="documents-sci.nbits=2", config=config)
        queries = Queries(".cache/queries.tsv")
        ranking = searcher.search_all(queries, k=100, qid_to_pids=candidates_of_query)
        ranking.save("documents-sci.nbits=2.ranking.tsv")

    results = ranking_to_results(ranking, query_ids, document_ids, corpus, qrels)

    print("===== Results ColBERT =====")
    compute_metrics(results)
    print("")
    print("===== Results ColBERT (hidden relevant documents only) =====")
    compute_metrics(hidden_positives_results(results, queries_dataset))
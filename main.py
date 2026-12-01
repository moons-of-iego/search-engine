from src.loader import load_dataset
from src.encoder import encode_matrix, encode_matrix_tfidf, encode_dense_matrix
from src.engine import search_engine, search_engine_transformer

query = (
    "DC and RF breakdown voltage characteristics of SiGe HBTs for WiFi PA applications"
)


def search_engine_v1(query: str):
    corpus, _, _ = load_dataset()
    X_corpus, vectorizer, doc_ids = encode_matrix_tfidf(corpus)
    result = search_engine(corpus, X_corpus, vectorizer, doc_ids, query=query)
    print(result.to_string(index=False))


def search_engine_v2(query: str):
    corpus, _, _ = load_dataset()
    X_corpus, model, doc_ids, doc_titles = encode_dense_matrix(corpus)
    result = search_engine_transformer(model, query, X_corpus, doc_ids, doc_titles)
    print(result.to_string(index=False))


if __name__ == "__main__":
    corpus, _, _ = load_dataset()
    # X_corpus, doc_ids = encode_dense_matrix(corpus)
    search_engine_v2(query=query)

    search_engine_v1(query=query)

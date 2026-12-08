"""GraphSAGE entraîné sur les citations du corpus (sans utiliser les qrels)."""

import numpy as np
import torch
from src.encoder import encode_dense_matrix
import torch.nn.functional as F
from torch import nn


def build_edges(corpus: dict, doc_ids: list[str]) -> torch.Tensor:
    """Arêtes de citation non orientées, uniquement entre documents du corpus."""
    idx = {d: i for i, d in enumerate(doc_ids)}
    edges = set()
    for d in doc_ids:
        meta = corpus[d].get("metadata", {})
        for other in (meta.get("references") or []) + (meta.get("cited_by") or []):
            j = idx.get(other)
            if j is not None and j != idx[d]:
                edges.add((min(idx[d], j), max(idx[d], j)))
    return torch.tensor(sorted(edges), dtype=torch.long).reshape(-1, 2).T


def mean_adjacency(edges: torch.Tensor, n: int) -> torch.Tensor:
    """Matrice creuse qui moyenne les features des voisins."""
    both = torch.cat([edges, edges.flip(0)], dim=1)
    deg = torch.bincount(both[0], minlength=n).clamp(min=1).float()
    return torch.sparse_coo_tensor(both, 1.0 / deg[both[0]], (n, n)).coalesce()


class SAGE(nn.Module):
    def __init__(self, dim: int, hidden: int = 256):
        super().__init__()
        self.self1 = nn.Linear(dim, hidden)
        self.neigh1 = nn.Linear(dim, hidden, bias=False)
        self.out = nn.Linear(hidden, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, adj=None):
        h = self.self1(x)
        if adj is not None:
            h = h + self.neigh1(torch.sparse.mm(adj, x))
        return F.normalize(x + self.out(F.relu(h)), dim=1)


class GNNQueryEncoder:
    """Même interface .encode() que SentenceTransformer."""

    def __init__(self, text_model, gnn):
        self.text_model, self.gnn = text_model, gnn

    def similarity(self, a, b):
        return self.text_model.similarity(a, b)

    def encode(
        self, sentences, convert_to_numpy=True, convert_to_tensor=False, **kwargs
    ):
        single = isinstance(sentences, str)
        x = self.text_model.encode(
            [sentences] if single else sentences,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        with torch.no_grad():
            z = self.gnn(torch.from_numpy(x).float())
        if single:
            z = z[0]
        return z if convert_to_tensor else z.numpy()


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

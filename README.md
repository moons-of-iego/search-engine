# Moteur de recherche dans la littérature scientifique

> **MOD 7.2 : Introduction à la science des données** (BE séances 4, 5 et 6)  
> **Groupe**: Raphaël Davin, Maxence Dordenart, Mathis Frinzi

---

## Présentation du sujet

Ce projet consiste à concevoir un **moteur de recherche sémantique** appliqué à un corpus de plus de 25 000 publications scientifiques.

Étant donnée une publication requête $q$, l'algorithme doit attribuer un score d'appariement $S(q, c)$ à un ensemble d'articles candidats $C$ composé de :

- **5 articles cités** par la publication requête (exemples positifs $C^+$) ;
- **~25 articles aléatoires** issus du corpus (exemples négatifs $C^-$).

L'objectif est de faire remonter préférentiellement les 5 citations pertinentes en tête de classement, en explorant progressivement plusieurs familles de représentations (**approches creuses**, **représentations denses** et **information de structure** via le graphe de citations).

---

## Prérequis et installation

Ce projet utilise [**uv**](https://docs.astral.sh/uv/) comme gestionnaire d'environnement et de dépendances Python (Python `3.13` spécifié dans `.python-version`).

### 1. Cloner le dépôt et installer les dépendances

```bash
git clone https://github.com/moons-of-iego/search-engine.git

# Crée automatiquement l'environnement .venv et installe les dépendances verrouillées
uv sync
```

### 2. Préparer les données

Assurez-vous que les fichiers de données (`corpus.jsonl`, `queries.jsonl`, `valid.tsv`) sont extraits dans le dossier `dataset/` à la racine du projet :

```bash
unzip dataset.zip -d dataset
```

---

## Utilisation (branche main)

Les scripts et modules peuvent être exécutés directement dans l'environnement géré par `uv` (sans activation manuelle du `.venv`) :

```bash
# Lancer le point d'entrée principal
uv run -m main

# Exécuter un module spécifique de src/
uv run -m src.<nom_module>
```

> Au premier lancement, `src/loader.py` sérialise automatiquement les fichiers bruts en format binaire (`.pkl`) dans `.cache/` afin d'accélérer les exécutions suivantes. Ce premier run peut donc être plus long que les autres, ce qui est normal.

### Description des fonctions

L'intégralité des moteurs développés peuvent être testés via deux fonctions de recherche contenues dans `main.py`.

- `search_v1` permet de lancer une recherche sur une requête passée en argument et écrite manuellement. Cela permet de tester rapidement les résultats fournis par le moteur. La recherche sera effectuée sur l'intégralité des documents du corpus.
- `search_v2` permet de lancer plusieurs recherches sur les requêtes contenues dans le fichier `valid.tsv` du dataset. La fonction peut être utilisée de deux façons:
  - un mode "affichage": celui-ci permet d'effectuer la recherche sur un échantillon aléatoire de requêtes et d'afficher les documents classés dans l'ordre de score décroissant calculé par le modèle. C'est utile pour obtenir des exemples concrets des performances du moteur de recherche.
  - un mode "résultats": celui-ci permet d'effectuer "silencieusement" la recherche sur l'intégralité du dataset de requêtes. C'est utile pour calculer les métriques sur l'intégralité du dataset afin de connaître les performances du moteur.

### Modèles et paramètres disponibles

Le tableau ci-dessous recense les modèles disponibles et les fonctions associées à passer dans les paramètres `encode_fn` et `search_fn` des fonctions de recherche (notamment `search_v2`).

> **Attention :** les combinaisons incohérentes (par exemple, un encodage creux associé au moteur `search_engine_transformer`, ou inversement) ne lèvent pas d'erreur explicite : il appartient à l'utilisateur de vérifier la compatibilité entre `encode_fn` et `search_fn`. C'est un axe d'amélioration identifié pour le code.

| Modèle / Approche             | Type              | `encode_fn`           | `search_fn`                 | Paramètres spécifiques (`**encoder_kwargs`)                                                          |
| :---------------------------- | :---------------- | :-------------------- | :-------------------------- | :--------------------------------------------------------------------------------------------------- |
| **Bag of Words (BoW)**        | Creux (_sparse_)  | `encode_matrix`       | `search_engine_sparse`      | —                                                                                                    |
| **TF-IDF**                    | Creux (_sparse_)  | `encode_matrix_tfidf` | `search_engine_sparse`      | —                                                                                                    |
| **Sentence-Transformers**     | Dense             | `encode_dense_matrix` | `search_engine_transformer` | `model_name: str` (ex. `"sentence-transformers/all-MiniLM-L6-v2"`, `"BAAI/bge-base-en-v1.5"`), autre |
| **GNN (Graphe de citations)** | Dense / Structure | `encode_gnn`          | `search_engine_transformer` | `model_name: str` (ex. `"sentence-transformers/all-MiniLM-L6-v2"`, `"BAAI/bge-base-en-v1.5"`), autre |

#### Paramètres communs à tous les modèles (`search_v2`)

| Paramètre    | Type          | Défaut  | Description                                                                                                                                               |
| :----------- | :------------ | :-----: | :-------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `add_text`   | `bool`        | `False` | Périmètre encodé : `False` pour n'utiliser que les **titres**, `True` pour inclure les **titres + résumés (_abstracts_)**.                                |
| `nb_queries` | `int \| None` |   `5`   | Si entier `k`, tire `k` requêtes aléatoires et affiche les résultats dans le terminal. Si `None`, évalue silencieusement l'ensemble du jeu de validation. |
| `seed`       | `int \| None` | `None`  | Graine aléatoire permettant de reproduire exactement le même tirage de `nb_queries` requêtes d'un modèle à l'autre (`None` = tirage aléatoire).           |

> Pour plus de détails sur ces paramètres, voir le commentaire des fonctions directement dans le code.

#### Exemples d'appels

Afin d'utiliser l'une ou l'autre des fonctions avec un moteur particulier, il faut modifier le fichier `main.py`. Ci-dessous, des exemples d'utilisation:

```python
# Utilisation de `search_v1` avec une requête fournie manuellement
query = "Sensor fusion for semantic segmentation of urban scenes"
search_v1(
        encode_fn=encode_gnn,
        search_fn=search_engine_transformer,
        query=query,
        add_text=True,
        model_name="BAAI/bge-base-en-v1.5",
    )

# Utilisation de `search_v2` en mode affichage et en encodant uniquement les titres
search_v2(
    encode_fn=encode_gnn,
    search_fn=search_engine_transformer,
    nb_queries=5, # affiche 5 requêtes aléatoires
    seed=42,
    add_text=False,
    model_name="BAAI/bge-base-en-v1.5",
)

# Utilisation de `search_v2` en mode résultats en encodant les titres et les résumés et calcul des métriques de performance du modèle
results = search_v2(
    encode_fn=encode_gnn,
    search_fn=search_engine_transformer,
    nb_queries=None, # utilise l'intégralité des requêtes du dataset
    add_text=True,
    model_name="BAAI/bge-base-en-v1.5",
)
compute_metrics(results)
```

## Détail du code développé

### Chargement des données

Le chargement est réalisé par la fonction `load_dataset` du module `src.loader`. Celui-ci crée un cache (format `pickle`) et appelle le cache s'il existe dans toutes les utilisations ultérieures de la fonction de chargement.

### Analyse des données

L'analyse est réalisée par le module `src.analyser`. L'analyse se limite strictement à la sous-partie "_2. Exploration des données et premier encodage_" des consignes du BE.

### Encodage

Tous les encodages développés sont dans le module `src.encoder`

#### Encodages par matrice creuse

- `encode_matrix` réalise le premier encodage décrit dans les consignes de BE: une matrice creuse Termes x Documents où chaque cellule est la fréquence d'apparition du mot brut dans le texte. Dans les résultats ci-dessous, le corpus est limité aux titres des articles.

  ![Mots les plus fréquents dans le corpus (premier encodage)](results/words_frequency_raw.png)

  > On observe que le top est dominé par des mots-outils qui n'apportent pas d'information et ne sont pas discriminants entre documents. L'utilisation des mots bruts fait que "_network_" et "_networks_" sont tous deux présents, mais que le modèle n'est pas capable de saisir leur proximité.

---

- `encode_matrix_tfidf` réalise un approfondissement de ce premier encodage. Elle réalise plusieurs étapes de tokenization (via la fonction `tokenizer`): découpage du texte en tokens selon le même pattern que celui utilisé nativement par `scikit-learn`, filtrage des mots-outils et stemming par l'algorithme SnowBall. Elle encode une matrice creuse Termes x Documents où chaque cellule est le score TFxIDF d'une unité sémantique du corpus (on ne parle plus forcément de mots ici, puisque le stemming peut créer des mots qui n'existent pas dans le dictionnaire).

  ![Mots les plus fréquents dans le corpus (encodage TFxIDF)](results/words_frequency_tfidf.png)

  > On observe que les mots les plus fréquents apportent beaucoup plus d'information que les mots-outils, et que le stemming a produit certaines expressions qui ont un fort sens sémantique mais n'existent pas dans le dictionnaire, comme "_analysi_".

#### Encodages par matrice dense

- `encode_dense_matrix` réalise un encodage par Transformer en utilisant la librairie `sentence-transformers` et le modèle `all-MiniLM-L6-v2` (par défaut). Ce type d'encodage permet d'établir des connexions entre les différents mots du corpus en exploitant le mécanisme de "self-attention". Ce n'est pas seulement le mot qui est considéré mais plutôt son sens sémantique: par conséquent, cette solution permet d'aller au-delà de la limite des synonymes.

#### Encodages par GNN

- `encode_gnn` enrichit l'encodage dense du Transformer en exploitant le graphe des citations du corpus. Il utilise une architecture GraphSAGE qui agrège l'embedding initial de chaque article avec la moyenne des embeddings de ses voisins via une matrice d'adjacence normalisée (le voisinage étant défini par les citations). Ce graphe est entraîné de façon auto-supervisée sur les liens de citations en utilisant les titres des articles comme requêtes.

### Détail sur le GNN

Hormis l'encodage dans le module dédié, toutes les méthodes liées au GNN sont développées dans le module `src.gnn`.

Ce module dispose de fonctions permettant la construction du graphe d'adjacences des citations entre articles du corpus (`build_edges`) et permettant le calcul de la moyenne des embeddings voisins pour chaque article (`mean_adjacency`).

Le module dispose également de la classe `SAGE` construisant le réseau de neurones.
Enfin, la classe `GNNQueryEncoder` formate correctement les sorties de l'encodeur GNN pour que celles-ci puissent directement être intégrées au reste du pipeline sans devoir réaliser d'autres adaptations.

### Moteur de recherche

Tous les moteurs développés le sont dans le module `src.engine`.

Ces moteurs ont un format d'entrée et de sortie standardisé pour pouvoir être interchangés dans des fonctions de plus haut niveau les appelant pour calculer leur performance.
Ils ont la même structure: ils réalisent l'encodage de la requête d'entrée dans le même espace que le corpus d'entrée, puis calculent le score de similarité entre la requête et tous les documents du corpus. Ils renvoient un tableau classant les id, titres et scores selon les scores décroissants.

### Calcul de performance

Les métriques de performance sont développées dans le module `src.metrics`.

La performance est mesurée par 4 métriques: la précision, le rappel, la F-mesure et l'AUC. Une fonction permet aussi de tracer la courbe ROC moyenne sur toutes les requêtes, chacune calculée sur son mini-corpus.

## Résultats

### Approche par matrice creuse vs matrice dense (titres seuls)

Dans cette section, seuls les titres des articles sont utilisés pour construire l'embedding du corpus.

| Métrique        | Approche Creuse (`TFxIDF`) | Approche Dense (`all-MiniLM-L6-v2`) | Gain relatif (`MiniLM` vs `TFxIDF`) |
| :-------------- | :------------------------: | :---------------------------------: | :---------------------------------: |
| **Precision@5** |          `0.5300`          |            **`0.8097`**             |         +52.8 % (`+0.2797`)         |
| **Recall@5**    |          `0.5376`          |            **`0.8217`**             |         +52.8 % (`+0.2841`)         |
| **F1@5**        |          `0.5332`          |            **`0.8147`**             |         +52.8 % (`+0.2815`)         |
| **ROC AUC**     |          `0.7462`          |            **`0.9595`**             |         +28.6 % (`+0.2133`)         |

|                                                  |                                                      |
| :----------------------------------------------- | :--------------------------------------------------- |
| ![Courbe ROC TFxIDF](results/ROC_AUC_sparse.png) | ![Courbe ROC Transformer](results/ROC_AUC_dense.png) |
| Courbe ROC — moteur TFxIDF                       | Courbe ROC — moteur Transformer                      |

On observe une nette amélioration des résultats avec le moteur basé sur matrice dense : la F-mesure progresse de **52,8 %** (`0.5332` à `0.8147`), et la courbe ROC s'approche beaucoup plus du cas idéal (`AUC = 0.9595` contre `0.7462`) en convergeant rapidement vers son plafond.

### Approche par matrice creuse vs matrice dense (titres + résumés)

Dans cette section, on concatène les résumés aux articles pour construire l'embedding du corpus.

| Métrique        | Approche Creuse (`TFxIDF`) | Évolution `TFxIDF` (vs titres seuls) | Approche Dense (`all-MiniLM-L6-v2`) | Évolution `MiniLM` (vs titres seuls) |
| :-------------- | :------------------------: | :----------------------------------: | :---------------------------------: | :----------------------------------: |
| **Precision@5** |          `0.6323`          |         +19.3 % (`+0.1023`)          |            **`0.8043`**             |          -0.7 % (`-0.0054`)          |
| **Recall@5**    |          `0.6419`          |         +19.4 % (`+0.1043`)          |            **`0.8166`**             |          -0.6 % (`-0.0051`)          |
| **F1@5**        |          `0.6363`          |         +19.3 % (`+0.1031`)          |            **`0.8093`**             |          -0.7 % (`-0.0054`)          |
| **ROC AUC**     |          `0.8210`          |         +10.0 % (`+0.0748`)          |            **`0.9556`**             |          -0.4 % (`-0.0039`)          |

|                                                            |                                                                |
| :--------------------------------------------------------- | :------------------------------------------------------------- |
| ![Courbe ROC TFxIDF](results/ROC_AUC_sparse_abstracts.png) | ![Courbe ROC Transformer](results/ROC_AUC_dense_abstracts.png) |
| Courbe ROC — moteur TFxIDF                                 | Courbe ROC — moteur Transformer                                |

L'ajout des résumés fournit des résultats contrastés selon l'approche utilisée. Pour l'approche creuse par TFxIDF, les résultats sont nettement meilleurs: toutes les métriques sont améliorées de 20%. Cela s'explique par le fait que l'embedding dispose de plus de mots permettant de discriminer un article plutôt qu'un autre, puisqu'ajouter des mots ajoute directement des dimensions dans l'embedding.
Cependant pour l'approche dense par Transformer l'ajout des résumés diminue les métriques de 0,7%. En effet, le modèle all-MiniLM-L6-v2 condense tout le texte dans 384 dimensions et ne regarde que les 256 tokens, donc l'ajout de plus de mots n'ajoutera pas plus de dimensions en sortie. ([documentation ici](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)) À l'inverse, l'ajout de plus de mots va diluer le contenu sémantique du titre, ce qui peut expliquer la diminution des performances.

---

### Approche par matrice dense avec un nouveau modèle

L'ajout des résumés réduisant légèrement les performances pour le modèle all-MiniLM-L6-v2, un autre modèle plus adapté est testé. Celui-ci est le modèle **`BAAI/bge-base-en-v1.5`**.
Ce modèle a été choisi pour les raisons suivantes: ([documentation ici](https://huggingface.co/BAAI/bge-base-en-v1.5))

- **Fenêtre de contexte doublée (`512` tokens contre `256`)** : Là où le modèle précédent ne regardait que les 256 tokens, celui-ci en regarde le double.
- **Capacité de représentation accrue (`768` dimensions contre `384`)**: Le modèle utilise plus de dimensions, donc il "retient" plus d'informations que le modèle précédent.

Avec ces spécifications, il est attendu que l'ajout des résumés soit exploité à son plein potentiel et que les métriques soient améliorées par rapport au modèle précédent.

| Modèle                      | Périmètre encodé | Precision@5  |   Recall@5   |     F1@5     |   ROC AUC    |
| :-------------------------- | :--------------- | :----------: | :----------: | :----------: | :----------: |
| **`all-MiniLM-L6-v2`**      | Titres seuls     |   `0.8097`   |   `0.8217`   |   `0.8147`   |   `0.9595`   |
| **`all-MiniLM-L6-v2`**      | Titres + Résumés |   `0.8043`   |   `0.8166`   |   `0.8093`   |   `0.9556`   |
| **`BAAI/bge-base-en-v1.5`** | Titres seuls     |   `0.8171`   |   `0.8296`   |   `0.8223`   | **`0.9634`** |
| **`BAAI/bge-base-en-v1.5`** | Titres + Résumés | **`0.8211`** | **`0.8332`** | **`0.8261`** |   `0.9604`   |

On constate bien une amélioration des métriques grâce au modèle `BAAI/bge-base-en-v1.5`. La précision, le rappel et le F1-Score sont légèrement améliorés. L'AUC est globalement identique. Elle apparaît légèrement diminuée, mais ce n'est pas significatif puisque c'est noyé dans l'incertitude de l'AUC (qui est calculée comme une moyenne de l'AUC sur chacune des requêtes, qui varie entre les requêtes les plus faciles où le modèle trouve les 5 positifs et les requêtes plus difficiles pour lesquelles ce n'est pas le cas).

### Approche par GNN

Afin de tester une autre méthode combinant la représentation dense et l'information de structure du corpus, plus précisément les citations entre articles, un moteur basé sur un GNN a été développé.
Les résultats suivants présentent les résultats du GNN utilisant comme base la représentation dense par Transformer avec le modèle `BAAI/bge-base-en-v1.5`.

| Métrique        | GNN (titres seuls) | Évolution GNN (vs `BGE` titres seuls) | GNN (titres + résumés) | Évolution GNN (vs `BGE` titres + résumés) |
| :-------------- | :----------------: | :-----------------------------------: | :--------------------: | :---------------------------------------: |
| **Precision@5** |      `0.8054`      |          -1.4 % (`-0.0117`)           |        `0.8111`        |            -1.2 % (`-0.0100`)             |
| **Recall@5**    |      `0.8174`      |          -1.5 % (`-0.0122`)           |        `0.8235`        |            -1.2 % (`-0.0097`)             |
| **F1@5**        |      `0.8104`      |          -1.4 % (`-0.0119`)           |        `0.8162`        |            -1.2 % (`-0.0099`)             |
| **ROC AUC**     |    **`0.9639`**    |          +0.1 % (`+0.0005`)           |        `0.9636`        |            +0.3 % (`+0.0032`)             |

Le GNN n'améliore pas les métriques obtenues avec la solution par représentation dense. Seule la ROC AUC est très légèrement améliorée, ce qui n'est pas forcément significatif à cause de la variance sur cette métrique. On peut cependant se demander pourquoi cette évolution différente entre les métriques:

La précision et le rappel (et donc le F1-Score) se concentrent sur le top 5 des articles remontés par le moteur: plus le top 5 contient de vrais positifs, plus ces métriques s'améliorent. Dans le cas présent, cela veut dire qu'en moyenne sur les 700 requêtes, le GNN a plus de faux positifs et manque des vrais positifs dans son top 5.
La courbe ROC se base sur l'intégralité du "mini-corpus" sur lequel le modèle fait sa décision (en moyenne 30 articles). Si elle est améliorée, cela signifie que les vrais positifs manqués dans le top 5 (les faux négatifs) sont classés plus haut par le GNN que par le Transformer. Concrètement, si le Transformer "rate" un vrai positif, il pourra le classer très bas (par exemple en 20e position). Quand le GNN se trompe, il classe en général mieux (par exemple 7e).

### Conclusion

Ce projet met en évidence l'impact décisif du choix de représentation sur la qualité d'un moteur de recherche scientifique :

- **Le passage d'une approche creuse à une approche dense** constitue le gain majeur du projet (`F1@5` passant de `0.5332` avec TF-IDF à `0.8147` avec `all-MiniLM-L6-v2` sur titres seuls, soit `+52,8 %`).
- **L'ajout des résumés** profite fortement au modèle creux (`+19,3 %` sur le `F1@5`), mais ne bénéficie à l'approche dense qu'à condition d'utiliser un encodeur doté d'une fenêtre de contexte et d'une dimension suffisantes (`BAAI/bge-base-en-v1.5`, qui atteint notre meilleur compromis global avec **`F1@5 = 0.8261`** et **`Precision@5 = 0.8211`**).
- **L'intégration du graphe de citations via un GNN (GraphSAGE)** n'améliore pas le classement sur le top 5 par rapport à `BAAI/bge-base-en-v1.5` seul, mais offre la meilleure **`ROC AUC` globale (`0.9639`)**, indiquant un meilleur repêchage des articles pertinents manqués hors du top 5.

Pour aller plus loin, plusieurs pistes restent ouvertes et n'ont pas été explorées faute de temps: l'indexation des embeddings denses via un _vector store_ (type **FAISS**) pour passer à l'échelle sur l'ensemble du corpus, la combinaison hybride des scores creux et denses (_reranking_), ou un réglage plus fin des hyperparamètres et de la fonction de perte du GNN.

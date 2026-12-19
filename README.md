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

Le travail a été réparti de la façon suivante :

- **Maxence** : chargement et analyse des données, encodages creux et denses, moteurs de recherche, métriques et fonctions d'évaluation, ajout des résumés et du modèle `BAAI/bge-base-en-v1.5` ;
- **Mathis** : parties 1 à 5 du sujet dans un notebook, puis le GNN (GraphSAGE) ;
- **Raphaël** : analyse exploratoire et construction du graphe de citations (partie 7), enrichissement par les voisins (partie 8), mesure sur les cités cachés et test de ColBERT.

---

<details>
<summary><b>Guide d'installation et d'utilisation</b> (cliquer pour déplier)</summary>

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
- `search_v3` est identique à `search_v2`, mais transmet au moteur la requête complète (titre et métadonnées) et non son seul titre. Elle est utilisée par le moteur enrichi par les voisins, qui a besoin des références de la requête.

### Modèles et paramètres disponibles

Le tableau ci-dessous recense les modèles disponibles et les fonctions associées à passer dans les paramètres `encode_fn` et `search_fn` des fonctions de recherche (notamment `search_v2`).

> **Attention :** les combinaisons incohérentes (par exemple, un encodage creux associé au moteur `search_engine_transformer`, ou inversement) ne lèvent pas d'erreur explicite : il appartient à l'utilisateur de vérifier la compatibilité entre `encode_fn` et `search_fn`. C'est un axe d'amélioration identifié pour le code.

| Modèle / Approche             | Type              | `encode_fn`           | `search_fn`                 | Paramètres spécifiques (`**encoder_kwargs`)                                                          |
| :---------------------------- | :---------------- | :-------------------- | :-------------------------- | :--------------------------------------------------------------------------------------------------- |
| **Bag of Words (BoW)**        | Creux (_sparse_)  | `encode_matrix`       | `search_engine_sparse`      | —                                                                                                    |
| **TF-IDF**                    | Creux (_sparse_)  | `encode_matrix_tfidf` | `search_engine_sparse`      | —                                                                                                    |
| **Sentence-Transformers**     | Dense             | `encode_dense_matrix` | `search_engine_transformer` | `model_name: str` (ex. `"sentence-transformers/all-MiniLM-L6-v2"`, `"BAAI/bge-base-en-v1.5"`), autre |
| **Transformer enrichi par les voisins** (avec `search_v3`) | Dense / Structure | `encode_dense_matrix_enriched` | `search_engine_transformer_enriched` | `model_name: str`, `alpha: float` (poids de l'embedding propre, `0.5` par défaut) |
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

### Autres modules exécutables

```bash
uv run -m src.graph          # statistiques et centralités du graphe de citations (partie 7)
uv run -m src.analyser       # analyse des données et analyse exploratoire du graphe (figures)
uv run -m src.ColBERT_true   # moteur ColBERT
```

</details>

## Détail du code développé

### Chargement des données

Le chargement est réalisé par la fonction `load_dataset` du module `src.loader`. Celui-ci crée un cache (format `pickle`) et appelle le cache s'il existe dans toutes les utilisations ultérieures de la fonction de chargement.

### Analyse des données

L'analyse est réalisée par le module `src.analyser`. L'analyse se limite strictement à la sous-partie "_2. Exploration des données et premier encodage_" des consignes du BE.

Ce module est complété par une analyse exploratoire du graphe de citations (`get_candidates_infos`, `print_graph_signals`, `plot_genealogy_tree`, `plot_who_cites_whom`, etc.), dont les résultats sont présentés plus bas.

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

#### Encodage enrichi par les voisins

- `encode_dense_matrix_enriched` part de l'encodage dense (`all-MiniLM-L6-v2`, titres seuls) et remplace l'embedding $v$ de chaque article par un mélange avec la moyenne $\bar{v}$ des embeddings de ses voisins (références et citants présents dans le corpus) : $v' = \alpha \, v + (1 - \alpha) \, \bar{v}$, avec $\alpha = 0.5$, puis renormalisation. Le moteur `search_engine_transformer_enriched` applique le même mélange à la requête, à partir des références et citants fournis dans `queries.jsonl`. C'est l'équivalent d'une couche de GNN sans apprentissage. Il est évalué avec `search_v3`, qui transmet au moteur la requête complète pour qu'il puisse lire ses références.

#### Encodage multi-vecteurs ColBERT

- `src/ColBERT_true.py` encode chaque titre en une matrice (un vecteur par token) avec le modèle `colbert-ir/colbertv2.0` et la classe `MultiVectorEncoder` de `sentence-transformers`, puis classe les candidats selon le score MaxSim : pour chaque token de la requête, on retient la similarité avec le token le plus proche du document, puis on somme sur tous les tokens de la requête. Le code est adapté de celui de la documentation officielle de ColBERT (`src/ColBERT_bibliooriginelle.py`), dont la bibliothèque `colbert-ai` est incompatible avec Python `3.13`.

### Détail sur le GNN

Hormis l'encodage dans le module dédié, toutes les méthodes liées au GNN sont développées dans le module `src.gnn`.

Ce module dispose de fonctions permettant la construction du graphe d'adjacences des citations entre articles du corpus (`build_edges`) et permettant le calcul de la moyenne des embeddings voisins pour chaque article (`mean_adjacency`).

Le module dispose également de la classe `SAGE` construisant le réseau de neurones.
Enfin, la classe `GNNQueryEncoder` formate correctement les sorties de l'encodeur GNN pour que celles-ci puissent directement être intégrées au reste du pipeline sans devoir réaliser d'autres adaptations.

### Graphe de citations

Le module `src.graph` construit le graphe orienté des citations avec `networkx` (`build_graph`), à partir des références et des citants des articles et des requêtes : un arc `u → v` signifie « `u` cite `v` ». Les articles extérieurs au jeu de données (connus seulement par leur identifiant) reliés à un seul document sont retirés : ils ne relient rien entre eux, et les conserver alourdit fortement le graphe (~5 millions de liens). Le graphe est mis en cache (`load_graph`), puis décrit par sa taille, sa densité et ses degrés (`graph_stats`) et par trois mesures de centralité (`compute_centralities`) : le degré entrant, le PageRank et l'autorité HITS.

### Moteur de recherche

Tous les moteurs développés le sont dans le module `src.engine`.

Ces moteurs ont un format d'entrée et de sortie standardisé pour pouvoir être interchangés dans des fonctions de plus haut niveau les appelant pour calculer leur performance.
Ils ont la même structure: ils réalisent l'encodage de la requête d'entrée dans le même espace que le corpus d'entrée, puis calculent le score de similarité entre la requête et tous les documents du corpus. Ils renvoient un tableau classant les id, titres et scores selon les scores décroissants.

### Calcul de performance

Les métriques de performance sont développées dans le module `src.metrics`.

La performance est mesurée par 4 métriques: la précision, le rappel, la F-mesure et l'AUC. Une fonction permet aussi de tracer la courbe ROC moyenne sur toutes les requêtes, chacune calculée sur son mini-corpus.

La fonction `hidden_positives_results` permet de mesurer les performances sur les seuls **cités cachés**. En effet, chaque requête est livrée avec sa liste de références (`queries.jsonl`), qui contient déjà **65,5 %** des articles cités : un moteur qui exploite ces métadonnées peut donc retrouver une partie des réponses sans les « chercher ». La fonction retire de chaque mini-corpus les cités déjà présents dans cette liste et ne garde que les requêtes qui ont encore au moins un cité caché (1 190 cités cachés au total pour 700 requêtes).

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

### Analyse exploratoire du graphe de citations

Inspirée d'une vidéo de la chaîne Fouloscopie consacrée à la « science de la science », cette analyse cherche ce qui distingue, en dehors du texte, un article cité d'un article tiré au hasard. Pour chaque couple (requête, candidat) de `valid.tsv`, quatre indices sont calculés à partir des métadonnées.

| Indice                                                          |    Cités     | Non cités |
| :-------------------------------------------------------------- | :----------: | :-------: |
| Nombre de citations reçues (médiane)                            |    `340`     |   `15`    |
| Candidat publié après la requête                                |   `0.7 %`    | `34.5 %`  |
| Candidat cité par une référence de la requête (chemin à 2 sauts)\* | **`99.3 %`** |  `0.0 %`  |
| Candidat cité avec la requête par un même article (co-citation)\*  |   `25.4 %`   |  `0.1 %`  |

\* calculé sur les cités cachés, c'est-à-dire absents de la liste de références fournie avec la requête.

![Citations reçues et écart d'années entre requête et candidat](results/graph_signals.png)

> En vert les cités, en orange les non cités. Les cités sont nettement plus populaires : c'est l'« attachement préférentiel », un article déjà très cité ayant plus de chances de l'être à nouveau. Un article ne pouvant citer que le passé, un tiers des non cités sont postérieurs à la requête (à gauche du trait rouge) et peuvent être écartés sans perdre de vrai positif.

![Arbre généalogique de la requête « Massive MIMO Has Unlimited Capacity »](results/genealogy_tree.png)

> Surtout, la structure du graphe sépare presque parfaitement les deux classes. Sur cet exemple, la requête est en haut, ses références au milieu, et les candidats en bas : chaque cité caché (étoile) est cité par au moins une référence de la requête (trait vert), alors qu'aucun non cité (croix) ne l'est.

Enfin, en regroupant les articles en 8 thèmes (TFxIDF des titres, réduction par SVD puis k-means), seules **41,8 %** des citations restent dans le thème de la requête, et une citation hors thème ressemble deux fois moins à la requête (similarité moyenne `0.178` contre `0.334`). Ce sont précisément ces citations que les moteurs purement textuels manquent.

### Graphe de citations (partie 7)

| Indicateur                          |      Valeur       |
| :---------------------------------- | :---------------: |
| Nœuds                               |    `1 014 562`    |
| Arcs                                |    `3 292 127`    |
| Densité                             |   `3.2 × 10⁻⁶`    |
| Degré moyen (entrant = sortant)     |      `3.24`       |
| Variance du degré entrant / sortant | `8 095` / `6.26`  |

| Centralité      | Ce qu'elle mesure                                     | Articles en tête                                                                     |
| :-------------- | :---------------------------------------------------- | :----------------------------------------------------------------------------------- |
| Degré entrant   | le nombre de citations reçues                         | BLAST, LIBSVM, CLUSTAL W                                                             |
| PageRank        | être cité par des articles eux-mêmes centraux         | l'article de Hubel et Wiesel sur le cortex visuel du chat (1962), _Statistical learning theory_ |
| Autorité (HITS) | être cité par de bons « hubs », qui citent beaucoup d'autorités | AlexNet, VGG, ResNet                                                       |

Le graphe est extrêmement creux et très inégal : la variance du degré entrant écrase celle du degré sortant, car aucun article ne cite plus de 10 documents (les listes de références sont tronquées à 10 dans les données) alors que quelques articles sont cités des dizaines de milliers de fois. Les trois centralités font ressortir trois familles d'articles : des outils pour le degré entrant, les « ancêtres » de longues chaînes de citations pour le PageRank, et la communauté la plus dense du graphe (l'apprentissage profond) pour HITS. Le degré entrant et le PageRank classent les articles presque de la même façon (corrélation de Spearman de `0.97`), HITS beaucoup moins (`0.67`).

### Approche par enrichissement des voisins (partie 8)

Les résultats suivants comparent le moteur Transformer (`all-MiniLM-L6-v2`, titres seuls) et sa version enrichie par les voisins dans le graphe de citations.

| Métrique        | Transformer | Transformer enrichi |     Gain relatif     |
| :-------------- | :---------: | :-----------------: | :------------------: |
| **Precision@5** |  `0.8097`   |    **`0.9180`**     | +13.4 % (`+0.1083`)  |
| **Recall@5**    |  `0.8217`   |    **`0.9309`**     | +13.3 % (`+0.1092`)  |
| **F1@5**        |  `0.8147`   |    **`0.9233`**     | +13.3 % (`+0.1087`)  |
| **ROC AUC**     |  `0.9595`   |    **`0.9907`**     |  +3.3 % (`+0.0313`)  |

Ce gain doit cependant être interprété avec prudence : le moteur enrichi rapproche la requête de ses références, qui contiennent déjà 65,5 % des cités. La comparaison est donc refaite sur les seuls cités cachés.

| Métrique (cités cachés) | Transformer | Transformer enrichi |     Gain relatif     |
| :---------------------- | :---------: | :-----------------: | :------------------: |
| **Precision@5**         |  `0.3867`   |    **`0.4386`**     | +13.4 % (`+0.0519`)  |
| **Recall@5**            |  `0.8436`   |    **`0.9543`**     | +13.1 % (`+0.1107`)  |
| **F1@5**                |  `0.5103`   |    **`0.5780`**     | +13.3 % (`+0.0677`)  |
| **ROC AUC**             |  `0.9332`   |    **`0.9797`**     |  +5.0 % (`+0.0466`)  |

![Courbes ROC sur les cités cachés, avant et après enrichissement](results/ROC_AUC_hidden.png)

Le gain se maintient sur les cités cachés, et il est même plus fort sur l'AUC (`+0.0466` contre `+0.0313`) : le graphe aide surtout là où le texte peine. La bande de variabilité de la courbe ROC est aussi deux fois plus étroite (± `0.049` contre ± `0.112`), ce qui signifie que le moteur échoue beaucoup moins souvent sur une requête. La précision@5 reste faible en valeur absolue, mais elle est proche de son plafond (~`0.45`) : il ne reste que peu de cités cachés par requête, donc le top 5 contient forcément des non cités.

Ce résultat contraste avec celui du GNN, qui n'améliore pas le top 5. La différence tient à l'information utilisée : le GNN n'enrichit que les documents du corpus et encode la requête à partir de son seul texte, alors que l'enrichissement exploite aussi les références fournies avec la requête. Il répond donc à une tâche légèrement différente : **compléter une bibliographie partiellement connue**. Ce cadre est légitime si l'on considère qu'une publication requête est accompagnée d'une partie de sa bibliographie, mais pas pour un article dont on ne connaîtrait que le titre.

L'enrichissement par les voisins est ensuite refait avec le modèle `BAAI/bge-base-en-v1.5` (titres seuls, mêmes réglages : `alpha = 0.5`, graphe complet) qui était le meilleur encodeur dense avant enrichissement. Le gain se cumule, on atteint `F1@5 = 0.9309` et `ROC AUC = 0.9921`, contre `0.9233` et `0.9907` avec `all-MiniLM-L6-v2`. Le meilleur encodeur de texte reste donc le meilleur une fois le graphe ajouté : l'enrichissement et la qualité de l'embedding sont complémentaires. Les écarts restent cependant faibles en valeur absolue : on peut conclure que `bge-base-en-v1.5` est au moins aussi bon que `all-MiniLM-L6-v2` avec l'enrichissement, et légèrement meilleur sur toutes les métriques, sans que l'écart soit clairement significatif.

**Toutes les cités**

| Métrique        | MiniLM enrichi | BGE enrichi |    Gain relatif     |
| :-------------- | :------------: | :---------: | :-----------------: |
| **Precision@5** |    `0.9180`    | **`0.9254`** | +0.8 % (`+0.0074`) |
| **Recall@5**    |    `0.9309`    | **`0.9389`** | +0.9 % (`+0.0080`) |
| **F1@5**        |    `0.9233`    | **`0.9309`** | +0.8 % (`+0.0076`) |
| **ROC AUC**     |    `0.9907`    | **`0.9921`** | +0.1 % (`+0.0014`) |

**Cités cachés uniquement**

| Métrique (cités cachés) | MiniLM enrichi | BGE enrichi |    Gain relatif     |
| :---------------------- | :------------: | :---------: | :-----------------: |
| **Precision@5**         |    `0.4386`    | **`0.4437`** | +1.2 % (`+0.0051`) |
| **Recall@5**            |    `0.9543`    | **`0.9661`** | +1.2 % (`+0.0118`) |
| **F1@5**                |    `0.5780`    | **`0.5848`** | +1.2 % (`+0.0068`) |
| **ROC AUC**             |    `0.9797`    | **`0.9843`** | +0.5 % (`+0.0046`) |

### Approche multi-vecteurs : ColBERT

Pour explorer la piste d'une approche neuronale dédiée à la recherche d'information, le modèle ColBERTv2 (`colbert-ir/colbertv2.0`) a été testé sur les titres seuls. Contrairement aux modèles précédents, il ne résume pas un titre en un seul vecteur mais conserve un vecteur par token (« late interaction »).

| Métrique (cités cachés) | Transformer (`all-MiniLM-L6-v2`) | ColBERTv2 |    Écart relatif     |
| :---------------------- | :------------------------------: | :-------: | :------------------: |
| **Precision@5**         |           **`0.3867`**           | `0.2604`  | -32.7 % (`-0.1263`)  |
| **Recall@5**            |           **`0.8436`**           | `0.5691`  | -32.5 % (`-0.2745`)  |
| **F1@5**                |           **`0.5103`**           | `0.3435`  | -32.7 % (`-0.1668`)  |
| **ROC AUC**             |           **`0.9332`**           | `0.7604`  | -18.5 % (`-0.1728`)  |

ColBERT fait nettement moins bien que le Transformer. Deux raisons peuvent l'expliquer. D'abord les données d'entraînement : ColBERTv2 a été entraîné sur MS MARCO (des questions posées à un moteur de recherche web et des passages de pages web), alors que `all-MiniLM-L6-v2` a notamment été entraîné sur 52 millions de paires (titre d'un article, titre d'un article qu'il cite) issues de S2ORC ([documentation ici](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)), c'est-à-dire exactement notre tâche. Ensuite, le score MaxSim compare la requête et le document token par token : il favorise les documents qui reprennent les mots de la requête, alors que les cités cachés sont souvent ceux qui emploient d'autres mots, sur des titres très courts.

### Conclusion

Ce projet met en évidence l'impact décisif du choix de représentation sur la qualité d'un moteur de recherche scientifique :

- **Le passage d'une approche creuse à une approche dense** constitue le gain majeur du projet (`F1@5` passant de `0.5332` avec TF-IDF à `0.8147` avec `all-MiniLM-L6-v2` sur titres seuls, soit `+52,8 %`).
- **L'ajout des résumés** profite fortement au modèle creux (`+19,3 %` sur le `F1@5`), mais ne bénéficie à l'approche dense qu'à condition d'utiliser un encodeur doté d'une fenêtre de contexte et d'une dimension suffisantes (`BAAI/bge-base-en-v1.5`, qui atteint notre meilleur compromis global avec **`F1@5 = 0.8261`** et **`Precision@5 = 0.8211`**).
- **L'intégration du graphe de citations via un GNN (GraphSAGE)** n'améliore pas le classement sur le top 5 par rapport à `BAAI/bge-base-en-v1.5` seul, mais offre la meilleure **`ROC AUC` globale (`0.9639`)**, indiquant un meilleur repêchage des articles pertinents manqués hors du top 5.
- **L'analyse du graphe de citations** montre que la structure sépare presque parfaitement les cités des non cités (chemin à 2 sauts pour `99.3 %` des cités cachés contre `0.0 %` des non cités).
- **L'enrichissement par les voisins**, qui mélange l'embedding de chaque article et de la requête avec celui de ses références et citants, donne les meilleurs résultats du projet (**`F1@5 = 0.9233`**, **`ROC AUC = 0.9907`**), y compris sur les seuls cités cachés (`ROC AUC` passant de `0.9332` à `0.9797`). Il exploite cependant les références fournies avec la requête : il répond à la tâche de compléter une bibliographie partiellement connue.
- **ColBERTv2** fait nettement moins bien que `all-MiniLM-L6-v2` : un modèle plus élaboré n'est pas forcément meilleur, et les données d'entraînement comptent davantage que l'architecture.

Pour aller plus loin, plusieurs pistes restent ouvertes et n'ont pas été explorées faute de temps: l'indexation des embeddings denses via un _vector store_ (type **FAISS**) pour passer à l'échelle sur l'ensemble du corpus, la combinaison hybride des scores creux et denses (_reranking_), ou un réglage plus fin des hyperparamètres et de la fonction de perte du GNN. Côté graphe, on pourrait combiner la similarité textuelle et le nombre de chemins à 2 sauts, régler le coefficient $\alpha$ de l'enrichissement, ou tester SPECTER, entraîné sur des paires d'articles qui se citent.

---

## Utilisation de l'IA

Conformément à la charte de Centrale Lyon, nous précisons ici tous les usages de l'IA dans ce projet :
-- Dans le fichier src.loader, l'IA a été utilisée pour construire la fonction utilitaire de mise en cache du dataset afin de ne le télécharger qu'une seule fois.
-- L'IA a également été utilisée pour construire toutes fonctions de tracé de graphe (notamment dans le module src.analyser), le développement à la main de celles-ci n'apportant pas de grande valeur ajoutée. Le choix des courbes à tracer est bien issu d'une réflexion du groupe, et pas d'une décision de l'IA: celle-ci a uniquement été utilisée pour l'écriture.
-- L'IA a été utilisée pour standardiser les fonctions search_v1 et search_v2 du module main afin de pouvoir les utiliser avec n'importe quel couple encodeur / moteur. La logique "machine learning" de celles-ci n'a pas été modifiée, et avait déjà été développée à la main (voir l'historique de commits). L'apport de l'IA a été l'ajout des paramètres fonctionnels encode_fn et search_fn permettant cette standardisation. Les docstrings de ces fonctions sont donc également faites par IA, sur le modèle de la docstring écrite à la main pré-existante. Tous les autres docstrings de fonctions sont écrites à la main.
-- Enfin, l'IA a été utilisée pour construire les tableaux présents dans le README sur la base de captures d'écran du terminal contenant les métriques obtenues par les différents modèles développés.
-- L'IA a été utilisée pour la rédaction du code de la partie GNN, nous avons voulu vérifier rapidement son gain potentiel avant tout approfondissement

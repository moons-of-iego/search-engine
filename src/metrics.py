import pandas as pd
from sklearn.metrics import roc_auc_score, auc, roc_curve
import matplotlib.pyplot as plt
import numpy as np


def precision(result: pd.DataFrame, k: int = 5) -> float:
    """Computes precision metric for a particular query."""
    positives = result.iloc[:k]

    return float((positives["relevant"] == 1).mean())


def recall(result: pd.DataFrame, k: int = 5) -> float:
    """Computes recall metric for a particular query."""
    all_positives = (result["relevant"] == 1).sum()
    if all_positives == 0:
        return 0.0
    real_positives = (result.iloc[:k]["relevant"] == 1).sum()

    return float(real_positives / all_positives)


def f_score(result: pd.DataFrame, k: int = 5) -> float:
    """Computes the F-Score for a particular query."""
    p = precision(result, k)
    r = recall(result, k)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def compute_auc(result: pd.DataFrame) -> float:
    """Computes the ROC AUC score for a particular query"""
    return float(roc_auc_score(result["relevant"], result["score"]))


def compute_metrics(results: dict, to_plot: bool = False):
    precisions = []
    recalls = []
    f_scores = []
    auc_scores = []
    all_y_true = []
    all_y_scores = []

    for result in results.values():
        precisions.append(precision(result))
        recalls.append(recall(result))
        f_scores.append(f_score(result))
        auc_scores.append(compute_auc(result))

        all_y_true.append(result["relevant"].to_numpy())
        all_y_scores.append(result["score"].to_numpy())

    metrics = {
        "Precision": float(np.mean(precisions)),
        "Recall": float(np.mean(recalls)),
        "F1": float(np.mean(f_scores)),
        "AUC": float(np.nanmean(auc_scores)),
    }

    print("* Metrics:")
    print(pd.Series(metrics).to_string())
    if to_plot:
        plot_macro_roc_curve(all_y_true, all_y_scores)

    return metrics


def plot_macro_roc_curve(
    all_y_true: list[np.ndarray],
    all_y_scores: list[np.ndarray],
    save_path: str = "results/roc_curve_macro.png",
) -> None:
    """
    Trace la courbe ROC macro-moyenne et son écart-type sur l'ensemble des requêtes.
    Fait par Gemini Hydrogen. prompt : "écris moi le code python pour tracer la courbe ROC moyenne"

    """
    mean_fpr = np.linspace(0, 1, 100)
    tprs = []
    aucs = []

    for y_true, y_score in zip(all_y_true, all_y_scores):
        if len(np.unique(y_true)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true, y_score)
        interp_tpr = np.interp(mean_fpr, fpr, tpr)
        interp_tpr[0] = 0.0
        tprs.append(interp_tpr)
        aucs.append(auc(fpr, tpr))

    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    std_tpr = np.std(tprs, axis=0)
    mean_auc = np.mean(aucs)
    std_auc = np.std(aucs)

    plt.figure(figsize=(8, 6))
    plt.plot(
        mean_fpr,
        mean_tpr,
        color="#1f77b4",
        lw=2,
        label=f"ROC Macro-moyenne (AUC = {mean_auc:.3f} ± {std_auc:.3f})",
    )
    plt.fill_between(
        mean_fpr,
        np.maximum(mean_tpr - std_tpr, 0),
        np.minimum(mean_tpr + std_tpr, 1),
        color="#1f77b4",
        alpha=0.15,
        label="± 1 écart-type",
    )
    plt.plot(
        [0, 1],
        [0, 1],
        color="gray",
        linestyle="--",
        lw=1.2,
        label="Classifieur aléatoire (AUC = 0.500)",
    )

    plt.xlabel("Taux de Faux Positifs (FPR)")
    plt.ylabel("Taux de Vrais Positifs (TPR / Rappel)")
    plt.title(
        "Courbe ROC Macro-moyenne — (modèle all-MiniLM-L6-v2)",
        fontweight="bold",
    )
    plt.legend(loc="lower right")
    plt.grid(alpha=0.4)
    plt.tight_layout()
    # plt.savefig(save_path, dpi=150)
    plt.show()


def hidden_positives_results(results: dict, queries: dict) -> dict:
    """Keep only the 'hidden' relevant documents: the ones which are not already given in the references of the query (queries.jsonl).
    The queries without any hidden relevant document are removed.

    Args:
        results (dict): the results of the search (see search_v2 and search_v3 in main.py).
        queries (dict): the queries.

    Returns:
        dict: the results without the relevant documents already known.
    """
    hidden_results = {}
    for q_id, result in results.items():
        references = queries[q_id]["metadata"]["references"]
        is_known = result["id"].isin(references) & (result["relevant"] == 1)
        hidden_result = result[~is_known]
        if (hidden_result["relevant"] == 1).sum() > 0:
            hidden_results[q_id] = hidden_result
    return hidden_results

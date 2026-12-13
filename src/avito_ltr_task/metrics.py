"""Метрики ранжирования с равным весом каждой подходящей выдачи."""

import numpy as np
import pandas as pd


def _per_search(df, scores, k):
    """Скоры передаются в порядке строк df. Пустое множество выдач даёт NaN при усреднении."""
    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k должно быть положительным целым числом")
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(df),) or not np.isfinite(scores).all():
        raise ValueError("Нужен один конечный скор на каждую строку")

    data = df[["search_id", "item_id", "target"]].copy()
    if data.isna().any().any() or not data["target"].isin([0, 1, 3]).all():
        raise ValueError("Проверьте идентификаторы и target (0, 1, 3)")
    data["score"] = scores
    data = data.loc[data.groupby("search_id", sort=False)["target"].transform("max") > 0].copy()
    data["item_id"] = data["item_id"].astype("string")
    data["target"] = data["target"].astype(float)

    # Сортировка по скору и item_id задаёт нужный порядок и внутри каждой группы.
    ranked = data.sort_values(["score", "item_id"], ascending=[False, True])
    groups = ranked.groupby("search_id", sort=False)
    position = groups.cumcount() + 1
    ideal_position = groups["target"].rank(method="first", ascending=False)
    gain = ranked["target"]
    top_gain = gain.where(position <= k, 0)
    ideal_gain = gain.where(ideal_position <= k, 0)

    sums = pd.DataFrame({
        "dcg": top_gain / np.log2(position + 1),
        "idcg": ideal_gain / np.log2(ideal_position + 1),
        "hits": top_gain.gt(0),
        "actions": gain.gt(0),
        "contact_hits": top_gain.eq(3),
        "contacts": gain.eq(3),
        "top_gain": top_gain,
        "gain": gain,
    }).groupby(ranked["search_id"], sort=False).sum()

    return pd.DataFrame({
        "ndcg": sums["dcg"] / sums["idcg"],
        "recall": sums["hits"] / sums["actions"],
        "contact_recall": sums["contact_hits"] / sums["contacts"].replace(0, np.nan),
        "weighted_recall": sums["top_gain"] / sums["gain"],
    })


def ndcg_per_search(df, scores, k=10):
    """NDCG по search_id для выдач с действиями."""
    return _per_search(df, scores, k)["ndcg"]


def evaluate_ranking(df, scores, k=10):
    """Все четыре метрики за одну сортировку. Contact Recall учитывает только выдачи с контактами."""
    return _per_search(df, scores, k).mean().to_dict()


def ndcg_at_k(df, scores, k=10):
    return evaluate_ranking(df, scores, k)["ndcg"]


def recall_at_k(df, scores, k=10):
    return evaluate_ranking(df, scores, k)["recall"]


def contact_recall_at_k(df, scores, k=10):
    return evaluate_ranking(df, scores, k)["contact_recall"]


def weighted_recall_at_k(df, scores, k=10):
    return evaluate_ranking(df, scores, k)["weighted_recall"]

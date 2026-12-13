"""Ranking blends with consistent treatment of exact ties."""
import numpy as np
import pandas as pd


def equal_rank_blend(search_id, predictions):
    """Sum doubled average ranks, so mathematically tied ranks remain tied."""
    scores = pd.DataFrame(predictions)
    if scores.empty or scores.isna().any().any() or not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Нужны конечные скоры всех моделей")
    groups = pd.Series(np.asarray(search_id), index=scores.index)
    if len(groups) != len(scores) or groups.isna().any():
        raise ValueError("Нужен search_id для каждой строки")
    ranks = scores.groupby(groups, sort=False).rank(method="average", ascending=True)
    doubled = np.rint(2 * ranks.to_numpy()).astype("int64")
    return doubled.sum(axis=1)

"""Build C2 features and run the original single-model predictions."""

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from avito_ltr_task.pack_submission import align_predictions
from avito_ltr_task.features import BASE_FEATURES, CATEGORICAL_FEATURES
from avito_ltr_task.semantic import load_scores

C1_FEATURES = [
    "query_word_count", "title_word_count", "common_word_count",
    "query_coverage", "title_coverage", "jaccard_similarity",
    "exact_query_match", "query_in_title", "number_match", "number_mismatch",
]
words = re.compile(r"[^\W_]+")
digits = re.compile(r"\d+")


def parse_text(text):
    tokens = words.findall(text.lower().replace("ё", "е"))
    return len(tokens), set(tokens), " ".join(tokens), set(digits.findall(text))


parse_query = lru_cache(maxsize=1024)(parse_text)


def text_features(query, title):
    """Compare normalized query and title tokens and numbers."""
    nq, q, phrase, qnums = parse_query(query)
    nt, t, heading, tnums = parse_text(title)
    common = len(q & t)
    return (
        nq, nt, common, common / max(len(q), 1), common / max(len(t), 1),
        common / max(len(q) + len(t) - common, 1),
        bool(q) and phrase == heading,
        bool(q) and f" {phrase} " in f" {heading} ",
        bool(qnums & tnums), bool(qnums and tnums and qnums - tnums),
    )

QUERY_FEATURES = [
    "search_size",
    "pctr_rank_desc", "pctr_percentile",
    "price_rank_asc", "price_percentile",
    "item_age_rank_asc",
    "pctr_from_max", "pctr_from_mean", "pctr_from_top10_cutoff",
    "price_vs_search_median",
    "location_share_in_search",
]


def add_query_features(frame):
    """Add the original within-search features, preserving row indices."""
    frame = frame.copy()
    groups = frame.groupby("search_id", sort=False, observed=True)
    size = groups["search_id"].transform("size")
    frame["search_size"] = size

    frame["pctr_rank_desc"] = groups["pctr"].rank(method="average", ascending=False)
    frame["pctr_percentile"] = groups["pctr"].rank(method="average", ascending=True, pct=True)
    frame["price_rank_asc"] = groups["price"].rank(method="average", ascending=True)
    frame["price_percentile"] = groups["price"].rank(method="average", ascending=True, pct=True)
    frame["item_age_rank_asc"] = groups["item_age_days"].rank(method="average", ascending=True)

    pctr_max = groups["pctr"].transform("max")
    pctr_mean = groups["pctr"].transform("mean")
    cutoff = frame["pctr"].where(frame["pctr_rank_desc"] <= 10).groupby(
        frame["search_id"], sort=False
    ).transform("min")
    frame["pctr_from_max"] = frame["pctr"] - pctr_max
    frame["pctr_from_mean"] = frame["pctr"] - pctr_mean
    frame["pctr_from_top10_cutoff"] = frame["pctr"] - cutoff

    price_median = groups["price"].transform("median")
    frame["price_vs_search_median"] = (
        frame["price"].div(price_median.where(price_median.ne(0))).sub(1)
    )
    same_location = frame.groupby(
        ["search_id", "location_id"], sort=False, dropna=False, observed=True
    )["item_id"].transform("size")
    frame["location_share_in_search"] = same_location.div(size)

    frame[QUERY_FEATURES] = frame[QUERY_FEATURES].astype("float32")
    return frame


def read_c1(path, indices):
    """Read C1 features for the original CSV row indices in chunks."""
    with pd.read_csv(path, usecols=["query", "title"], dtype="string",
                     keep_default_na=False, chunksize=100_000) as chunks:
        for chunk in chunks:
            part = chunk.loc[chunk.index.isin(indices)]
            if part.empty:
                continue
            values = [
                text_features(q, t)
                for q, t in zip(part["query"], part["title"])
            ]
            yield pd.DataFrame(values, index=part.index, columns=C1_FEATURES, dtype="float32")

def build_c2(frame, source, cosines):
    """Attach the original group, text, and cached E5 score features."""
    data = add_query_features(frame).join(pd.concat(read_c1(source, frame.index)))
    score = pd.Series(cosines[frame.index.to_numpy()], index=frame.index)
    groups = score.groupby(frame["search_id"], sort=False)
    data["semantic_similarity"] = score
    data["semantic_rank"] = groups.rank(ascending=False)
    data["semantic_percentile"] = groups.rank(pct=True)
    data["semantic_from_max"] = score - groups.transform("max")
    data["semantic_from_mean"] = score - groups.transform("mean")
    return data


def char_cosines(source):
    """Yield the separate C3 TF-IDF feature used by the earlier experiment."""
    import joblib

    vectorizer = joblib.load(".cache/tfidf_all.joblib")
    with pd.read_csv(source, usecols=["query", "title"], dtype="string",
                     keep_default_na=False, chunksize=50_000) as reader:
        for part in reader:
            q = vectorizer.transform(part["query"].str.strip())
            t = vectorizer.transform(part["title"].str.strip())
            yield pd.Series(np.asarray(q.multiply(t).sum(axis=1)).ravel(), index=part.index)


def predict(c3=False):
    """Run the original C2/C3 CLI with its existing input/output paths."""
    source = Path("auxillaries/test.csv.gz")
    model = CatBoostRanker()
    model.load_model(".cache/c3_all.cbm" if c3 else ".cache/c2.cbm")
    ids = {"search_id": "string", "item_id": "string"}
    cosines = load_scores(source)
    with pd.read_csv(source, usecols=[*ids, *BASE_FEATURES], dtype=ids, chunksize=100_000) as reader:
        frame = pd.concat(reader, ignore_index=True)
    data = build_c2(frame, source, cosines)
    if c3:
        data["tfidf_char_cosine"] = pd.concat(char_cosines(source))
    pool = Pool(data[model.feature_names_], cat_features=CATEGORICAL_FEATURES)
    predictions = frame[list(ids)].copy()
    predictions["score"] = model.predict(pool)
    aligned = align_predictions(frame[list(ids)], predictions)
    aligned.to_csv("submission-c3.csv" if c3 else "submission.csv", index=False, mode="x")
    print(len(aligned), aligned.search_id.nunique())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--c3", action="store_true", help="Use C3 and its fitted TF-IDF vectorizer")
    predict(parser.parse_args().c3)

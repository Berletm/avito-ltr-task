"""Train the two C2 rankers used by the best Stepik submission.

Run from the project root after placing train.csv.gz in auxillaries/.
E5 scores are loaded from, or calculated into, the existing semantic cache.
"""
import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd
from catboost import CatBoostRanker, Pool

from avito_ltr_task.features import BASE_FEATURES, CATEGORICAL_FEATURES
from avito_ltr_task.semantic import load_scores
from avito_ltr_task.predict_c2 import C1_FEATURES, QUERY_FEATURES, build_c2


ROOT = Path(__file__).resolve().parents[2]
TRAIN_TYPES = {
    "search_id": "string",
    "item_id": "string",
    "day": "int8",
    "target": "int8",
}
SEMANTIC_FEATURES = [
    "semantic_similarity",
    "semantic_rank",
    "semantic_percentile",
    "semantic_from_max",
    "semantic_from_mean",
]
C2_FEATURES = BASE_FEATURES + QUERY_FEATURES + C1_FEATURES + SEMANTIC_FEATURES

YETIRANK_FILE = "final_stack3_cat.cbm"
PAIRLOGIT_FILE = "final_pairlogit.cbm"


def make_pool(frame):
    """Keep the caller's row order when passing whole groups to CatBoost."""
    return Pool(
        frame[C2_FEATURES],
        label=frame["target"],
        group_id=frame["search_id"].to_numpy(),
        cat_features=CATEGORICAL_FEATURES,
    )


def make_ranker(loss, iterations, verbose):
    """The settings used for the Stepik-scored pair."""
    return CatBoostRanker(
        iterations=iterations,
        depth=6,
        learning_rate=0.05,
        loss_function=loss,
        random_seed=42,
        thread_count=8,
        allow_writing_files=False,
        verbose=verbose,
    )


def train(train_path, model_dir, force=False):
    """Fit on all training rows and save the two models under the expected names."""
    outputs = [model_dir / YETIRANK_FILE, model_dir / PAIRLOGIT_FILE]
    existing = [path for path in outputs if path.exists()]
    if existing and not force:
        raise FileExistsError(f"Модели уже существуют: {existing}. Используйте --force.")
    model_dir.mkdir(parents=True, exist_ok=True)

    columns = [*TRAIN_TYPES, *BASE_FEATURES]
    with pd.read_csv(train_path, usecols=columns, dtype=TRAIN_TYPES, chunksize=100_000) as reader:
        raw = pd.concat(reader, ignore_index=True)
    # build_c2 uses the original CSV row indices for text and E5 alignment.
    data = build_c2(raw, train_path, load_scores(train_path))
    del raw
    if len(C2_FEATURES) != 41:
        raise ValueError("Ожидался набор C2 из 41 признака")

    # Preserve the row orders of notebooks 23 and 24, respectively.
    sorted_data = data.sort_values(["search_id", "item_id"], kind="stable").reset_index(drop=True)
    yeti_pool = make_pool(sorted_data)
    del sorted_data
    yeti = make_ranker(
        "YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition",
        iterations=414,
        verbose=100,
    )
    start = perf_counter()
    yeti.fit(yeti_pool)
    yeti.save_model(str(outputs[0]))
    print(f"YetiRank: {yeti.tree_count_} деревьев, {perf_counter() - start:.1f} с")
    del yeti, yeti_pool

    pair_pool = make_pool(data)
    del data
    pair = make_ranker("PairLogit", iterations=328, verbose=50)
    start = perf_counter()
    pair.fit(pair_pool)
    pair.save_model(str(outputs[1]))
    print(f"PairLogit: {pair.tree_count_} деревьев, {perf_counter() - start:.1f} с")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT / "auxillaries/train.csv.gz")
    parser.add_argument("--model-dir", type=Path, default=ROOT / ".cache")
    parser.add_argument("--force", action="store_true", help="Перезаписать существующие модели")
    args = parser.parse_args()
    train(args.train, args.model_dir, force=args.force)


if __name__ == "__main__":
    main()

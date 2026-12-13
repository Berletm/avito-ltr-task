"""Generate scores for the equal-weight blend of three saved C2 rankers."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from catboost import CatBoostRanker

from avito_ltr_task.pack_submission import align_predictions
from avito_ltr_task.features import BASE_FEATURES
from avito_ltr_task.semantic import load_scores
from avito_ltr_task.predict_c2 import build_c2

MODEL_PATHS = ("c2.cbm", "optuna_2.cbm", "optuna_3.cbm")


def predict_blend(frame, models):
    """Average ascending within-search score percentiles."""
    features = models[0].feature_names_
    if len(features) != 41 or any(model.feature_names_ != features for model in models):
        raise ValueError("Модели должны использовать одинаковые 41 признака C2")
    scores = pd.DataFrame(
        {i: model.predict(frame[features]) for i, model in enumerate(models)},
        index=frame.index,
    )
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Предсказания моделей должны быть конечными")
    return scores.groupby(frame["search_id"], sort=False).rank(method="average", pct=True).mean(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=Path("auxillaries/test.csv.gz"))
    parser.add_argument("--model-dir", type=Path, default=Path(".cache"))
    parser.add_argument("--output", type=Path, default=Path("submission-blend.csv"))
    args = parser.parse_args()
    models = [CatBoostRanker().load_model(str(args.model_dir / path)) for path in MODEL_PATHS]
    ids = {"search_id": "string", "item_id": "string"}
    with pd.read_csv(args.candidates, usecols=[*ids, *BASE_FEATURES], dtype=ids, chunksize=100_000) as reader:
        frame = pd.concat(reader, ignore_index=True)
    data = build_c2(frame, args.candidates, load_scores(args.candidates))
    predictions = frame[list(ids)].copy()
    predictions["score"] = predict_blend(data, models)
    aligned = align_predictions(frame[list(ids)], predictions)
    aligned.to_csv(args.output, index=False, mode="x")
    print(f"{len(aligned):,} строк, {aligned.search_id.nunique():,} выдач: {args.output}")


if __name__ == "__main__":
    main()

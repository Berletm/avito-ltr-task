"""Generate the equal-rank submission from the two full-data models."""

from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker

from avito_ltr_task.pack_submission import align_predictions
from avito_ltr_task.blend import equal_rank_blend
from avito_ltr_task.features import BASE_FEATURES
from avito_ltr_task.semantic import load_scores
from avito_ltr_task.predict_c2 import build_c2

ROOT = Path(__file__).resolve().parents[2]
AUX = ROOT / "auxillaries"
CACHE = ROOT / ".cache"


def validate_models(yeti, pair):
    """Require the same 41 ordered features in both saved models."""
    features = yeti.feature_names_
    if len(features) != 41 or features != pair.feature_names_:
        raise ValueError("Наборы признаков моделей не совпадают")
    return features


def predict_scores(data, yeti, pair):
    """Preserve the model feature order and blend doubled average ranks."""
    features = validate_models(yeti, pair)
    predictions = pd.DataFrame(
        {
            "YetiRank": yeti.predict(data[features]),
            "PairLogit": pair.predict(data[features]),
        },
        index=data.index,
    )
    scores = equal_rank_blend(data.search_id, predictions)
    if not np.isfinite(scores).all():
        raise ValueError("Неконечные скоры")
    return scores


def main():
    yeti = CatBoostRanker().load_model(str(CACHE / "final_stack3_cat.cbm"))
    pair = CatBoostRanker().load_model(str(CACHE / "final_pairlogit.cbm"))
    validate_models(yeti, pair)
    ids = {"search_id": "string", "item_id": "string"}
    source = AUX / "test.csv.gz"
    with pd.read_csv(source, usecols=[*ids, *BASE_FEATURES], dtype=ids, chunksize=100_000) as reader:
        frame = pd.concat(reader, ignore_index=True)
    data = build_c2(frame, source, load_scores(source))
    scores = predict_scores(data, yeti, pair)
    result = data[list(ids)].copy()
    result["score"] = scores
    aligned = align_predictions(frame[list(ids)], result)
    aligned.to_csv(ROOT / "submission-pair-blend.csv", index=False, mode="x")
    print(f"Прогноз: {len(aligned):,} строк, {aligned.search_id.nunique():,} выдач")


if __name__ == "__main__":
    main()

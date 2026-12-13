"""Generate the test submission for the stack trained on all train days."""
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRanker
from lightgbm import Booster
from xgboost import XGBRanker
from avito_ltr_task.features import BASE_FEATURES, CATEGORICAL_FEATURES
from avito_ltr_task.semantic import load_scores
from avito_ltr_task.pack_submission import align_predictions
from avito_ltr_task.predict_c2 import build_c2

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache"
AUX = ROOT / "auxillaries"


def main():
    cat = CatBoostRanker().load_model(str(CACHE / "final_stack3_cat.cbm"))
    light = Booster(model_file=str(CACHE / "final_stack3_lgb.txt"))
    xgb = XGBRanker()
    xgb.load_model(str(CACHE / "final_stack3_xgb.json"))
    meta = CatBoostRanker().load_model(str(CACHE / "final_stack3_meta.cbm"))
    ids = {"search_id": "string", "item_id": "string"}
    with pd.read_csv(AUX / "train.csv.gz", usecols=[*ids, *CATEGORICAL_FEATURES],
                     dtype=ids, chunksize=100_000) as reader:
        train = pd.concat(reader, ignore_index=True)
    train = train.sort_values(["search_id", "item_id"], kind="stable")
    categories = {
        col: pd.CategoricalDtype(categories=pd.Index(train[col].dropna().unique()))
        for col in CATEGORICAL_FEATURES
    }
    del train
    source = AUX / "test.csv.gz"
    with pd.read_csv(source, usecols=[*ids, *BASE_FEATURES], dtype=ids, chunksize=100_000) as reader:
        frame = pd.concat(reader, ignore_index=True)
    data = build_c2(frame, source, load_scores(source)).sort_values(["search_id", "item_id"], kind="stable")
    features = cat.feature_names_
    if len(features) != 41:
        raise ValueError("Ожидался набор C2 из 41 признака")
    raw = data[features]
    cat_scores = cat.predict(raw)
    converted = raw.copy()
    for col, dtype in categories.items():
        converted[col] = converted[col].astype(dtype)
    scores = pd.DataFrame({
        "CatBoost": cat_scores,
        "LightGBM": light.predict(converted, num_threads=8),
        "XGBoost": xgb.predict(converted),
    }, index=data.index)
    ranks = scores.groupby(data.search_id, sort=False).rank(method="average", pct=True)
    stacked = meta.predict(ranks[["CatBoost", "LightGBM", "XGBoost"]])
    if not np.isfinite(scores.to_numpy()).all() or not np.isfinite(stacked).all():
        raise ValueError("Обнаружены неконечные скоры")
    predictions = data[list(ids)].copy()
    predictions["score"] = stacked
    aligned = align_predictions(frame[list(ids)], predictions)
    aligned.to_csv(ROOT / "submission-final-stack3.csv", index=False, mode="x")
    print(f"Прогноз: {len(aligned):,} строк, {aligned.search_id.nunique():,} выдач")


if __name__ == "__main__":
    main()

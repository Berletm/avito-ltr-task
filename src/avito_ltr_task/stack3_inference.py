"""Reproduce validation and prepare a test submission for the saved C2 stack."""
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRanker
from lightgbm import Booster
from xgboost import XGBRanker

from avito_ltr_task.features import BASE_FEATURES, CATEGORICAL_FEATURES
from avito_ltr_task.metrics import evaluate_ranking, ndcg_per_search
from avito_ltr_task.semantic import load_scores
from avito_ltr_task.validation import grouped_split
from avito_ltr_task.pack_submission import align_predictions
from avito_ltr_task.predict_c2 import build_c2

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache"
AUX = ROOT / "auxillaries"
TRAIN = AUX / "train.csv.gz"
TEST = AUX / "test.csv.gz"
TYPES = dict(search_id="string", item_id="string", day="int8", target="int8")
NAMES = ["CatBoost", "LightGBM", "XGBoost"]


def load_data():
    with pd.read_csv(TRAIN, usecols=[*TYPES, *BASE_FEATURES], dtype=TYPES, chunksize=100_000) as reader:
        return pd.concat(reader, ignore_index=True)


def categories_from_train(train):
    ordered = train.sort_values(["search_id", "item_id"], kind="stable")
    return {
        col: pd.CategoricalDtype(categories=pd.Index(ordered[col].dropna().unique()))
        for col in CATEGORICAL_FEATURES
    }


def predict_stack(data, models, categories):
    cat, light, xgb, meta = models
    features = cat.feature_names_
    if len(features) != 41:
        raise ValueError("Ожидались 41 признак C2")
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
    stack = meta.predict(ranks[NAMES])
    if not np.isfinite(scores.to_numpy()).all() or not np.isfinite(stack).all():
        raise ValueError("Обнаружены неконечные скоры")
    return scores, stack


def report_split(name, data, scores, stack):
    result = pd.DataFrame({
        "CatBoost": evaluate_ranking(data, scores["CatBoost"]),
        "LightGBM": evaluate_ranking(data, scores["LightGBM"]),
        "XGBoost": evaluate_ranking(data, scores["XGBoost"]),
        "Stack": evaluate_ranking(data, stack),
    }).T
    diff = (ndcg_per_search(data, stack) - ndcg_per_search(data, scores["CatBoost"])).to_numpy()
    rng = np.random.default_rng(42)
    boot = np.concatenate([rng.choice(diff, (100, len(diff))).mean(axis=1) for _ in range(100)])
    print(name, "\n", result.round(6).to_string(), flush=True)
    print("Stack − CatBoost", diff.mean(), "95% ДИ", np.quantile(boot, [.025, .975]), flush=True)
    result.to_csv(CACHE / f"stack3_{name}_checked.csv")
    if name == "validation" and abs(result.loc["Stack", "ndcg"] - 0.3114141265975349) > 1e-8:
        raise RuntimeError("Validation не воспроизведена, прогноз не формируется")


def main(check_only=False):
    cat = CatBoostRanker().load_model(str(CACHE / "c2.cbm"))
    light = Booster(model_file=str(CACHE / "lgbm_c2.txt"))
    xgb = XGBRanker()
    xgb.load_model(str(CACHE / "stack3_xgb_full.json"))
    meta = CatBoostRanker().load_model(str(CACHE / "stack3_meta.cbm"))
    models = cat, light, xgb, meta
    raw = load_data()
    split = grouped_split(raw, random_state=42)
    cats = categories_from_train(split["train"])
    cosines = load_scores(TRAIN)
    for name in ("validation", "holdout"):
        frame = split[name]
        data = build_c2(frame, TRAIN, cosines).sort_values(["search_id", "item_id"], kind="stable")
        scores, stack = predict_stack(data, models, cats)
        report_split(name, data, scores, stack)
        del frame, data, scores, stack
    if check_only:
        return
    del raw, split, cosines
    with pd.read_csv(TEST, usecols=["search_id", "item_id", *BASE_FEATURES],
                     dtype={"search_id":"string", "item_id":"string"}, chunksize=100_000) as reader:
        test = pd.concat(reader, ignore_index=True)
    data = build_c2(test, TEST, load_scores(TEST)).sort_values(["search_id", "item_id"], kind="stable")
    _, stack = predict_stack(data, models, cats)
    preds = data[["search_id", "item_id"]].copy()
    preds["score"] = stack
    aligned = align_predictions(test[["search_id", "item_id"]], preds)
    output = ROOT / "submission-stack3.csv"
    aligned.to_csv(output, index=False, mode="x")
    print("Прогноз", len(aligned), "строк,", aligned.search_id.nunique(), "выдач", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true")
    main(parser.parse_args().check_only)

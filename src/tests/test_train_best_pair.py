"""Contract checks for the full-data training entrypoint."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from avito_ltr_task import train_best_pair
from avito_ltr_task.features import CATEGORICAL_FEATURES
from test_characterization_main import sample  # shared fixture


def test_training_preserves_order_settings_and_output_names(sample, tmp_path, monkeypatch):
    frame, _ = sample
    # Deliberately put the items in non-lexicographic order within each search.
    frame = frame.iloc[[2, 0, 1, 4, 3]].reset_index(drop=True)
    frame["day"] = np.int8(0)
    frame["target"] = np.array([3, 0, 1, 0, 1], dtype=np.int8)
    source = tmp_path / "train.csv.gz"
    frame.to_csv(source, index=False, compression="gzip")
    events = []

    class FakePool:
        def __init__(self, x, label, group_id, cat_features):
            events.append(("pool", x.copy(), label.copy(), group_id.copy(), cat_features))
    class FakeRanker:
        def __init__(self, **params):
            self.params = params
            self.tree_count_ = params["iterations"]
            events.append(("model", params))
        def fit(self, pool):
            events.append(("fit", pool))
        def save_model(self, path):
            events.append(("save", path))
            Path(path).touch()

    monkeypatch.setattr(train_best_pair, "load_scores", lambda source: np.zeros(len(frame), dtype=np.float32))
    monkeypatch.setattr(train_best_pair, "Pool", FakePool)
    monkeypatch.setattr(train_best_pair, "CatBoostRanker", FakeRanker)
    out = tmp_path / "models"
    train_best_pair.train(source, out)

    pools = [e for e in events if e[0] == "pool"]
    params = [e[1] for e in events if e[0] == "model"]
    assert len(pools) == 2 and len(params) == 2
    assert pools[0][1].columns.tolist() == train_best_pair.C2_FEATURES
    assert pools[1][1].columns.tolist() == train_best_pair.C2_FEATURES
    assert len(train_best_pair.C2_FEATURES) == len(set(train_best_pair.C2_FEATURES)) == 41
    np.testing.assert_allclose(pools[0][1].pctr, [.9, .2, .2, .1, .4])
    np.testing.assert_allclose(pools[1][1].pctr, [.2, .9, .2, .4, .1])
    assert pools[0][4] == pools[1][4] == CATEGORICAL_FEATURES
    assert params == [
        dict(iterations=414, depth=6, learning_rate=.05,
             loss_function="YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition",
             random_seed=42, thread_count=8, allow_writing_files=False, verbose=100),
        dict(iterations=328, depth=6, learning_rate=.05, loss_function="PairLogit",
             random_seed=42, thread_count=8, allow_writing_files=False, verbose=50),
    ]
    assert (out / "final_stack3_cat.cbm").exists()
    assert (out / "final_pairlogit.cbm").exists()
    with pytest.raises(FileExistsError):
        train_best_pair.train(source, out)


def test_training_cli_help():
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run([sys.executable, "-m", "avito_ltr_task.train_best_pair", "--help"],
                            cwd=root, text=True, capture_output=True, check=True)
    for option in ("--train", "--model-dir", "--force"):
        assert option in result.stdout


def test_real_rankers_round_trip_and_blend_on_synthetic_data(sample, tmp_path):
    """Exercise CatBoost serialization and the actual inference helper on five rows."""
    from avito_ltr_task import final_pair_blend_predict
    from avito_ltr_task import predict_c2
    from catboost import CatBoostRanker, Pool
    from avito_ltr_task.blend import equal_rank_blend

    frame, source = sample
    data = predict_c2.build_c2(
        frame.drop(columns=["query", "title"]), source,
        np.array([.2, .7, .7, .1, .4], dtype=np.float32),
    )
    features = train_best_pair.C2_FEATURES
    labels = np.array([0, 1, 3, 0, 1], dtype=np.int8)
    pool = Pool(data[features], label=labels, group_id=data.search_id.to_numpy(),
                cat_features=CATEGORICAL_FEATURES)
    models = []
    for name, loss in [
        ("yeti", "YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition"),
        ("pair", "PairLogit"),
    ]:
        model = CatBoostRanker(iterations=2, depth=2, learning_rate=.05,
                               loss_function=loss, random_seed=42, thread_count=1,
                               allow_writing_files=False, verbose=False)
        model.fit(pool)
        path = tmp_path / (name + ".cbm")
        model.save_model(str(path))
        models.append(CatBoostRanker().load_model(str(path)))
    direct = pd.DataFrame({
        "YetiRank": models[0].predict(data[features]),
        "PairLogit": models[1].predict(data[features]),
    }, index=data.index)
    expected = equal_rank_blend(data.search_id, direct)
    actual = final_pair_blend_predict.predict_scores(data, *models)
    np.testing.assert_array_equal(actual, expected)


def test_feature_order_for_saved_rankers():
    assert train_best_pair.C2_FEATURES == [
        "pctr", "price", "item_age_days", "user_known", "user_history_present",
        "user_views_7d", "user_item_views_7d", "user_logcat_views_7d",
        "user_item_hours_since_view", "user_logcat_view_share_7d",
        "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
        "price_vs_user_logcat_median_7d", "category", "location_id",
        "search_size", "pctr_rank_desc", "pctr_percentile", "price_rank_asc",
        "price_percentile", "item_age_rank_asc", "pctr_from_max", "pctr_from_mean",
        "pctr_from_top10_cutoff", "price_vs_search_median", "location_share_in_search",
        "query_word_count", "title_word_count", "common_word_count", "query_coverage",
        "title_coverage", "jaccard_similarity", "exact_query_match", "query_in_title",
        "number_match", "number_mismatch", "semantic_similarity", "semantic_rank",
        "semantic_percentile", "semantic_from_max", "semantic_from_mean",
    ]

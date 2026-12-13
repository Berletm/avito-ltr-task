"""Small behavioural examples for the original C2 prediction path."""
import base64
import os
from pathlib import Path
import subprocess
import sys
import zlib

import numpy as np
import pandas as pd
import pytest

from avito_ltr_task import final_pair_blend_predict as main_predict
from avito_ltr_task import predict_c2
from avito_ltr_task.pack_submission import align_predictions, pack_submission
from avito_ltr_task.blend import equal_rank_blend
from avito_ltr_task.features import BASE_FEATURES, CATEGORICAL_FEATURES
from avito_ltr_task import semantic


@pytest.fixture
def sample(tmp_path):
    data = pd.DataFrame({
        "search_id": ["a", "a", "a", "b", "b"],
        "item_id": ["a", "b", "c", "1", "2"],
        "query": ["iphone 13", "iphone 13", "iphone 13", "кот", "кот"],
        "title": ["Apple iPhone 13", "чехол iphone 14", "iphone 13", "Кот ёж", "друг"],
        "pctr": [0.9, 0.2, 0.2, 0.1, 0.4],
        "price": [100, 200, 300, 0, 0],
        "item_age_days": [1., 2., 3., 1., 2.],
        "location_id": [2, 2, 3, 5, 5],
        "category": [1, 1, 1, 2, 2],
    })
    for name in BASE_FEATURES:
        if name not in data:
            data[name] = 0.0
    data.index = pd.RangeIndex(len(data))
    path = tmp_path / "input.csv.gz"
    data.to_csv(path, index=False, compression="gzip")
    return data, path


def test_text_and_group_features(sample):
    frame, path = sample
    assert predict_c2.text_features("Ёлка 13", "ЁЛКА-13 128GB") == (
        2, 3, 2, 1., 2/3, 2/3, False, True, True, False
    )
    out = predict_c2.add_query_features(frame)
    assert out["search_size"].tolist() == [3., 3., 3., 2., 2.]
    assert out["pctr_rank_desc"].tolist() == [1., 2.5, 2.5, 2., 1.]
    np.testing.assert_allclose(out["pctr_from_top10_cutoff"], [.7, 0, 0, 0, .3], atol=1e-7)
    np.testing.assert_allclose(out["price_vs_search_median"][:3], [-.5, 0, .5])
    assert out["price_vs_search_median"][3:].isna().all()
    np.testing.assert_allclose(out["location_share_in_search"], [2/3, 2/3, 1/3, 1, 1])
    assert all(out[c].dtype == np.float32 for c in predict_c2.QUERY_FEATURES)

    semantic_scores = np.array([.2, .7, .7, .1, .4], dtype="float32")
    full = predict_c2.build_c2(frame.drop(columns=["query", "title"]), path, semantic_scores)
    assert full["semantic_rank"].tolist() == [3., 1.5, 1.5, 2., 1.]
    np.testing.assert_allclose(full["semantic_from_max"], [-.5, 0, 0, -.3, 0], atol=1e-7)
    assert full["common_word_count"].tolist() == [2., 1., 2., 1., 0.]
    feature_names = BASE_FEATURES + predict_c2.QUERY_FEATURES + predict_c2.C1_FEATURES + [
        "semantic_similarity", "semantic_rank", "semantic_percentile",
        "semantic_from_max", "semantic_from_mean",
    ]
    assert len(feature_names) == 41
    assert len(set(feature_names)) == 41
    assert all(x in full for x in feature_names)
    # The source-row indices must still select original text and E5 predictions.
    subset = frame.iloc[[0, 2, 4]].drop(columns=["query", "title"])
    selected = predict_c2.build_c2(subset, path, semantic_scores)
    assert selected.index.tolist() == [0, 2, 4]
    np.testing.assert_allclose(selected.semantic_similarity, semantic_scores[[0, 2, 4]])


def test_equal_rank_blend_preserves_ties_and_rejects_bad_scores():
    preds = pd.DataFrame({"first": [2., 1., 1., 1., 2.], "second": [1., 2., 1., 2., 1.]})
    groups = ["a", "a", "a", "b", "b"]
    scores = equal_rank_blend(groups, preds)
    np.testing.assert_array_equal(scores, [9, 9, 6, 6, 6])
    assert scores.dtype == np.int64
    with pytest.raises(ValueError):
        equal_rank_blend(groups, pd.DataFrame({"x": [1., 1., float("nan"), 1., 1.]}))


def test_pack_tie_break_and_sample_alignment():
    template = pd.DataFrame({"search_id": ["b", "a", "a", "a", "b"], "item_id": ["2", "c", "b", "a", "1"]})
    predictions = pd.DataFrame({
        "search_id": ["a", "a", "a", "b", "b"],
        "item_id": ["a", "b", "c", "1", "2"],
        "score": [9, 9, 6, 6, 6],
    })
    aligned = align_predictions(template, predictions)
    assert aligned[["search_id", "item_id"]].equals(template)
    encoded = pack_submission(aligned)
    header, fingerprint, payload = encoded.strip().split("\n")
    assert header == "BOOTCAMP-TOP10-1"
    assert len(fingerprint) == 64
    # In each group indices refer to ascending item_id; ties keep this order.
    assert list(zlib.decompress(base64.b64decode(payload))) == [0, 1, 2, 0, 1]


def test_prediction_entrypoint_on_bounded_fixture(sample, tmp_path, monkeypatch):
    frame, source = sample
    aux = tmp_path / "auxillaries"
    aux.mkdir()
    target = aux / "test.csv.gz"
    target.write_bytes(source.read_bytes())
    features = BASE_FEATURES + predict_c2.QUERY_FEATURES + predict_c2.C1_FEATURES + [
        "semantic_similarity", "semantic_rank", "semantic_percentile", "semantic_from_max", "semantic_from_mean"
    ]

    class Model:
        feature_names_ = features
        def load_model(self, path):
            self.path = path
            return self
        def predict(self, data):
            assert list(data.columns) == features
            return data.pctr.to_numpy() if self.path.endswith("final_stack3_cat.cbm") else -data.pctr.to_numpy()

    monkeypatch.setattr(main_predict, "CatBoostRanker", Model)
    monkeypatch.setattr(main_predict, "ROOT", tmp_path)
    monkeypatch.setattr(main_predict, "AUX", aux)
    monkeypatch.setattr(main_predict, "CACHE", tmp_path / ".cache")
    monkeypatch.setattr(main_predict, "load_scores", lambda source: np.zeros(len(frame), dtype=np.float32))
    main_predict.main()
    assert not (aux / "sample_submission.csv").exists()
    answer = pd.read_csv(tmp_path / "submission-pair-blend.csv", dtype={"search_id":"string","item_id":"string"})
    assert answer.columns.tolist() == ["search_id","item_id","score"]
    assert answer.item_id.tolist() == ["a","b","c","1","2"]
    assert answer.score.tolist() == [8, 8, 8, 6, 6]
    with pytest.raises(FileExistsError):
        main_predict.main()


def test_semantic_cache_uses_content_hash_and_memmap(tmp_path, monkeypatch):
    folder = tmp_path / "auxillaries"
    folder.mkdir()
    source = folder / "data.csv"
    source.write_text("query,title\na,b\n")
    calls = []
    def build(path, cache):
        cache.mkdir(parents=True, exist_ok=True)
        calls.append((path, cache))
        return np.array([0.75], dtype=np.float32)
    monkeypatch.setattr(semantic, "build_scores", build)
    a = semantic.load_scores(source)
    b = semantic.load_scores(source)
    assert isinstance(a, np.memmap) and a.dtype == np.float32
    np.testing.assert_array_equal(a, b)
    assert len(calls) == 1
    source.write_text("query,title\nc,d\n")
    semantic.load_scores(source)
    assert len(calls) == 2


def test_existing_cli_help():
    root = Path(__file__).resolve().parents[2]
    for script in ("avito_ltr_task.predict_c2", "avito_ltr_task.pack_submission"):
        result = subprocess.run([sys.executable, "-m", script, "--help"], cwd=root,
                                text=True, capture_output=True, check=True)
        assert "usage:" in result.stdout.lower()
    assert CATEGORICAL_FEATURES == ["category", "location_id"]

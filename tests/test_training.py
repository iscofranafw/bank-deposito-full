from bank_deposito.training import train_models
from test_cleaning import synthetic_frame


def test_training_saves_artifact_and_uses_validation_threshold(tmp_path):
    metadata = train_models(synthetic_frame(), tmp_path)
    assert (tmp_path / "champion.joblib").exists()
    assert (tmp_path / "champion_metadata.json").exists()
    assert len(metadata["experiments"]) == 4
    assert metadata["split_rows"] == {"train": 540, "validation": 180, "test": 180}
    assert metadata["threshold_source"] == "validation_f2"
    assert 0 <= metadata["threshold"] <= 1
    assert 0 <= metadata["champion_test"]["roc_auc"] <= 1
    assert metadata["transformed_feature_count"] > 19

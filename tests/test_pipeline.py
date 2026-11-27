import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from testbed.config import DEFAULT_DATA_PATH, DEFAULT_TARGET, PROTOCOL_GROUPED, ROOT_DIR
from testbed.data import DataError, load_csv, prepare_dataset
from testbed.experiment import ExperimentConfig, holdout_split, run_experiment
from testbed.models import REGISTRY


@pytest.fixture(scope="module")
def dataset():
    return prepare_dataset(load_csv(DEFAULT_DATA_PATH), DEFAULT_TARGET)


def test_grouped_holdout_has_no_shared_profiles(dataset):
    config = ExperimentConfig(model_names=[], protocol=PROTOCOL_GROUPED)
    train, test = holdout_split(dataset, config)
    assert not set(dataset.groups[train]) & set(dataset.groups[test])
    assert len(train) + len(test) == len(dataset.y)


def test_all_models_run(dataset):
    config = ExperimentConfig(model_names=list(REGISTRY), cv_folds=3, cv_repeats=1)
    result = run_experiment(dataset, config)
    assert len(result.leaderboard()) == len(REGISTRY)
    for model in result.models:
        assert 0.5 < model.test_scores["accuracy"] <= 1
        assert np.isfinite(model.cv_scores["roc_auc"]).all()


def test_invalid_target_is_rejected():
    frame = load_csv(DEFAULT_DATA_PATH).assign(id=lambda d: range(len(d)))
    with pytest.raises(DataError):
        prepare_dataset(frame, "id")


def test_app_runs_experiment_end_to_end():
    app = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=300).run()
    assert not app.exception
    next(b for b in app.button if b.label == "Jalankan eksperimen").click().run()
    assert not app.exception
    assert not app.error
    assert any("Model terbaik" in s.value for s in app.success)
    next(b for b in app.button if b.label == "Prediksi").click().run()
    assert not app.exception
    assert app.metric[-1].label == f"Prediksi {DEFAULT_TARGET}"

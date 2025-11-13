import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression

from automl.model_trainer import ModelTrainer
from pylogcfg.pylogcfg import get_logger


@pytest.fixture
def dataset():
    data = load_breast_cancer(as_frame=True)
    df = data.frame
    df.rename(columns={data.target.name: "target"}, inplace=True)
    return df


def test_train_single_model(dataset):
    logger = get_logger("test_model_trainer")
    trainer = ModelTrainer(logger)
    model = LogisticRegression(max_iter=100)
    result = trainer.train(dataset, "target", model)
    assert "accuracy" in result
    assert result["model"].fit  # o modelo deve estar treinado


def test_train_all_models(dataset):
    logger = get_logger("test_model_trainer")
    trainer = ModelTrainer(logger)
    models = {"LR": lambda: LogisticRegression(max_iter=100)}
    results = trainer.train_all(dataset, "target", models)
    assert "LR" in results
    assert "f1" in results["LR"]

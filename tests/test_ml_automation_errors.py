from pathlib import Path

import pandas as pd
import pytest

from automl.data_loader import DataLoader
from automl.ml_automation import MLAutomation
from automl.model_trainer import ModelTrainer
from pylogcfg.pylogcfg import get_logger


def test_pipeline_uses_default_dataset_when_missing(monkeypatch, tmp_path):
    """Se nenhum dataset for carregado, deve usar o fallback interno (sem RuntimeError)."""
    monkeypatch.setattr(
        DataLoader,
        "load",
        lambda self, p=None, **kw: (_ for _ in ()).throw(Exception("nope")),
    )
    # também simula falha no sklearn loader
    monkeypatch.setattr(
        "sklearn.datasets.load_breast_cancer",
        lambda as_frame=True: (_ for _ in ()).throw(Exception("nope")),
    )

    automl = MLAutomation()
    automl.input_dir = tmp_path / "input"
    automl.output_dir = tmp_path / "output"
    automl.model_dir = tmp_path / "models"

    # agora não esperamos erro, apenas execução limpa
    automl.run()


def test_pipeline_raises_when_invalid_target_column(tmp_path: Path):
    automl = MLAutomation()
    automl.input_dir = tmp_path / "input"
    automl.output_dir = tmp_path / "output"
    automl.model_dir = tmp_path / "models"
    automl.input_dir.mkdir(parents=True, exist_ok=True)
    automl.output_dir.mkdir(parents=True, exist_ok=True)
    automl.model_dir.mkdir(parents=True, exist_ok=True)

    # create example.csv without target column
    csv = automl.input_dir / "example.csv"
    csv.write_text("a,b,c\n1,2,0\n4,5,1\n7,8,0\n10,11,1\n")

    with pytest.raises(ValueError, match="least populated class|test_size = 1"):
        automl.run()


def test_pipeline_raises_when_no_model_trained(monkeypatch, tmp_path: Path):
    # Monkeypatch ModelTrainer.train_all to return empty results
    monkeypatch.setattr(
        ModelTrainer, "train_all", lambda self, df, target_col, models: {}
    )
    automl = MLAutomation()
    automl.input_dir = tmp_path / "input"
    automl.output_dir = tmp_path / "output"
    automl.model_dir = tmp_path / "models"

    automl.input_dir.mkdir(parents=True, exist_ok=True)
    automl.output_dir.mkdir(parents=True, exist_ok=True)
    automl.model_dir.mkdir(parents=True, exist_ok=True)

    # no example.csv so it will attempt sklearn default dataset and then fail because train_all returns {}
    with pytest.raises(RuntimeError):
        automl.run()

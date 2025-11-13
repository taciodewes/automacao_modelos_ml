import pandas as pd
import pytest

from automl.data_loader import DataLoader
from pylogcfg.pylogcfg import get_logger


@pytest.fixture
def loader():
    logger = get_logger("test_data_loader")
    return DataLoader(logger, use_cache=False)


def test_load_default_csv(tmp_path, loader):
    # cria CSV temporário
    csv_path = tmp_path / "test.csv"
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    df.to_csv(csv_path, index=False)

    loaded = loader.load(str(csv_path))
    assert not loaded.empty
    assert list(loaded.columns) == ["a", "b"]


def test_fill_na_mean(loader):
    df = pd.DataFrame({"x": [1.0, None, 3.0]})
    filled = loader.fill_na(df, strategy="mean")
    assert not filled.isna().any().any()
    assert abs(filled.loc[1, "x"] - 2.0) < 1e-6

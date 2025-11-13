import pytest
from automl.data_loader import DataLoader
from pylogcfg.pylogcfg import get_logger

def test_load_raises_for_missing_file(tmp_path):
    logger = get_logger("test_loader_error")
    loader = DataLoader(logger)
    fake_path = tmp_path / "nonexistent.csv"
    with pytest.raises(Exception):
        loader.load(str(fake_path))

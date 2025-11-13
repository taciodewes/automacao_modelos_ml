from pathlib import Path

import pandas as pd
import pytest

from automl.data_loader import DataLoader
from pylogcfg.pylogcfg import get_logger


def test_load_missing_required_columns(tmp_path: Path):
    logger = get_logger("test_loader")
    csv_path = tmp_path / "small.csv"
    csv_path.write_text("a,b\n1,2\n3,4\n")
    loader = DataLoader(logger)

    with pytest.raises(ValueError) as exc:
        loader.load(str(csv_path), required_columns=["missing_col"])
    assert "Missing required columns" in str(exc.value)


def test_force_reload_bypasses_cache(monkeypatch, tmp_path: Path):
    """
    Ensure force_reload actually triggers a read_csv call (we patch read_csv to count calls).
    """
    import pandas as pd

    logger = get_logger("test_loader")
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text("a,b\n1,2\n3,4\n")

    calls = {"count": 0}

    # Save reference to the original read_csv
    original_read_csv = pd.read_csv

    def fake_read_csv(path, *args, **kwargs):
        calls["count"] += 1
        # Call the *original* pandas.read_csv, not the patched one
        return original_read_csv(path, *args, **kwargs)

    loader = DataLoader(logger, use_cache=True)
    monkeypatch.setattr("pandas.read_csv", fake_read_csv)

    # First load → should call read_csv once
    df1 = loader.load(str(csv_path))
    assert calls["count"] == 1

    # Second load (cached) → no new call
    df2 = loader.load(str(csv_path), force_reload=False)
    assert calls["count"] == 1

    # Third load (forced) → should increment count again
    df3 = loader.load(str(csv_path), force_reload=True)
    assert calls["count"] == 2


def test_fill_na_invalid_strategy_warns(caplog):
    logger = get_logger("test_loader")
    df = pd.DataFrame({"num": [1.0, None, 3.0], "txt": ["a", "b", None]})
    loader = DataLoader(logger)
    caplog.clear()
    result = loader.fill_na(df, strategy="not_a_strategy")
    assert result.equals(df) is True
    assert any("Unknown fill strategy" in rec.message for rec in caplog.records)

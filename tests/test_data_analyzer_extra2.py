import logging

import pandas as pd
import pytest

from automl.data_analyzer import DataAnalyzer
from pylogcfg.pylogcfg import get_logger


def test_summary_raises_on_invalid_input():
    logger = get_logger("test_analyzer")
    analyzer = DataAnalyzer(logger)
    # Passing None should raise (the method catches and re-raises)
    with pytest.raises(Exception):
        analyzer.summary(None)


def test_correlation_no_numeric_columns_returns_empty_series():
    logger = get_logger("test_analyzer")
    analyzer = DataAnalyzer(logger)
    df = pd.DataFrame({"a": ["x", "y", "z"], "b": ["u", "v", "w"]})
    corr = analyzer.correlation(df)
    # Expect empty dtype=float series
    assert isinstance(corr, pd.Series)
    assert corr.empty
    assert corr.dtype == float

import pandas as pd

from automl.data_analyzer import DataAnalyzer
from pylogcfg.pylogcfg import get_logger


def test_summary_returns_expected_keys():
    logger = get_logger("test_data_analyzer")
    analyzer = DataAnalyzer(logger)
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    summary = analyzer.summary(df)
    assert "shape" in summary
    assert "numeric_summary" in summary
    assert isinstance(summary["numeric_summary"], dict)


def test_correlation_with_target():
    logger = get_logger("test_data_analyzer")
    analyzer = DataAnalyzer(logger)
    df = pd.DataFrame({"a": [1, 2, 3], "b": [3, 6, 9]})
    corr = analyzer.correlation(df, target="a")
    assert "a" in corr.index
    assert corr["a"] == 1.0

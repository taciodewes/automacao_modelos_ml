import pandas as pd
from automl.data_analyzer import DataAnalyzer
from pylogcfg.pylogcfg import get_logger

def test_detect_outliers_returns_expected_keys():
    logger = get_logger("test_analyzer")
    df = pd.DataFrame({"col": [1, 2, 2, 3, 100]})
    analyzer = DataAnalyzer(logger)
    result = analyzer.detect_outliers(df, "col")

    assert "outliers" in result
    assert "limits" in result
    lower, upper = result["limits"]
    assert lower < upper
    assert any(result["outliers"] > upper)

import os

from automl.report_generator import ReportGenerator
from pylogcfg.pylogcfg import get_logger


def test_save_results_excel(tmp_path):
    logger = get_logger("test_report_generator")
    rg = ReportGenerator(logger, output_dir=tmp_path)
    results = {"ModelA": {"report": {"accuracy": {"0": 0.95}}}}
    excel_path = rg.save_results_excel(results, "results.xlsx")
    assert os.path.exists(excel_path)


def test_save_comparison_plotly(tmp_path):
    logger = get_logger("test_report_generator")
    rg = ReportGenerator(logger, output_dir=tmp_path)
    results = {"ModelA": {"accuracy": 95.0}, "ModelB": {"accuracy": 92.0}}
    html_path, fig = rg.save_comparison_plotly(results, "chart.html")
    assert os.path.exists(html_path)
    assert fig.data

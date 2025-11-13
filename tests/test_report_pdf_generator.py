from pathlib import Path
import logging
import pandas as pd
import os
import plotly.graph_objects as go
from automl.report_pdf_generator import PDFReportGenerator
from pylogcfg.pylogcfg import get_logger

def test_generate_pdf_creates_file(tmp_path: Path):
    logging.getLogger("borb").disabled = True
    logging.getLogger("requests").disabled = True
    logging.getLogger("urllib3").disabled = True
    os.environ["BORB_DISABLE_USAGE_STATISTICS"] = "1"
    logger = get_logger("test_pdf")
    results = {
        "ModelA": {"accuracy": 95.2, "f1": 0.91, "precision": 0.92, "recall": 0.90, "roc_auc": 0.93},
        "ModelB": {"accuracy": 89.7, "f1": 0.87, "precision": 0.88, "recall": 0.86, "roc_auc": 0.89},
    }

    # small bar chart for embedding
    fig = go.Figure(data=[go.Bar(x=["A", "B"], y=[95.2, 89.7])])

    pdf = PDFReportGenerator(logger, output_dir=tmp_path)
    pdf_path = pdf.generate_pdf(results, chart=fig, filename="test_report.pdf")

    path_obj = Path(pdf_path)
    assert path_obj.exists(), "PDF file should be created"
    assert path_obj.stat().st_size > 0, "PDF file should not be empty"

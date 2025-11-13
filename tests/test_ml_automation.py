from automl.ml_automation import MLAutomation
from pathlib import Path

def test_full_pipeline_runs_successfully(tmp_path: Path):
    automl = MLAutomation()
    automl.run()

    # Validate generated files
    assert Path("data/output/model_results.xlsx").exists()
    assert Path("data/output/model_comparison.html").exists()
    assert Path("data/output/model_report.pdf").exists()

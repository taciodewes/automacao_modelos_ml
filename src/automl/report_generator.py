"""
Generates and saves model training reports in Excel and HTML formats.

The reports include model performance metrics and a comparative summary chart.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd
import plotly.graph_objects as go


class ReportGenerator:
    """
    Handles report generation and saving for model evaluation results.
    """

    def __init__(self, logger: logging.Logger, output_dir: str = "data/output") -> None:
        self.logger: logging.Logger = logger
        self.output_dir: Path = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_results_excel(
        self, results: Dict[str, Dict[str, Any]], filename: str
    ) -> str:
        """
        Save model evaluation results to an Excel file.

        Parameters
        ----------
        results : dict[str, dict[str, Any]]
            Mapping of model name → metrics/results.
        filename : str
            Name of the Excel file to create.

        Returns
        -------
        str
            Full path of the generated Excel file.
        """
        path: Path = self.output_dir / filename
        self.logger.info(f"Saving results to Excel: {path}")

        try:
            with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
                for name, info in results.items():
                    df = pd.DataFrame(info.get("report"))
                    # Transpose for readability (metrics as rows)
                    df.T.to_excel(writer, sheet_name=name[:31])
            self.logger.info(f"Results saved to {path}")
            return str(path)
        except Exception as e:
            self.logger.error(f"Error saving Excel file: {e}")
            raise

    def save_comparison_plotly(
        self,
        results: Dict[str, Dict[str, Any]],
        filename: str = "model_comparison.html",
    ) -> Tuple[str, go.Figure]:
        """
        Save a comparative accuracy chart using Plotly.

        Parameters
        ----------
        results : dict[str, dict[str, Any]]
            Mapping of model name → metrics/results.
        filename : str, default="model_comparison.html"
            Output HTML filename for the chart.

        Returns
        -------
        tuple[str, go.Figure]
            Path to the saved HTML file and the Plotly figure object.
        """
        try:
            names: list[str] = []
            accs: list[float] = []
            colors: Dict[str, str] = {
                "LogisticRegression": "#2B3A67",
                "DecisionTree": "#3F5AA9",
                "RandomForest": "#3366CC",
                "SVM": "#5A7AD0",
                "KNN": "#8599E0",
                "GradientBoosting": "#A5B8F0",
                "XGBoost": "#C9D5FF",
                "LightGBM": "#4E89AE",
                "MLPClassifier": "#13315C",
            }

            for name, info in results.items():
                names.append(name)
                accs.append(float(info.get("accuracy", 0)))

            # Apply colors in model order
            bar_colors: list[str] = [colors.get(n, "#3366CC") for n in names]

            fig = go.Figure(
                data=[
                    go.Bar(
                        x=names,
                        y=accs,
                        text=[f"{a:.2f}%" for a in accs],
                        textposition="auto",
                        marker=dict(
                            color=bar_colors,
                            line=dict(color="#1a1a1a", width=0.5),
                        ),
                    )
                ]
            )

            fig.update_layout(
                title="Comparative Accuracy Across Models",
                xaxis_title="Model",
                yaxis_title="Accuracy (%)",
                plot_bgcolor="#FAFAFA",
                paper_bgcolor="#FFFFFF",
                font=dict(color="#333333"),
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=True, gridcolor="#D0D0D0"),
            )
            fig.update_traces(textfont=dict(color="#FFFFFF"))

            path: Path = self.output_dir / filename
            fig.write_html(str(path))
            self.logger.info(f"Comparative chart saved to {path}")
            return str(path), fig

        except Exception as e:
            self.logger.error(f"Failed to generate Plotly chart: {e}")
            raise

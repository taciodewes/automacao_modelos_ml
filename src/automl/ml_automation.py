"""
Machine Learning Automation Pipeline
-----------------------------------
Handles the complete workflow for data loading, analysis, model training,
and report generation (Excel, HTML, and PDF).
"""

from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from pylogcfg.pylogcfg import get_logger

from .data_analyzer import DataAnalyzer
from .data_loader import DataLoader
from .model_trainer import ModelTrainer
from .report_generator import ReportGenerator
from .report_pdf_generator import PDFReportGenerator


class MLAutomation:
    """
    Executes the full data and machine learning automation pipeline:
    data loading, exploration, model training, and report generation.
    """

    def __init__(self) -> None:
        """Initializes logger and required directories."""
        self.logger = get_logger("automl")
        self.input_dir: Path = Path("data/input")
        self.output_dir: Path = Path("data/output")
        self.model_dir: Path = Path("data/models")

        for directory in (self.input_dir, self.output_dir, self.model_dir):
            directory.mkdir(parents=True, exist_ok=True)

    def run(self) -> None:
        """Main execution flow."""
        self.logger.info("Starting machine learning automation pipeline...")

        # === Load data ===
        loader = DataLoader(self.logger)
        input_file = self.input_dir / "example.csv"

        if input_file.exists():
            df: pd.DataFrame = loader.load(str(input_file))
        else:
            try:
                data = load_breast_cancer(as_frame=True)
                df: pd.DataFrame = data.frame  # pylint: disable=no-member
                if (
                    hasattr(data, "target")
                    and data.target.name != "target"  # pylint: disable=no-member
                ):
                    df = df.rename(
                        columns={
                            data.target.name: "target"  # pylint: disable=no-member
                        }
                    )
                self.logger.info("Default dataset 'breast_cancer' loaded from sklearn.")
            except Exception as e:
                self.logger.error(
                    "Unable to load default dataset and no 'data/input/example.csv' found."
                )
                raise RuntimeError("No dataset available.") from e

        self.logger.info(f"Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns.")

        # === Detect target column ===
        target_col: str = self._detect_target_column(df)
        if target_col not in df.columns:
            self.logger.error(
                f"Could not automatically infer target column. "
                f"Inferred '{target_col}' not found."
            )
            raise RuntimeError("Invalid target column.")
        self.logger.info(f"Using target column: '{target_col}'")

        # === Exploratory Data Analysis ===
        analyzer = DataAnalyzer(self.logger)
        summary: pd.DataFrame = analyzer.summary(df)
        self.logger.info("Descriptive analysis completed.")

        # === Define models dictionary ===
        models: Dict[str, Callable[[], Any]] = {
            # Classical models
            "LogisticRegression": lambda: LogisticRegression(
                max_iter=200, solver="lbfgs", n_jobs=-1
            ),
            "DecisionTree": lambda: DecisionTreeClassifier(random_state=42),
            "RandomForest": lambda: RandomForestClassifier(
                n_estimators=200, random_state=42, n_jobs=-1
            ),
            "SVM": lambda: SVC(kernel="rbf", probability=True, random_state=42),
            "KNN": lambda: KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
            # === Boosting Models ===
            "GradientBoosting": lambda: GradientBoostingClassifier(random_state=42),
            "XGBoost": lambda: XGBClassifier(
                use_label_encoder=False,
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1,
                verbosity=0,
            ),
            "LightGBM": lambda: LGBMClassifier(
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            ),
            # Neural networks
            "MLPClassifier": lambda: MLPClassifier(
                hidden_layer_sizes=(100, 50),
                activation="relu",
                solver="adam",
                max_iter=300,
                random_state=42,
                verbose=False,
            ),
        }

        # === Train and evaluate models ===
        trainer = ModelTrainer(self.logger)
        results: Dict[str, Dict[str, Any]] = trainer.train_all(
            df, target_col=target_col, models=models
        )

        if not results:
            self.logger.error("No model was successfully trained.")
            raise RuntimeError("All models failed during training.")

        # === Select best model ===
        best_name, best_info = max(
            results.items(), key=lambda kv: kv[1].get("accuracy", 0)
        )
        self.logger.info(
            f"Best model: {best_name} (Accuracy: {best_info['accuracy']:.2f}%)"
        )

        # === Save results and reports ===
        reporter = ReportGenerator(self.logger, output_dir=str(self.output_dir))
        excel_path: str = reporter.save_results_excel(results, "model_results.xlsx")
        html_path, fig_plotly = reporter.save_comparison_plotly(
            results, "model_comparison.html"
        )
        pdf_report = PDFReportGenerator(self.logger)
        pdf_path: str = pdf_report.generate_pdf(results, chart=fig_plotly)

        self.logger.info(
            f"Results saved: Excel={excel_path} ; HTML={html_path} ; PDF={pdf_path}"
        )

        # === (Optional) Serialize best model
        # import joblib
        # joblib.dump(best_info["model"], self.model_dir / f"{best_name}.joblib")
        # self.logger.info(f"Model serialized: {best_name}.joblib'}")

        self.logger.info("Execution completed successfully!")

    @staticmethod
    def _detect_target_column(df: pd.DataFrame) -> str:
        """
        Attempts to automatically detect the target column by name or heuristic.
        Returns the most probable target column.
        """
        candidates: list[str] = ["target", "label", "y", "class", "sold"]
        cols = [c.lower() for c in df.columns]
        for c in candidates:
            if c in cols:
                return df.columns[cols.index(c)]

        # Binary heuristic
        for col in df.columns:
            unique_vals = df[col].dropna().unique()
            if len(unique_vals) <= 3 and set(unique_vals).issubset(
                {
                    0,
                    1,
                    True,
                    False,
                    "0",
                    "1",
                    "yes",
                    "no",
                    "sim",
                    "nao",
                }
            ):
                return col

        # Fallback: last column
        return df.columns[-1]

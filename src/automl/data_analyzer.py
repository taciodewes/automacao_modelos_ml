"""
Data analysis utilities.

Provides a DataAnalyzer class that performs descriptive statistics,
correlation analysis, and quick data profiling summaries.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import pandas as pd


class DataAnalyzer:
    """
    Perform exploratory data analysis on a pandas DataFrame.

    Parameters
    ----------
    logger : logging.Logger
        Logger instance for recording analysis steps.
    """

    def __init__(self, logger: logging.Logger) -> None:
        self.logger: logging.Logger = logger

    def summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Compute a quick descriptive summary of the dataset.

        Parameters
        ----------
        df : pandas.DataFrame
            Input DataFrame to analyze.

        Returns
        -------
        dict[str, Any]
            A dictionary containing dataset info, numeric stats,
            missing values count, and data types.
        """

        self.logger.info("Starting dataset descriptive analysis...")

        try:
            summary_info: Dict[str, Any] = {
                "shape": df.shape,
                "columns": list(df.columns),
                "dtypes": df.dtypes.astype(str).to_dict(),
                "missing_values": df.isna().sum().to_dict(),
                "numeric_summary": df.describe(include="number").to_dict(),
            }

            self.logger.info(
                "Descriptive summary completed: %d rows, %d columns",
                df.shape[0],
                df.shape[1],
            )
            return summary_info

        except Exception as exc:
            self.logger.error("Error generating dataset summary: %s", exc)
            raise

    def correlation(self, df: pd.DataFrame, target: Optional[str] = None) -> pd.Series:
        """
        Compute Pearson correlation between all numeric columns
        (or relative to a target column if provided).

        Parameters
        ----------
        df : pandas.DataFrame
            Input DataFrame.
        target : str, optional
            Target column name to correlate with others.

        Returns
        -------
        pandas.Series
            Correlation coefficients.
        """

        self.logger.info("Calculating correlations...")

        numeric_df: pd.DataFrame = df.select_dtypes(include="number")

        if numeric_df.empty:
            self.logger.warning("No numeric columns found for correlation.")
            return pd.Series(dtype=float)

        if target and target in numeric_df.columns:
            corr: pd.Series = numeric_df.corr()[target].sort_values(ascending=False)
            self.logger.info("Correlation computed relative to target: %s", target)
        else:
            corr = numeric_df.corr().mean(axis=1).sort_values(ascending=False)
            self.logger.info("Correlation matrix (mean per feature) computed.")

        return corr

    def detect_outliers(self, df: pd.DataFrame, column: str) -> Dict[str, Any]:
        """
        Detect outliers in a numeric column using the IQR (interquartile range) method.

        Parameters
        ----------
        df : pd.DataFrame
            Input DataFrame.
        column : str
            Column name to analyze.

        Returns
        -------
        dict[str, Any]
            Dictionary containing:
              - "outliers": Series of outlier values.
              - "limits": tuple(lower, upper) with IQR bounds.
        """

        q1: float = df[column].quantile(0.25)
        q3: float = df[column].quantile(0.75)
        iqr: float = q3 - q1
        lower: float = q1 - 1.5 * iqr
        upper: float = q3 + 1.5 * iqr
        outliers: pd.Series = df[(df[column] < lower) | (df[column] > upper)][column]

        return {"outliers": outliers, "limits": (lower, upper)}

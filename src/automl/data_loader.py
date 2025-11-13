"""
Data loading utilities.

Provides a small DataLoader that supports CSV/Excel loading (local path or URL),
simple validation of required columns, optional caching, and basic NaN filling strategies.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


class DataLoader:
    """
    Load datasets from CSV/Excel with simple validations and optional caching.

    Parameters
    ----------
    logger : logging.Logger
        Logger instance used to emit informational and error messages.
    use_cache : bool, default=True
        Whether to cache loaded DataFrames in memory to avoid repeated disk/URL reads.
    """

    def __init__(self, logger: logging.Logger, use_cache: bool = True) -> None:
        self.logger: logging.Logger = logger
        self._cache: Dict[str, pd.DataFrame] = {} if use_cache else {}

    def load(
        self,
        path: str,
        required_columns: Optional[List[str]] = None,
        force_reload: bool = False,
    ) -> pd.DataFrame:
        """
        Load a dataset from a local path or a URL.

        Parameters
        ----------
        path : str
            Local filesystem path or URL to the dataset (CSV or Excel).
        required_columns : list[str], optional
            If provided, the loader will validate that all listed columns exist.
        force_reload : bool, default=False
            If True, ignore cache and reload from source.

        Returns
        -------
        pandas.DataFrame
            The loaded DataFrame.

        Raises
        ------
        ValueError
            If required columns are missing.
        Exception
            For other IO or parsing errors.
        """

        if path in self._cache and not force_reload:
            self.logger.info("Using cached dataset: %s", path)
            return self._cache[path]

        self.logger.info("Loading data from: %s", path)
        ext: str = Path(path).suffix.lower()

        try:
            if ext in (".xls", ".xlsx"):
                df: pd.DataFrame = pd.read_excel(path)
            else:
                # pandas.read_csv handles URLs as well
                df = pd.read_csv(path)

            if required_columns:
                missing: List[str] = [
                    c for c in required_columns if c not in df.columns
                ]
                if missing:
                    raise ValueError(f"Missing required columns: {missing}")

            # Cache the DataFrame for subsequent calls
            if self._cache is not None:
                self._cache[path] = df

            self.logger.info(
                "Data loaded successfully: %d rows, %d columns",
                len(df),
                len(df.columns),
            )
            return df

        except Exception as e:
            self.logger.error("Failed to load data from %s: %s", path, e)
            raise

    def fill_na(self, df: pd.DataFrame, strategy: str = "mean") -> pd.DataFrame:
        """
        Fill missing numeric values according to the chosen strategy.

        Parameters
        ----------
        df : pandas.DataFrame
            Input DataFrame to process.
        strategy : str, default="mean"
            Filling strategy:
              - "mean": fill numeric columns with the mean
              - "median": fill numeric columns with the median
              - "zero": replace NaNs with zero

        Returns
        -------
        pandas.DataFrame
            New DataFrame with NaNs filled for numeric columns.
        """

        num_cols: pd.Index = df.select_dtypes(include="number").columns
        result: pd.DataFrame = df.copy()

        if strategy == "mean":
            result[num_cols] = result[num_cols].fillna(result[num_cols].mean())
            self.logger.info("Filled NaNs using mean for numeric columns.")
        elif strategy == "median":
            result[num_cols] = result[num_cols].fillna(result[num_cols].median())
            self.logger.info("Filled NaNs using median for numeric columns.")
        elif strategy == "zero":
            result[num_cols] = result[num_cols].fillna(0)
            self.logger.info("Filled NaNs with zero for numeric columns.")
        else:
            self.logger.warning(
                "Unknown fill strategy '%s' — no changes applied.", strategy
            )

        return result

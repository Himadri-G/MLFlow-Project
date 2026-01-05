from pathlib import Path  # File path handling.
import pandas as pd  # Tabular data.
from sklearn.datasets import load_iris  # Built-in iris dataset (no download needed).


class DataIngestion:
    def __init__(self, raw_csv_path: Path):
        self.raw_csv_path = raw_csv_path  # Save path for raw CSV.

    def run(self) -> Path:
        iris = load_iris(as_frame=True)  # Load iris dataset into a pandas-friendly structure.
        df = iris.frame.copy()  # DataFrame includes features + target.
        df.rename(columns={"target": "label"}, inplace=True)  # Rename target column for clarity.

        self.raw_csv_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure parent directory exists.
        df.to_csv(self.raw_csv_path, index=False)  # Save raw dataset as CSV (reproducible artifact).

        return self.raw_csv_path  # Return path so pipeline can print/use it.

from dataclasses import dataclass  # Dataclass makes small config objects easy to define.
from pathlib import Path  # Path gives OS-independent file path handling.


@dataclass(frozen=True)
class DataIngestionConfig:
    raw_csv_path: Path  # Where the raw dataset CSV will be saved.


@dataclass(frozen=True)
class DataPreprocessingConfig:
    raw_csv_path: Path  # Input raw CSV path.
    processed_joblib_path: Path  # Where the processed arrays/scaler will be saved.
    test_size: float  # Test split size (e.g., 0.2).
    random_state: int  # Random seed for reproducible splitting.
    stratify: bool  # Whether to stratify split by target labels.


@dataclass(frozen=True)
class ModelTrainingConfig:
    processed_joblib_path: Path  # Input processed dataset.
    model_path: Path  # Where the trained model will be saved.
    run_id_path: Path  # Where to store MLflow run_id for later stages.
    experiment_name: str  # MLflow experiment name.
    tracking_uri: str  # MLflow tracking URI ("" means default).
    C: float  # LogisticRegression inverse regularization strength.
    max_iter: int  # Max training iterations.
    solver: str  # Solver name.


@dataclass(frozen=True)
class ModelEvaluationConfig:
    processed_joblib_path: Path  # Input processed dataset (test split).
    model_path: Path  # Trained model path.
    run_id_path: Path  # File with run_id to log metrics into same MLflow run.
    tracking_uri: str  # MLflow tracking URI ("" means default).

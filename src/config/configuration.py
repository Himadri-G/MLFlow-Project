from pathlib import Path  # For robust path handling.
import yaml  # To read YAML config files.

from src.entity.config_entity import (  # Import config dataclasses.
    DataIngestionConfig,
    DataPreprocessingConfig,
    ModelTrainingConfig,
    ModelEvaluationConfig,
)


class ConfigurationManager:
    def __init__(self, config_path: str = "config/config.yaml", params_path: str = "config/params.yaml"):
        self.config_path = Path(config_path)  # Store config file path.
        self.params_path = Path(params_path)  # Store params file path.
        self.config = self._read_yaml(self.config_path)  # Load config.yaml.
        self.params = self._read_yaml(self.params_path)  # Load params.yaml.
        self._create_dirs()  # Ensure required directories exist.

    def _read_yaml(self, path: Path) -> dict:
        with path.open("r", encoding="utf-8") as f:  # Open YAML file safely.
            return yaml.safe_load(f)  # Parse YAML into a Python dict.

    def _create_dirs(self) -> None:
        artifacts_dir = Path(self.config["artifacts_dir"])  # Read artifacts base directory.
        artifacts_dir.mkdir(parents=True, exist_ok=True)  # Create artifacts/ if missing.

        # Create raw/processed/model directories based on config.yaml.
        Path(self.config["data"]["raw_dir"]).mkdir(parents=True, exist_ok=True)
        Path(self.config["data"]["processed_dir"]).mkdir(parents=True, exist_ok=True)
        Path(self.config["model"]["model_dir"]).mkdir(parents=True, exist_ok=True)

    def get_data_ingestion_config(self) -> DataIngestionConfig:
        raw_csv = Path(self.config["data"]["raw_csv"])  # Read raw CSV target path.
        return DataIngestionConfig(raw_csv_path=raw_csv)  # Return strongly typed config.

    def get_data_preprocessing_config(self) -> DataPreprocessingConfig:
        raw_csv = Path(self.config["data"]["raw_csv"])  # Input path.
        processed = Path(self.config["data"]["processed_joblib"])  # Output path.

        split = self.params["split"]  # Split params block from params.yaml.

        return DataPreprocessingConfig(
            raw_csv_path=raw_csv,
            processed_joblib_path=processed,
            test_size=float(split["test_size"]),
            random_state=int(split["random_state"]),
            stratify=bool(split["stratify"]),
        )

    def get_model_training_config(self) -> ModelTrainingConfig:
        processed = Path(self.config["data"]["processed_joblib"])  # Input processed data.
        model_path = Path(self.config["model"]["model_path"])  # Model output file.
        run_id_path = Path(self.config["model"]["run_id_path"])  # Run ID output file.

        mlflow_cfg = self.config["mlflow"]  # MLflow block from config.yaml.
        train = self.params["train"]  # Training params block from params.yaml.

        return ModelTrainingConfig(
            processed_joblib_path=processed,
            model_path=model_path,
            run_id_path=run_id_path,
            experiment_name=str(mlflow_cfg["experiment_name"]),
            tracking_uri=str(mlflow_cfg.get("tracking_uri", "")),
            C=float(train["C"]),
            max_iter=int(train["max_iter"]),
            solver=str(train["solver"]),
        )

    def get_model_evaluation_config(self) -> ModelEvaluationConfig:
        processed = Path(self.config["data"]["processed_joblib"])  # Input processed data.
        model_path = Path(self.config["model"]["model_path"])  # Trained model file.
        run_id_path = Path(self.config["model"]["run_id_path"])  # Run ID file.
        tracking_uri = str(self.config["mlflow"].get("tracking_uri", ""))  # Tracking URI.

        return ModelEvaluationConfig(
            processed_joblib_path=processed,
            model_path=model_path,
            run_id_path=run_id_path,
            tracking_uri=tracking_uri,
        )

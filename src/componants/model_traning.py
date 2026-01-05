from pathlib import Path  # Paths.
import joblib  # Load/save joblib artifacts.
import mlflow  # Experiment tracking.
import mlflow.sklearn  # Sklearn model logging helpers.
from sklearn.linear_model import LogisticRegression  # Simple baseline classifier.
from sklearn.metrics import accuracy_score  # Metric.


class ModelTraining:
    def __init__(self, processed_joblib_path: Path, model_path: Path, run_id_path: Path,
                 experiment_name: str, tracking_uri: str, C: float, max_iter: int, solver: str):
        self.processed_joblib_path = processed_joblib_path  # Input processed data.
        self.model_path = model_path  # Output model file.
        self.run_id_path = run_id_path  # Where to store run_id.
        self.experiment_name = experiment_name  # MLflow experiment.
        self.tracking_uri = tracking_uri  # Tracking URI (optional).
        self.C = C  # Hyperparameter.
        self.max_iter = max_iter  # Hyperparameter.
        self.solver = solver  # Hyperparameter.

    def run(self) -> Path:
        if self.tracking_uri:  # Only set URI if provided.
            mlflow.set_tracking_uri(self.tracking_uri)  # Point MLflow to remote/local server.

        mlflow.set_experiment(self.experiment_name)  # Ensure experiment exists and is selected.

        data = joblib.load(self.processed_joblib_path)  # Load processed arrays.
        X_train = data["X_train"]  # Train features.
        y_train = data["y_train"]  # Train labels.

        model = LogisticRegression(  # Create model with config params.
            C=self.C,
            max_iter=self.max_iter,
            solver=self.solver,
            multi_class="auto",
        )

        with mlflow.start_run() as run:  # Start a new MLflow run.
            model.fit(X_train, y_train)  # Train model.

            y_pred_train = model.predict(X_train)  # Predict on train for quick sanity metric.
            train_acc = accuracy_score(y_train, y_pred_train)  # Compute accuracy.

            mlflow.log_param("C", self.C)  # Log hyperparameter.
            mlflow.log_param("max_iter", self.max_iter)  # Log hyperparameter.
            mlflow.log_param("solver", self.solver)  # Log hyperparameter.
            mlflow.log_metric("train_accuracy", float(train_acc))  # Log train metric.

            self.model_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure output folder exists.
            joblib.dump(model, self.model_path)  # Save model locally as an artifact file.

            mlflow.sklearn.log_model(model, artifact_path="model")  # Log model to MLflow artifacts.

            self.run_id_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure folder exists.
            self.run_id_path.write_text(run.info.run_id, encoding="utf-8")  # Save run_id for evaluation stage.

        return self.model_path  # Return model path.

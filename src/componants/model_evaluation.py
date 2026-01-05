from pathlib import Path  # Paths.
import joblib  # Load joblib artifacts.
import mlflow  # Tracking.
from sklearn.metrics import accuracy_score, f1_score  # Evaluation metrics.


class ModelEvaluation:
    def __init__(self, processed_joblib_path: Path, model_path: Path, run_id_path: Path, tracking_uri: str):
        self.processed_joblib_path = processed_joblib_path  # Input processed data.
        self.model_path = model_path  # Trained model file.
        self.run_id_path = run_id_path  # File containing MLflow run_id.
        self.tracking_uri = tracking_uri  # Tracking URI (optional).

    def run(self) -> dict:
        if self.tracking_uri:  # Set tracking URI only if provided.
            mlflow.set_tracking_uri(self.tracking_uri)

        data = joblib.load(self.processed_joblib_path)  # Load processed data payload.
        X_test = data["X_test"]  # Test features.
        y_test = data["y_test"]  # Test labels.

        model = joblib.load(self.model_path)  # Load trained model.

        y_pred = model.predict(X_test)  # Predict on test split.
        acc = accuracy_score(y_test, y_pred)  # Accuracy.
        f1 = f1_score(y_test, y_pred, average="macro")  # Macro-F1.

        run_id = self.run_id_path.read_text(encoding="utf-8").strip()  # Read training run_id.

        # Log metrics to the SAME run used during training (so one run has params + eval).
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metric("test_accuracy", float(acc))  # Log test accuracy.
            mlflow.log_metric("test_f1_macro", float(f1))  # Log macro F1.

        return {"test_accuracy": float(acc), "test_f1_macro": float(f1)}  # Return metrics to pipeline.

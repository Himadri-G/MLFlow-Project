from pathlib import Path  # Path operations.
import joblib  # Fast serialization for Python objects.
import pandas as pd  # CSV reading/writing.
from sklearn.model_selection import train_test_split  # Train/test split.
from sklearn.preprocessing import StandardScaler  # Feature scaling.


class DataPreprocessing:
    def __init__(self, raw_csv_path: Path, processed_joblib_path: Path, test_size: float, random_state: int, stratify: bool):
        self.raw_csv_path = raw_csv_path  # Input CSV path.
        self.processed_joblib_path = processed_joblib_path  # Output joblib path.
        self.test_size = test_size  # Test fraction.
        self.random_state = random_state  # Seed.
        self.stratify = stratify  # Whether to keep class proportions.

    def run(self) -> Path:
        df = pd.read_csv(self.raw_csv_path)  # Load raw dataset.
        X = df.drop(columns=["label"])  # Features.
        y = df["label"]  # Target.

        stratify_y = y if self.stratify else None  # Only stratify if configured.

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=stratify_y,
        )

        scaler = StandardScaler()  # Create scaler.
        X_train_scaled = scaler.fit_transform(X_train)  # Fit on train, transform train.
        X_test_scaled = scaler.transform(X_test)  # Transform test with same scaler.

        payload = {  # Bundle everything needed for later stages.
            "X_train": X_train_scaled,
            "X_test": X_test_scaled,
            "y_train": y_train.to_numpy(),
            "y_test": y_test.to_numpy(),
            "feature_names": list(X.columns),
            "scaler": scaler,
        }

        self.processed_joblib_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure output folder exists.
        joblib.dump(payload, self.processed_joblib_path)  # Save processed arrays and scaler.

        return self.processed_joblib_path  # Return artifact location.

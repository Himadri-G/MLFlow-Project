from functools import lru_cache  # Caches loaded objects (model/scaler) so you don't reload every request.

from pathlib import Path  # Builds OS-safe file paths like artifacts/model/model.joblib.

import joblib  # Loads/saves Python objects (your scaler + trained model) from .joblib files.

import numpy as np  # Builds numeric arrays for sklearn model input.

from fastapi import BackgroundTasks, FastAPI, HTTPException  # FastAPI app, background jobs, and HTTP errors.

from fastapi.middleware.cors import CORSMiddleware  # Enables CORS so browser/React apps can call your API.

from pydantic import BaseModel, Field  # Validates request/response JSON with type checks.

from sklearn.datasets import load_iris  # Provides iris target class names (setosa/versicolor/virginica).

# Import the pipeline runner that trains + evaluates and writes artifacts to artifacts/.
# Keep ONE of these depending on your project:
from src.pipeline.main import main as run_pipeline  # Runs stage01 -> stage04 in order.

app = FastAPI(title="Iris MLflow MLOps API", version="1.0.0")  # Creates the FastAPI application object.

app.add_middleware(  # Adds middleware to the app (code that runs before/after requests).
    CORSMiddleware,  # Use CORS middleware to allow requests from a frontend in browser.
    allow_origins=["*"],  # Allow all origins (ok for dev; restrict in production).
    allow_credentials=True,  # Allow cookies/credentials (if you use them).
    allow_methods=["*"],  # Allow all HTTP methods (GET/POST/PUT/DELETE).
    allow_headers=["*"],  # Allow all headers (Authorization, Content-Type, etc.).
)

PROCESSED_JOBLIB = Path("artifacts/data/processed/processed.joblib")  # Processed data file that contains the scaler.
MODEL_JOBLIB = Path("artifacts/model/model.joblib")  # Trained model file saved by your training stage.


class IrisFeatures(BaseModel):  # Defines the JSON request body format for /predict.
    sepal_length: float = Field(..., description="Sepal length (cm)")  # Required float field.
    sepal_width: float = Field(..., description="Sepal width (cm)")  # Required float field.
    petal_length: float = Field(..., description="Petal length (cm)")  # Required float field.
    petal_width: float = Field(..., description="Petal width (cm)")  # Required float field.


class PredictResponse(BaseModel):  # Defines the JSON response format returned by /predict.
    predicted_class_id: int  # Numeric class index output by sklearn model.
    predicted_class_name: str  # Human-readable iris class name.


@lru_cache(maxsize=1)  # Cache result of this function so model/scaler loads only once per server process.
def load_artifacts():
    if not MODEL_JOBLIB.exists():  # Check the model file exists before loading.
        raise FileNotFoundError(f"Missing model artifact: {MODEL_JOBLIB}")  # Stop with a clear error message.

    if not PROCESSED_JOBLIB.exists():  # Check the processed data file exists before loading scaler.
        raise FileNotFoundError(f"Missing processed artifact (for scaler): {PROCESSED_JOBLIB}")  # Clear error.

    model = joblib.load(MODEL_JOBLIB)  # Load trained sklearn model from disk.
    processed_payload = joblib.load(PROCESSED_JOBLIB)  # Load the saved preprocessing payload.
    scaler = processed_payload["scaler"]  # Extract the scaler object used during training.

    iris = load_iris()  # Load iris metadata to get class names.
    target_names = list(iris.target_names)  # Convert class names to a normal Python list.

    return model, scaler, target_names  # Return everything needed for prediction.


def pipeline_job() -> None:  # Background task function (no request blocking).
    run_pipeline()  # Runs your full pipeline to (re)generate data/model artifacts.
    load_artifacts.cache_clear()  # Clears cache so next prediction loads the new model/scaler.


@app.get("/health")  # Creates a GET endpoint at /health.
def health():  # Function name can be anything; it handles the /health request.
    return {"status": "ok"}  # Simple JSON response to confirm the server is running.


@app.post("/train")  # Creates a POST endpoint at /train.
def train(background_tasks: BackgroundTasks):  # FastAPI injects BackgroundTasks object for background execution.
    background_tasks.add_task(pipeline_job)  # Run training pipeline after response is returned.
    return {"message": "Training pipeline started in background"}  # Immediate response (non-blocking).


@app.post("/predict", response_model=PredictResponse)  # Creates POST /predict and enforces PredictResponse schema.
def predict(payload: IrisFeatures):  # payload is auto-validated against IrisFeatures.
    try:
        model, scaler, target_names = load_artifacts()  # Load cached model + scaler + class names.
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))  # Return readable HTTP error to client.

    x = np.array(  # Build a 2D array (1 row) as sklearn expects shape (n_samples, n_features).
        [[payload.sepal_length, payload.sepal_width, payload.petal_length, payload.petal_width]],
        dtype=float,  # Ensure numeric float dtype.
    )

    x_scaled = scaler.transform(x)  # Apply the same scaling used during training.
    pred_id = int(model.predict(x_scaled)[0])  # Predict class index and convert to int.

    pred_name = target_names[pred_id] if 0 <= pred_id < len(target_names) else "unknown"  # Map id -> name safely.
    return PredictResponse(predicted_class_id=pred_id, predicted_class_name=pred_name)  # Return typed JSON response.

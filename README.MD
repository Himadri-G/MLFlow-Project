## Iris MLflow MLOps (staged)

### Setup
pip install -r requirements.txt
pip install -e .

### Run as plain python
python -m src.pipeline.stage01_data_injection
python -m src.pipeline.stage02_data_preproccessing
python -m src.pipeline.stage03_model_traning
python -m src.pipeline.stage04_model_evaluation

### Run as MLflow Project
mlflow run . -e stage01
mlflow run . -e stage02
mlflow run . -e stage03
mlflow run . -e stage04

### View MLflow UI
mlflow ui

# Import the stage "main" functions so this file can orchestrate the whole pipeline.
from src.pipeline.stage01_data_ingestion import main as stage01_main
from src.pipeline.stage02_data_preproccessing import main as stage02_main
from src.pipeline.stage03_model_traning import main as stage03_main
from src.pipeline.stage04_model_evaluation import main as stage04_main


def main() -> None:
    # Run stage 1: create/save raw dataset CSV.
    stage01_main()

    # Run stage 2: split + scale + save processed joblib.
    stage02_main()

    # Run stage 3: train model + log params/model to MLflow + save run_id.
    stage03_main()

    # Run stage 4: evaluate on test set + log test metrics to the same MLflow run.
    stage04_main()


if __name__ == "__main__":
    # Allows: python -m src.pipeline.run_all
    main()

from src.config.configuration import ConfigurationManager  # Config manager.
from src.componants.model_traning import ModelTraining  # Training component.


def main() -> None:
    cm = ConfigurationManager()  # Load configs.
    cfg = cm.get_model_training_config()  # Build training config.

    trainer = ModelTraining(
        processed_joblib_path=cfg.processed_joblib_path,
        model_path=cfg.model_path,
        run_id_path=cfg.run_id_path,
        experiment_name=cfg.experiment_name,
        tracking_uri=cfg.tracking_uri,
        C=cfg.C,
        max_iter=cfg.max_iter,
        solver=cfg.solver,
    )

    model_path = trainer.run()  # Train and log to MLflow.
    print(f"[stage03] Model saved to: {model_path}")  # Feedback.


if __name__ == "__main__":
    main()

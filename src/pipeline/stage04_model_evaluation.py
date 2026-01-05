from src.config.configuration import ConfigurationManager  # Config manager.
from src.componants.model_evaluation import ModelEvaluation  # Evaluation component.


def main() -> None:
    cm = ConfigurationManager()  # Load configs.
    cfg = cm.get_model_evaluation_config()  # Build evaluation config.

    evaluator = ModelEvaluation(
        processed_joblib_path=cfg.processed_joblib_path,
        model_path=cfg.model_path,
        run_id_path=cfg.run_id_path,
        tracking_uri=cfg.tracking_uri,
    )

    metrics = evaluator.run()  # Evaluate and log metrics.
    print(f"[stage04] Metrics: {metrics}")  # Feedback.


if __name__ == "__main__":
    main()

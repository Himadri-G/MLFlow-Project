from src.config.configuration import ConfigurationManager  # Config manager.
from src.componants.data_preproccessing import DataPreprocessing  # Preprocessing component.


def main() -> None:
    cm = ConfigurationManager()  # Load config/params.
    cfg = cm.get_data_preprocessing_config()  # Create preprocessing config.

    prep = DataPreprocessing(
        raw_csv_path=cfg.raw_csv_path,
        processed_joblib_path=cfg.processed_joblib_path,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=cfg.stratify,
    )

    out_path = prep.run()  # Run preprocessing.
    print(f"[stage02] Processed data saved to: {out_path}")  # Feedback.


if __name__ == "__main__":
    main()

from src.config.configuration import ConfigurationManager  # Central config loader.
from src.componants.data_ingestion import DataIngestion  # Component implementation.


def main() -> None:
    cm = ConfigurationManager()  # Load YAML configs and create directories.
    cfg = cm.get_data_ingestion_config()  # Build ingestion config object.

    ingestion = DataIngestion(raw_csv_path=cfg.raw_csv_path)  # Create component.
    out_path = ingestion.run()  # Run ingestion.

    print(f"[stage01] Raw data saved to: {out_path}")  # Simple console feedback.


if __name__ == "__main__":
    main()  # Entry point when executed as a script/module.

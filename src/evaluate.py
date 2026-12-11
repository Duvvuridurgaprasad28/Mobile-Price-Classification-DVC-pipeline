import os
import logging
import joblib
import pandas as pd

from train import load_config, load_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("evaluate")


def main():
    try:
        config = load_config("config/config.yaml")

        proc_dir = config["paths"]["processed_dir"]

        # Load trained model and test data
        pipeline = joblib.load(config["paths"]["model_path"])

        X_test = load_dataset(
            os.path.join(proc_dir, "X_test.csv")
        )

        raw_test = load_dataset(
            config["paths"]["test_path"]
        )

        # Predict price tiers on unseen test set
        predictions = pipeline.predict(X_test)

        # Build submission DataFrame
        submission = pd.DataFrame({
            "id": raw_test["id"] if "id" in raw_test.columns
                  else range(1, len(predictions) + 1),
            "price_range": predictions
        })

        output_path = config["paths"]["predictions_path"]

        submission.to_csv(output_path, index=False)

        logger.info(
            "Saved final predictions to %s (shape: %s)",
            output_path,
            submission.shape
        )

    except Exception as e:
        logger.error("Evaluation stage failed: %s", e)
        raise


if __name__ == "__main__":
    main()


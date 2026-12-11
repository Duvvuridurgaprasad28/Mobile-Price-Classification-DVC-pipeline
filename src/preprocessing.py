import os
import yaml
import logging
import pandas as pd
from sklearn.model_selection import train_test_split

log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)

logger = logging.getLogger("preprocessing")
logger.setLevel("DEBUG")

console_handler = logging.StreamHandler()
console_handler.setLevel("DEBUG")

file_handler = logging.FileHandler(os.path.join(log_dir, "preprocessing.log"), mode="w")
file_handler.setLevel("DEBUG")

formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

if not logger.handlers:
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

def load_config(config_path: str) -> dict:
    try:
        with open(config_path, "r") as file:
            config = yaml.safe_load(file)
        logger.info("Config loaded successfully: %s", config_path)
        return config
    except Exception as e:
        logger.error("Error loading config %s: %s", config_path, e)
        raise

def load_dataset(data_path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(data_path)
        logger.info("Loaded dataset from %s (shape: %s)", data_path, df.shape)
        return df
    except Exception as e:
        logger.error("Error loading dataset %s: %s", data_path, e)
        raise

def clean_and_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_size: float,
    random_state: int
) -> dict[str, pd.DataFrame]:
    try:
        drop_cols = [col for col in ["is_train", "id"] if col in train_df.columns]
        train_cleaned = train_df.drop(columns=drop_cols)

        X = train_cleaned.drop(columns=["price_range"])
        y = train_cleaned["price_range"]

        X_test = test_df[X.columns].copy()

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        logger.info(
            "Split complete - X_train: %s, X_val: %s, X_test: %s",
            X_train.shape, X_val.shape, X_test.shape
        )
        return {
            "X_train": X_train,
            "X_val": X_val,
            "y_train": y_train.to_frame(),
            "y_val": y_val.to_frame(),
            "X_test": X_test
        }
    except Exception as e:
        logger.error("Error in clean_and_split: %s", e)
        raise

def save_processed_files(datasets: dict[str, pd.DataFrame], output_dir: str) -> None:
    try:
        os.makedirs(output_dir, exist_ok=True)
        for name, df in datasets.items():
            file_path = os.path.join(output_dir, f"{name}.csv")
            df.to_csv(file_path, index=False)
            logger.info("Saved %s to %s", name, file_path)
    except Exception as e:
        logger.error("Error saving processed files: %s", e)
        raise

def main():
    try:
        config = load_config("config/config.yaml")
        params = load_config("params.yaml")
        paths = config["paths"]

        raw_train = load_dataset(paths["train_path"])
        raw_test = load_dataset(paths["test_path"])

        splits = clean_and_split(
            train_df=raw_train,
            test_df=raw_test,
            test_size=params["preprocessing"]["test_size"],
            random_state=params["base"]["random_state"]
        )

        save_processed_files(splits, output_dir=paths["processed_dir"])
        logger.info("Preprocessing stage completed successfully.")
    except Exception as e:
        logger.error("Preprocessing stage failed: %s", e)
        raise

if __name__ == "__main__":
    main()

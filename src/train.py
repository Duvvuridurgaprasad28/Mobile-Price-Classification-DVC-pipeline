import os
import json
import yaml
import logging
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)

logger = logging.getLogger("train")
logger.setLevel("DEBUG")

console_handler = logging.StreamHandler()
console_handler.setLevel("DEBUG")

file_handler = logging.FileHandler(os.path.join(log_dir, "train.log"), mode="w")
file_handler.setLevel("DEBUG")

formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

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

def build_pipeline(config: dict, params: dict) -> Pipeline:
    skewed_cols = config["features"]["skewed_cols"]
    other_num_cols = config["features"]["other_num_cols"]

    skewed_pipe = Pipeline([
        ("log", FunctionTransformer(np.log1p)),
        ("scaler", StandardScaler())
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("skew_num", skewed_pipe, skewed_cols),
            ("num", StandardScaler(), other_num_cols)
        ],
        remainder="passthrough"
    )

    classifier = LogisticRegression(
        C=params["train"]["C"],
        max_iter=params["train"]["max_iter"],
        random_state=params["base"]["random_state"]
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

def main():
    try:
        config = load_config("config/config.yaml")
        params = load_config("params.yaml")

        paths = config["paths"]

        # ------------------------------------------------------------------
        # Load datasets
        # ------------------------------------------------------------------
        X_train = load_dataset(paths["X_train_path"])
        X_val = load_dataset(paths["X_val_path"])

        y_train = load_dataset(
            paths["y_train_path"]
        ).squeeze()

        y_val = load_dataset(
            paths["y_val_path"]
        ).squeeze()

        logger.info(
            "Train shape: %s | Validation shape: %s",
            X_train.shape,
            X_val.shape
        )

        # ------------------------------------------------------------------
        # Build pipeline
        # ------------------------------------------------------------------
        pipeline = build_pipeline(config, params)

        # ------------------------------------------------------------------
        # Train on train split
        # ------------------------------------------------------------------
        pipeline.fit(X_train, y_train)

        # ------------------------------------------------------------------
        # Validation Predictions
        # ------------------------------------------------------------------
        val_preds = pipeline.predict(X_val)

        os.makedirs(
            paths["train_output_dir"],
            exist_ok=True
        )

        val_out = pd.DataFrame({
            "actual": y_val,
            "predicted": val_preds
        })

        val_out.to_csv(
            paths["train_predictions_path"],
            index=False
        )

        logger.info(
            "Saved validation predictions to %s",
            paths["train_predictions_path"]
        )

        # ------------------------------------------------------------------
        # Validation Metrics
        # ------------------------------------------------------------------
        val_accuracy = accuracy_score(
            y_val,
            val_preds
        )

        report = classification_report(
            y_val,
            val_preds
        )

        cm = confusion_matrix(
            y_val,
            val_preds
        )

        # ------------------------------------------------------------------
        # Create Reports Folder
        # ------------------------------------------------------------------
        os.makedirs(
            paths["reports_dir"],
            exist_ok=True
        )

        # ------------------------------------------------------------------
        # Save Classification Report
        # ------------------------------------------------------------------
        with open(
            paths["classification_report_path"],
            "w"
        ) as f:
            f.write(report)

        logger.info(
            "Classification report saved to %s",
            paths["classification_report_path"]
        )

        # ------------------------------------------------------------------
        # Save Confusion Matrix
        # ------------------------------------------------------------------
        cm_df = pd.DataFrame(cm)

        cm_df.to_csv(
            paths["confusion_matrix_path"],
            index=False
        )

        logger.info(
            "Confusion matrix saved to %s",
            paths["confusion_matrix_path"]
        )

        # ------------------------------------------------------------------
        # 5-Fold Stratified Cross Validation
        # ------------------------------------------------------------------
        X_full = pd.concat(
            [X_train, X_val],
            ignore_index=True
        )

        y_full = pd.concat(
            [y_train, y_val],
            ignore_index=True
        )

        skf = StratifiedKFold(
            n_splits=params["train"]["cv_folds"],
            shuffle=True,
            random_state=params["base"]["random_state"]
        )

        cv_scores = cross_val_score(
            pipeline,
            X_full,
            y_full,
            cv=skf,
            scoring="accuracy",
            n_jobs=-1
        )

        mean_cv = float(
            np.mean(cv_scores)
        )

        std_cv = float(
            np.std(cv_scores)
        )

        logger.info(
            "5-Fold CV Accuracy: %.4f (+/- %.4f)",
            mean_cv,
            std_cv
        )

        # ------------------------------------------------------------------
        # Train Final Model on Full Dataset
        # ------------------------------------------------------------------
        pipeline.fit(
            X_full,
            y_full
        )

        os.makedirs(
            os.path.dirname(paths["model_path"]),
            exist_ok=True
        )

        joblib.dump(
            pipeline,
            paths["model_path"]
        )

        logger.info(
            "Saved model to %s",
            paths["model_path"]
        )

        # ------------------------------------------------------------------
        # Save Metrics JSON
        # ------------------------------------------------------------------
        metrics = {
            "validation_accuracy": round(
                val_accuracy,
                4
            ),
            "mean_cv_accuracy": round(
                mean_cv,
                4
            ),
            "std_cv_accuracy": round(
                std_cv,
                4
            )
        }

        with open(
            paths["metrics_path"],
            "w"
        ) as f:
            json.dump(
                metrics,
                f,
                indent=4
            )

        logger.info(
            "Saved metrics to %s",
            paths["metrics_path"]
        )

    except Exception as e:
        logger.error(
            "Training stage failed: %s",
            e
        )
        raise

if __name__ == "__main__":
    main()

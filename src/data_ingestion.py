# ==============================================================================
# --------------------------------- Data Ingestion -----------------------------
# ==============================================================================

# ----------------------- Importing necessary libraries ------------------------

import os
import yaml
import logging
import pandas as pd

# Ensure the 'logs' directory exists

log_dir = 'logs'
os.makedirs(log_dir, exist_ok=True)

# logging configuration
logger = logging.getLogger('data_ingestion')
logger.setLevel("DEBUG")

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

log_file_path = os.path.join(log_dir, 'data_ingestion.log')
file_handler = logging.FileHandler(log_file_path, mode='w')
file_handler.setLevel('DEBUG')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter) 
file_handler.setFormatter(formatter)
logger.addHandler(console_handler)
logger.addHandler(file_handler)

# -------------------------- loadding the datasets ----------------------------
def load_config(config_path: str) -> dict:
    """
    Loads multiple datasets based on file paths specified in a configuration dictionary.

    Args:
        config (dict): A dictionary containing dataset names and file paths.

    Returns:
        dict: A dictionary with dataset names as keys and pandas DataFrames as values.
    """
    try:
        with open(config_path, "r") as file:
            config = yaml.safe_load(file)
        logger.info(f"Config file loaded successfully: {config_path}")  # ✅ Logging before return
        return config
    except FileNotFoundError:
        logger.error(f"Config file not found: {config_path}")
        raise
    except yaml.YAMLError as e:
        logger.error(f"YAML parsing error: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error while loading config: {e}")
        raise
    
def load_dataset(data_path: str) -> pd.DataFrame:
    """
    Loads multiple datasets based on file paths specified in a YAML configuration file.

    Args:
        config_path (str): Path to the YAML config file containing dataset paths.

    Returns:
        dict: A dictionary with dataset names (like 'train' and 'test') as keys
              and pandas DataFrames as values.
    """
    try:
        df = pd.read_csv(data_path)
        logger.debug("Data loaded from %s", data_path)
        return df
    except FileNotFoundError:
        logger.error("Data file not found: %s", data_path)
        raise
    except pd.errors.ParserError as e:
        logger.error("CSV parsing error: %s", e)
        raise
    except Exception as e:
        logger.error("Unexpected error loading data: %s", e)
        raise
    
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the dataset by removing NaNs and duplicates."""
    try:
        logger.info("Starting data cleaning...")
        df.columns
        initial_shape = df.shape
        df = df.dropna()
        df = df.drop_duplicates()
                
        if df.shape != initial_shape:
            logger.info(f"Rows reduced from {initial_shape[0]} to {df.shape[0]}.")
        else:
            logger.info(f"There are no 'Null values' or no 'Duplicate values' in the dataset and the shape is still same")
        return df 
    except Exception as e:
        logger.error("Unexpected error occurred during Cleaning the data: %s", e)
        raise

def save_data(train_df: pd.DataFrame, test_df: pd.DataFrame, save_path: str) -> None:
    """Save cleaned datasets to specified directory."""
    try:
        os.makedirs(save_path, exist_ok=True)
        train_df.to_csv(os.path.join(save_path, 'train_cleaned.csv'), index=False)
        test_df.to_csv(os.path.join(save_path, 'test_cleaned.csv'), index=False)
        logger.info("Cleaned datasets saved to %s", save_path)
    except Exception as e:
        logger.error("Error saving datasets: %s", e)
        raise
    
def main():
    config_path = "config/config.yaml"  
    config = load_config(config_path)
    
    save_path = "data/data_ingestion"  # saving the processed_data in data folder
    os.makedirs(save_path, exist_ok=True)

    # Load datasets using config values
    try:
        train_df = load_dataset(config["paths"]['train_path'])
        test_df = load_dataset(config["paths"]['test_path'])

        logger.info("Train dataset loaded successfully with shape: %s", train_df.shape)
        logger.info("Test dataset loaded successfully with shape: %s", test_df.shape)
        # Clean both datasets using the same function
        train_df = clean_data(train_df)
        test_df = clean_data(test_df)
        logger.info("Data cleaning completed.")
        # Save cleaned datasets
        save_data(train_df, test_df, save_path)
        logger.info("Cleaned datasets saved successfully!")
        
    except KeyError as e:
        logger.error("Missing expected key in config: %s", e)
    except FileNotFoundError as e:
        logger.error("File not found: %s", e)
    except Exception as e:
        logger.error("Error loading datasets: %s", e)
        raise

if __name__ == "__main__":
    main()
    

        
        



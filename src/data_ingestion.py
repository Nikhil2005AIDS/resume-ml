"""
Step 1: Data Ingestion
- Load dataset from CSV
- Validate schema
- Split into train/test
- Save to data/
"""

import os
import logging
import pandas as pd
from sklearn.model_selection import train_test_split

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = {"Resume_str", "Category"}
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def load_and_validate(csv_path: str) -> pd.DataFrame:
    """Load CSV and validate schema."""
    logger.info(f"Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)
    logger.info(f"Loaded {len(df)} rows, columns: {df.columns.tolist()}")

    # Validate required columns
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Drop rows with null Resume_str or Category
    before = len(df)
    df = df.dropna(subset=["Resume_str", "Category"])
    df = df[df["Resume_str"].str.strip() != ""]
    after = len(df)
    if before != after:
        logger.warning(f"Dropped {before - after} rows with null/empty values.")

    logger.info(f"Dataset validated. {after} usable samples across {df['Category'].nunique()} categories.")
    return df


def split_and_save(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> None:
    """Split dataset into train/test and save to data/."""
    os.makedirs(DATA_DIR, exist_ok=True)

    X = df["Resume_str"]
    y = df["Category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    train_df = pd.DataFrame({"Resume_str": X_train, "Category": y_train})
    test_df = pd.DataFrame({"Resume_str": X_test, "Category": y_test})

    train_path = os.path.join(DATA_DIR, "train.csv")
    test_path = os.path.join(DATA_DIR, "test.csv")

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    logger.info(f"Train set: {len(train_df)} rows → {train_path}")
    logger.info(f"Test  set: {len(test_df)} rows  → {test_path}")


def run_ingestion(csv_path: str) -> None:
    """Full data ingestion pipeline."""
    df = load_and_validate(csv_path)
    split_and_save(df)
    logger.info("✅ Data ingestion complete.")


if __name__ == "__main__":
    import sys

    csv_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(__file__), "..", "Resume.csv"
    )
    run_ingestion(csv_file)

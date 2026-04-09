"""
Step 2: Data Preprocessing
- Lowercase
- Remove punctuation
- Remove stopwords
- Save processed dataset
"""

import os
import re
import logging
import pandas as pd
from typing import List

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

# Minimal stopwords list (avoids nltk dependency; matches README constraints)
STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she",
    "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
    "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
    "these", "those", "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
    "the", "and", "but", "if", "or", "because", "as", "until", "while", "of",
    "at", "by", "for", "with", "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "both",
    "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not",
    "only", "own", "same", "so", "than", "too", "very", "s", "t", "can", "will",
    "just", "don", "should", "now", "d", "ll", "m", "o", "re", "ve", "y",
    "ain", "aren", "couldn", "didn", "doesn", "hadn", "hasn", "haven", "isn",
    "ma", "mightn", "mustn", "needn", "shan", "shouldn", "wasn", "weren",
    "won", "wouldn",
}


def clean_text(text: str) -> str:
    """
    Clean a single resume text:
    1. Lowercase
    2. Remove punctuation & special characters
    3. Remove stopwords
    """
    if not isinstance(text, str):
        return ""

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Remove HTML tags (safety measure)
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove punctuation and non-alpha characters (keep spaces)
    text = re.sub(r"[^a-z\s]", " ", text)

    # Tokenize by whitespace
    tokens = text.split()

    # Remove stopwords and short tokens
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]

    return " ".join(tokens)


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply cleaning to all Resume_str entries."""
    logger.info("Preprocessing resume text...")
    df = df.copy()
    df["cleaned_text"] = df["Resume_str"].apply(clean_text)

    # Drop rows where cleaned_text is empty
    before = len(df)
    df = df[df["cleaned_text"].str.strip() != ""]
    after = len(df)
    if before != after:
        logger.warning(f"Dropped {before - after} rows after cleaning.")

    logger.info(f"Preprocessing complete. {after} samples retained.")
    return df


def run_preprocessing() -> None:
    """Load train/test CSVs, preprocess, and save processed versions."""
    for split in ["train", "test"]:
        path = os.path.join(DATA_DIR, f"{split}.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing {path}. Run data_ingestion.py first.")

        df = pd.read_csv(path)
        df = preprocess_dataframe(df)

        out_path = os.path.join(DATA_DIR, f"{split}_processed.csv")
        df.to_csv(out_path, index=False)
        logger.info(f"Saved preprocessed {split} data → {out_path}")

    logger.info("✅ Preprocessing complete.")


if __name__ == "__main__":
    run_preprocessing()

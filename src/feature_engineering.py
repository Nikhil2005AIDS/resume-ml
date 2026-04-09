"""
Step 3: Feature Engineering
- Apply TF-IDF Vectorizer (max_features=3000, dtype=float32)
- Fit on training data only
- Persist vectorizer.pkl using joblib compression
"""

import os
import logging
import numpy as np
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
VECTORIZER_PATH = os.path.join(MODELS_DIR, "vectorizer.pkl")


def build_vectorizer() -> TfidfVectorizer:
    """Build TF-IDF vectorizer with specified constraints."""
    return TfidfVectorizer(
        max_features=3000,
        dtype=np.float32,
        sublinear_tf=True,       # Apply log normalization
        strip_accents="unicode",
        analyzer="word",
        token_pattern=r"\b[a-z]{2,}\b",
        ngram_range=(1, 2),      # Unigrams + bigrams for richer features
    )


def fit_and_transform(train_texts: pd.Series, test_texts: pd.Series):
    """
    Fit TF-IDF on training data and transform both splits.
    Returns (X_train_tfidf, X_test_tfidf, vectorizer)
    """
    os.makedirs(MODELS_DIR, exist_ok=True)

    vectorizer = build_vectorizer()
    logger.info("Fitting TF-IDF vectorizer on training data...")
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)

    logger.info(f"TF-IDF shape → train: {X_train.shape}, test: {X_test.shape}")
    logger.info(f"Vocabulary size: {len(vectorizer.vocabulary_)}")

    # Save vectorizer with compression
    joblib.dump(vectorizer, VECTORIZER_PATH, compress=3)
    logger.info(f"Vectorizer saved → {VECTORIZER_PATH}")

    return X_train, X_test, vectorizer


def load_vectorizer() -> TfidfVectorizer:
    """Load the persisted vectorizer."""
    if not os.path.exists(VECTORIZER_PATH):
        raise FileNotFoundError(f"Vectorizer not found at {VECTORIZER_PATH}. Run feature_engineering first.")
    return joblib.load(VECTORIZER_PATH)


def run_feature_engineering():
    """Load preprocessed data, fit TF-IDF, and return features."""
    train_df = pd.read_csv(os.path.join(DATA_DIR, "train_processed.csv"))
    test_df = pd.read_csv(os.path.join(DATA_DIR, "test_processed.csv"))

    X_train, X_test, vectorizer = fit_and_transform(
        train_df["cleaned_text"].fillna(""),
        test_df["cleaned_text"].fillna(""),
    )

    y_train = train_df["Category"]
    y_test = test_df["Category"]

    logger.info("✅ Feature engineering complete.")
    return X_train, X_test, y_train, y_test, vectorizer


if __name__ == "__main__":
    run_feature_engineering()

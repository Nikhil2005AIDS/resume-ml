"""
Step 5: Model Evaluation
- Evaluate accuracy and F1
- Generate full classification report
"""

import os
import logging
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

from feature_engineering import load_vectorizer

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "model.pkl")


def load_model():
    """Load trained model from disk."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run train.py first.")
    return joblib.load(MODEL_PATH)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def evaluate(split: str = "test") -> dict:
    """
    Load trained model and vectorizer, evaluate on split.
    Returns dict with accuracy and report.
    """
    path = os.path.join(DATA_DIR, f"{split}_processed.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run preprocessing first.")

    df = pd.read_csv(path)
    X_text = df["cleaned_text"].fillna("")
    y_true = df["Category"]

    vectorizer = load_vectorizer()
    model = load_model()

    X = vectorizer.transform(X_text)
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)

    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, output_dict=True)
    report_str = classification_report(y_true, y_pred)

    logger.info(f"\n{'='*60}")
    logger.info(f"Evaluation on [{split}] set:")
    logger.info(f"Accuracy: {acc:.4f}")
    logger.info(f"\n{report_str}")

    # Save report
    report_df = pd.DataFrame(report).transpose()
    out_path = os.path.join(MODELS_DIR, f"eval_{split}_report.csv")
    report_df.to_csv(out_path)
    logger.info(f"Evaluation report saved → {out_path}")

    return {
        "accuracy": acc,
        "report": report,
        "report_str": report_str,
    }


if __name__ == "__main__":
    result = evaluate("test")
    logger.info(f"✅ Test Accuracy: {result['accuracy']:.4f}")

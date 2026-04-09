"""
Step 4: Model Training
- Train Logistic Regression on TF-IDF features
- Basic hyperparameter tuning
- Save model.pkl with joblib compression
- Integrate MLflow tracking (Step 6)
"""

import os
from pathlib import Path
import logging
import time
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import cross_val_score

from feature_engineering import run_feature_engineering

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_PATH = os.path.join(MODELS_DIR, "model.pkl")

# MLflow tracking URI (local)
MLFLOW_URI = os.path.join(os.path.dirname(__file__), "..", "mlruns")


def train_model(X_train, y_train):
    """Train Logistic Regression classifier with best-found C."""
    logger.info("Searching best C via 3-fold cross-validation...")

    best_c, best_score = 1.0, 0.0
    for c in [0.5, 1.0, 3.0, 5.0, 10.0]:
        model = LogisticRegression(
            C=c,
            max_iter=5000,         # Guarantee convergence
            solver="lbfgs",        # Best for small-medium datasets
            class_weight="balanced",
            random_state=42,
        )
        scores = cross_val_score(model, X_train, y_train, cv=3, scoring="accuracy", n_jobs=-1)
        mean_score = scores.mean()
        logger.info(f"  C={c:<5} → CV accuracy: {mean_score:.4f}")
        if mean_score > best_score:
            best_score, best_c = mean_score, c

    logger.info(f"Best C={best_c} (CV accuracy={best_score:.4f}). Training final model...")
    model = LogisticRegression(
        C=best_c,
        max_iter=5000,
        solver="lbfgs",
        class_weight="balanced",
        random_state=42,
    )
    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start
    logger.info(f"Training complete in {elapsed:.2f}s")
    return model, elapsed, best_c


def save_model(model) -> None:
    """Persist model with joblib compression."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    size_kb = os.path.getsize(MODEL_PATH) / 1024
    logger.info(f"Model saved → {MODEL_PATH} ({size_kb:.1f} KB)")
    if size_kb > 5120:
        logger.warning("⚠️  Model exceeds 5MB constraint! Consider reducing features.")
    else:
        logger.info("✅ Model size within 5MB constraint.")


def load_model():
    """Load the persisted model."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run train.py first.")
    return joblib.load(MODEL_PATH)


def run_training() -> None:
    """Full training pipeline with MLflow tracking."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    # Use pathlib to get a valid file:/// URI — required on Windows
    mlflow_uri = Path(os.path.abspath(MLFLOW_URI)).as_uri()
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment("MicroMatchAI")

    # Step 3: Feature engineering
    X_train, X_test, y_train, y_test, vectorizer = run_feature_engineering()

    with mlflow.start_run(run_name="LogisticRegression"):
        # Train first so best_c is available for logging
        model, train_time, best_c = train_model(X_train, y_train)

        # Log parameters (after training so best_c is known)
        mlflow.log_params({
            "model": "LogisticRegression",
            "C": best_c,
            "max_iter": 5000,
            "solver": "lbfgs",
            "class_weight": "balanced",
            "tfidf_max_features": 3000,
            "tfidf_ngram_range": "(1,2)",
            "test_size": 0.2,
        })

        # Evaluate on test set
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)

        # Log metrics
        mlflow.log_metric("train_time_seconds", round(train_time, 3))
        mlflow.log_metric("test_accuracy", round(acc, 4))
        mlflow.log_metric("macro_f1", round(report["macro avg"]["f1-score"], 4))
        mlflow.log_metric("weighted_f1", round(report["weighted avg"]["f1-score"], 4))

        # Log model artifact
        mlflow.sklearn.log_model(model, "model")

        logger.info(f"Test Accuracy: {acc:.4f}")
        logger.info(f"Macro F1:      {report['macro avg']['f1-score']:.4f}")

        # Save model to disk
        save_model(model)

        # Save classification report as artifact
        report_df = pd.DataFrame(report).transpose()
        report_path = os.path.join(MODELS_DIR, "classification_report.csv")
        report_df.to_csv(report_path)
        mlflow.log_artifact(report_path)

        logger.info(f"MLflow Run ID: {mlflow.active_run().info.run_id}")

    logger.info("✅ Model training complete.")


if __name__ == "__main__":
    run_training()

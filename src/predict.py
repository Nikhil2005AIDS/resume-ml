"""
Step 7: Prediction Module
- Reusable prediction pipeline
- Returns:
  * predicted job role
  * confidence score
  * extracted skills (keyword-based)
"""

import os
import re
import sys
import logging
from typing import List, Dict, Any

import joblib
import numpy as np

# Add src/ to path when called externally
sys.path.insert(0, os.path.dirname(__file__))
from preprocessing import clean_text

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_PATH = os.path.join(MODELS_DIR, "model.pkl")
VECTORIZER_PATH = os.path.join(MODELS_DIR, "vectorizer.pkl")

# Keyword-based skill extraction dictionary (category-aware)
SKILL_KEYWORDS: Dict[str, List[str]] = {
    "python": ["python", "pandas", "numpy", "sklearn", "scikit"],
    "machine learning": ["machine learning", "ml", "deep learning", "neural", "nlp", "tensorflow", "pytorch", "xgboost"],
    "sql": ["sql", "mysql", "postgresql", "sqlite", "nosql", "mongodb"],
    "java": ["java", "spring", "hibernate", "maven", "gradle"],
    "javascript": ["javascript", "js", "react", "angular", "vue", "node", "nodejs", "typescript"],
    "cloud": ["aws", "gcp", "azure", "cloud", "docker", "kubernetes", "terraform"],
    "data analysis": ["data analysis", "analytics", "tableau", "power bi", "excel", "visualization"],
    "project management": ["project management", "agile", "scrum", "kanban", "jira", "confluence"],
    "finance": ["finance", "accounting", "auditing", "budgeting", "financial modeling", "cpa"],
    "hr": ["human resources", "hr", "recruitment", "payroll", "talent acquisition", "hris"],
    "sales": ["sales", "crm", "salesforce", "lead generation", "business development"],
    "marketing": ["marketing", "seo", "sem", "social media", "digital marketing", "content"],
    "healthcare": ["healthcare", "nursing", "clinical", "patient care", "medical", "pharma"],
    "engineering": ["engineering", "autocad", "solidworks", "matlab", "embedded", "circuit"],
    "design": ["design", "photoshop", "illustrator", "figma", "ux", "ui", "graphic design"],
    "communication": ["communication", "presentation", "public speaking", "writing", "reporting"],
    "leadership": ["leadership", "management", "team lead", "director", "strategy", "mentoring"],
    "c++": ["c++", "c plus plus"],
    "r": [" r ", "rstudio", "ggplot", "dplyr"],
    "blockchain": ["blockchain", "ethereum", "solidity", "smart contract"],
    "devops": ["devops", "ci/cd", "jenkins", "ansible", "linux", "bash", "shell"],
}


class ResumePredictor:
    """
    Reusable prediction pipeline for resume → job role matching.
    Lazy-loads model and vectorizer on first use.
    """

    def __init__(self):
        self._model = None
        self._vectorizer = None

    def _load_artifacts(self):
        """Lazy-load model and vectorizer."""
        if self._model is None:
            if not os.path.exists(MODEL_PATH):
                raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
            self._model = joblib.load(MODEL_PATH)
            logger.info("Model loaded.")
        if self._vectorizer is None:
            if not os.path.exists(VECTORIZER_PATH):
                raise FileNotFoundError(f"Vectorizer not found: {VECTORIZER_PATH}")
            self._vectorizer = joblib.load(VECTORIZER_PATH)
            logger.info("Vectorizer loaded.")

    def extract_skills(self, text: str) -> List[str]:
        """Extract skills from raw resume text using keyword matching."""
        text_lower = text.lower()
        found_skills = []
        for skill_name, keywords in SKILL_KEYWORDS.items():
            for kw in keywords:
                # Use word boundary matching
                pattern = r"\b" + re.escape(kw) + r"\b"
                if re.search(pattern, text_lower):
                    found_skills.append(skill_name.title())
                    break
        return sorted(list(set(found_skills)))

    def predict(self, resume_text: str) -> Dict[str, Any]:
        """
        Predict job role from raw resume text.

        Returns:
            dict with keys:
                - predicted_role: str
                - confidence: float (0.0 – 1.0)
                - top_3_roles: list of (role, confidence) tuples
                - extracted_skills: list of str
        """
        self._load_artifacts()

        if not resume_text or not resume_text.strip():
            raise ValueError("Empty resume text provided.")

        # Preprocess
        cleaned = clean_text(resume_text)
        if not cleaned.strip():
            raise ValueError("Resume text is empty after preprocessing.")

        # Vectorize
        X = self._vectorizer.transform([cleaned])

        # Predict
        predicted_role = self._model.predict(X)[0]
        probas = self._model.predict_proba(X)[0]
        classes = self._model.classes_

        # Top-3 predictions
        top3_idx = np.argsort(probas)[::-1][:3]
        top3 = [(classes[i], round(float(probas[i]), 4)) for i in top3_idx]

        # Confidence of top prediction
        confidence = round(float(probas[top3_idx[0]]), 4)

        # Extract skills
        skills = self.extract_skills(resume_text)

        return {
            "predicted_role": predicted_role,
            "confidence": confidence,
            "top_3_roles": top3,
            "extracted_skills": skills,
        }

    def predict_batch(self, resume_texts: List[str]) -> List[Dict[str, Any]]:
        """Predict for a list of resume texts."""
        return [self.predict(text) for text in resume_texts]


# Singleton instance
_predictor = None


def get_predictor() -> ResumePredictor:
    """Return singleton predictor (thread-safe for single-process)."""
    global _predictor
    if _predictor is None:
        _predictor = ResumePredictor()
    return _predictor


if __name__ == "__main__":
    sample = """
    Experienced Data Scientist with 5 years of experience in machine learning and Python.
    Skilled in scikit-learn, TensorFlow, SQL, pandas, and data visualization.
    Led multiple NLP projects and deployed models to AWS cloud infrastructure.
    """
    predictor = get_predictor()
    result = predictor.predict(sample)
    print("Predicted Role:", result["predicted_role"])
    print("Confidence:    ", result["confidence"])
    print("Top 3:         ", result["top_3_roles"])
    print("Skills:        ", result["extracted_skills"])

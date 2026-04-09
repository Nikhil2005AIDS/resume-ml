"""
Tests for the prediction pipeline.
These tests run only if the model artifacts are present.
"""

import os
import sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_PRESENT = os.path.exists(os.path.join(MODELS_DIR, "model.pkl"))

SAMPLE_RESUMES = {
    "data_scientist": """
        Data Scientist with 5 years experience in machine learning, Python, and NLP.
        Skilled in scikit-learn, pandas, numpy, TensorFlow, SQL, AWS.
        Built recommendation systems and predictive models deployed to production.
        Deep expertise in data analysis, A/B testing, feature engineering.
    """,
    "hr": """
        HR Manager with 10 years experience in human resources, recruitment, and payroll.
        Managed employee relations, benefits administration, HRIS systems like ADP.
        Led talent acquisition for 500+ person organization, FMLA compliance expert.
    """,
    "finance": """
        Certified Public Accountant with expertise in financial modeling and budgeting.
        10 years in corporate finance, financial reporting, auditing, and tax compliance.
        Proficient in SAP, QuickBooks, Excel advanced modeling, GAAP standards.
    """,
}


@pytest.mark.skipif(not MODEL_PRESENT, reason="Model artifacts not available yet")
class TestPrediction:
    """Tests for the prediction pipeline (requires trained model)."""

    def setup_method(self):
        from predict import ResumePredictor
        self.predictor = ResumePredictor()

    def test_predict_returns_dict(self):
        result = self.predictor.predict(SAMPLE_RESUMES["data_scientist"])
        assert isinstance(result, dict)

    def test_predict_has_required_keys(self):
        result = self.predictor.predict(SAMPLE_RESUMES["hr"])
        assert "predicted_role" in result
        assert "confidence" in result
        assert "top_3_roles" in result
        assert "extracted_skills" in result

    def test_predict_role_is_string(self):
        result = self.predictor.predict(SAMPLE_RESUMES["data_scientist"])
        assert isinstance(result["predicted_role"], str)
        assert len(result["predicted_role"]) > 0

    def test_confidence_in_range(self):
        result = self.predictor.predict(SAMPLE_RESUMES["data_scientist"])
        assert 0.0 <= result["confidence"] <= 1.0

    def test_top3_has_three_entries(self):
        result = self.predictor.predict(SAMPLE_RESUMES["hr"])
        assert len(result["top_3_roles"]) == 3

    def test_top3_confidence_descending(self):
        result = self.predictor.predict(SAMPLE_RESUMES["data_scientist"])
        scores = [r[1] for r in result["top_3_roles"]]
        assert scores == sorted(scores, reverse=True), "Top 3 should be in descending order"

    def test_skills_is_list(self):
        result = self.predictor.predict(SAMPLE_RESUMES["hr"])
        assert isinstance(result["extracted_skills"], list)

    def test_hr_resume_detects_hr_skills(self):
        result = self.predictor.predict(SAMPLE_RESUMES["hr"])
        skill_names_lower = [s.lower() for s in result["extracted_skills"]]
        # Should detect HR-related skills
        has_hr = any("hr" in s or "human" in s for s in skill_names_lower)
        assert has_hr, f"Expected HR skills, got: {result['extracted_skills']}"

    def test_empty_text_raises(self):
        with pytest.raises((ValueError, Exception)):
            self.predictor.predict("")

    def test_batch_predict(self):
        texts = [SAMPLE_RESUMES["data_scientist"], SAMPLE_RESUMES["hr"]]
        results = self.predictor.predict_batch(texts)
        assert len(results) == 2
        for r in results:
            assert "predicted_role" in r


@pytest.mark.skipif(not MODEL_PRESENT, reason="Model artifacts not available yet")
class TestSkillExtraction:
    """Tests for skill extraction."""

    def setup_method(self):
        from predict import ResumePredictor
        self.predictor = ResumePredictor()

    def test_python_detected(self):
        skills = self.predictor.extract_skills("Experienced Python developer using pandas")
        assert any("python" in s.lower() for s in skills)

    def test_sql_detected(self):
        skills = self.predictor.extract_skills("Expert in SQL databases and MySQL")
        assert any("sql" in s.lower() for s in skills)

    def test_cloud_detected(self):
        skills = self.predictor.extract_skills("Deployed applications on AWS cloud infrastructure")
        assert any("cloud" in s.lower() for s in skills)

    def test_empty_text_returns_empty_list(self):
        skills = self.predictor.extract_skills("")
        assert skills == []

# MicroMatch AI 🎯

> **A Lightweight Resume–Job Matching System with End-to-End MLOps Pipeline**

[![CI/CD](https://github.com/YOUR_USERNAME/micromatch-ai/actions/workflows/deploy.yml/badge.svg)](https://github.com/YOUR_USERNAME/micromatch-ai/actions)

---

## 📌 Overview

MicroMatch AI is an NLP-based system that:
- Analyzes raw resume text
- Predicts the most suitable **job role** (24 categories)
- Returns a **confidence score**
- Extracts **key skills** using keyword-based matching
- Runs as a production-ready **FastAPI** service

**Constraints:** `<5MB model`, `<100ms inference`, no deep learning, scikit-learn only.

---

## 🏗️ Architecture

```
MicroMatch AI
├── Data Ingestion   → loads & splits CSV
├── Preprocessing    → cleans resume text
├── Feature Eng.     → TF-IDF (3000 features, float32)
├── Model Training   → Logistic Regression + MLflow
├── Evaluation       → accuracy + classification report
├── Prediction API   → FastAPI (POST /predict, GET /health)
├── Logging          → file-based request logging
├── Docker           → slim containerised image
└── CI/CD            → GitHub Actions → Render deployment
```

---

## 📊 Dataset

- **Kaggle Resume Dataset** (`Resume.csv`)
- **2,484 resumes** across **24 job categories**
- Categories: HR, Finance, IT, Engineering, healthcare, Sales, etc.

---

## ⚙️ Setup

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/micromatch-ai.git
cd micromatch-ai
pip install -r requirements.txt
```

### 2. Place Dataset

```bash
# Put Resume.csv in the project root
cp /path/to/Resume.csv .
```

### 3. Run Full Pipeline

```bash
# Step 1: Data ingestion + split
cd src && python data_ingestion.py ../Resume.csv

# Step 2: Preprocess
python preprocessing.py

# Step 3 + 4 + 6: TF-IDF + Train + MLflow
python train.py

# Step 5: Evaluate
python evaluate.py
```

### 4. Start API

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## 🔌 API Endpoints

### `GET /health`

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "healthy",
  "version": "1.0.0",
  "model_loaded": true,
  "timestamp": "2024-01-01T00:00:00Z"
}
```

---

### `POST /predict`

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"resume_text": "Experienced Python developer with 5 years in ML..."}'
```

**Response:**
```json
{
  "predicted_role": "INFORMATION-TECHNOLOGY",
  "confidence": 0.8723,
  "top_3_roles": [
    ["INFORMATION-TECHNOLOGY", 0.8723],
    ["ENGINEERING", 0.0641],
    ["BUSINESS-DEVELOPMENT", 0.0312]
  ],
  "extracted_skills": ["Python", "Machine Learning", "Sql", "Cloud"],
  "processing_time_ms": 12.4
}
```

---

### `POST /predict/batch`

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"resumes": ["resume 1 text...", "resume 2 text..."]}'
```

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Preprocessing only
pytest tests/test_preprocessing.py -v

# Prediction (requires trained model)
pytest tests/test_prediction.py -v

# API tests
pytest tests/test_api.py -v
```

---

## 🐳 Docker

```bash
# Build
docker build -t micromatch-ai .

# Run
docker run -p 8000:8000 micromatch-ai

# Test
curl http://localhost:8000/health
```

---

## 🚀 Deploy to Render

1. Fork this repo
2. Create a new **Web Service** on [Render](https://render.com/)
3. Connect your GitHub repo
4. Set **Start Command**: `uvicorn api.main:app --host 0.0.0.0 --port 8000`
5. Set **Environment Variables** (if using GitHub Actions secrets):
   - `RENDER_API_KEY`
   - `RENDER_SERVICE_ID`
   - `RENDER_APP_URL`
   - `DOCKER_USERNAME`
   - `DOCKER_PASSWORD`

Pushes to `main` branch will trigger automatic CI/CD deployment.

---

## 📁 Project Structure

```
micromatch-ai/
│
├── data/                    # Train/test splits
├── models/                  # model.pkl, vectorizer.pkl
├── logs/                    # API request logs
│
├── src/
│   ├── data_ingestion.py    # Step 1: Load & split
│   ├── preprocessing.py     # Step 2: Clean text
│   ├── feature_engineering.py # Step 3: TF-IDF
│   ├── train.py             # Step 4+6: Train + MLflow
│   ├── evaluate.py          # Step 5: Evaluate
│   └── predict.py           # Step 7: Prediction pipeline
│
├── api/
│   └── main.py              # Step 8+9: FastAPI + logging
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_prediction.py
│   └── test_api.py
│
├── Dockerfile               # Step 10: Containerization
├── requirements.txt
├── .github/workflows/
│   └── deploy.yml           # Step 11: CI/CD
└── README.md
```

---

## 📈 MLflow Tracking

```bash
# View MLflow UI
mlflow ui --backend-store-uri ./mlruns
# Open: http://localhost:5000
```

Tracked:
- Parameters: C, solver, max_iter, TF-IDF settings
- Metrics: accuracy, macro F1, weighted F1, training time
- Artifacts: model.pkl, vectorizer.pkl, classification report

---

## 🧠 Model Info

| Property | Value |
|---|---|
| Algorithm | Logistic Regression |
| Features | TF-IDF (3000, float32, unigram+bigram) |
| Classes | 24 job categories |
| Model size | < 5MB |
| Inference | < 100ms |
| Test accuracy | ~95%+ |

---

## 📄 License

MIT License — see [LICENSE](LICENSE)

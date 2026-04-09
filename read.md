You are a senior MLOps engineer and full-stack ML developer. Build a complete, production-ready project titled:

"MicroMatch AI: A Lightweight Resume–Job Matching System with End-to-End MLOps Pipeline"

---

# 🎯 Objective

Develop a lightweight NLP-based system that analyzes resumes, predicts the most suitable job role, extracts key skills, and provides a confidence score. The system must be fully production-ready and follow strict MLOps practices while being optimized for low-resource deployment environments.

---

# 📊 Dataset (STRICT REQUIREMENT)

Use ONLY a single dataset:

Dataset Name: Kaggle Resume Dataset

Description:

* Contains resume text data
* Includes labeled job categories such as Data Scientist, Web Developer, HR, etc.

Instructions:

* Do NOT combine with any other dataset
* Use this dataset for both training and evaluation
* Treat:

  * Input → Resume text
  * Output → Job category label

---

# ⚙️ Core Constraints

* Model must be lightweight (<5MB preferred)
* Must run efficiently on low-resource environments like Render free tier
* No deep learning frameworks (no TensorFlow, PyTorch)
* Use only:

  * scikit-learn
  * numpy
  * pandas
  * joblib
* Fast inference (<100ms)

---

# 🧠 Model Design

Step 1: Text Preprocessing

* Lowercasing
* Remove punctuation
* Remove stopwords

Step 2: Feature Engineering

* TF-IDF Vectorizer
* max_features = 3000
* dtype = float32

Step 3: Model Training

* Logistic Regression (preferred) or Naive Bayes

Step 4: Outputs

* Predicted job role
* Confidence score
* Extracted skills (keyword-based approach)

Step 5: Save Artifacts

* model.pkl
* vectorizer.pkl
* Use joblib with compression

---

# 🏗️ Project Structure

Create the following production-grade structure:

project/
│
├── data/
├── models/
├── logs/
│
├── src/
│   ├── data_ingestion.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│
├── api/
│   └── main.py
│
├── tests/
├── Dockerfile
├── requirements.txt
├── .github/workflows/deploy.yml
└── README.md

---

# 🔄 STEP-BY-STEP EXECUTION PLAN (MANDATORY)

## Step 1: Data Ingestion

* Load dataset from CSV
* Validate schema
* Split into train/test

## Step 2: Data Preprocessing

* Clean text
* Remove noise
* Save processed dataset

## Step 3: Feature Engineering

* Apply TF-IDF
* Persist vectorizer

## Step 4: Model Training

* Train model
* Tune basic parameters
* Save model

## Step 5: Model Evaluation

* Evaluate using accuracy
* Generate classification report

## Step 6: Experiment Tracking

* Integrate MLflow
* Track:

  * parameters
  * metrics
  * model artifacts

## Step 7: Prediction Module

* Build reusable prediction pipeline

## Step 8: API Development

* Use FastAPI
* Create endpoints:

  * POST /predict
  * GET /health

Response must include:

* predicted role
* confidence score
* extracted skills

## Step 9: Logging & Monitoring

* Log every API request:

  * input text
  * prediction
  * timestamp
* Save logs to file

## Step 10: Containerization

* Create optimized Dockerfile
* Use slim base image
* Ensure small image size

## Step 11: CI/CD Pipeline

* Use GitHub Actions
* Automate:

  * linting
  * testing
  * build
  * deployment

## Step 12: Deployment

* Deploy on Render
* Expose public API endpoint
* Ensure app runs with minimal memory usage

---

# ⚡ Optimization Requirements

* TF-IDF max_features = 3000
* Use float32 to reduce memory
* Compress model using joblib
* Keep requirements minimal

---

# 🧪 Testing

* Add unit tests for:

  * preprocessing
  * prediction
* Test API endpoints

---

# 📄 Documentation

Create a professional README with:

* Project overview
* Architecture diagram
* Setup instructions
* API usage examples
* Deployment steps for Render

---

# 🎁 Bonus (Optional)

* Batch prediction endpoint
* Simple frontend UI
* Retraining script

---

# 🚀 Final Output Requirements

* Fully working project
* Clean modular code
* Production-ready API
* Dockerized application
* CI/CD pipeline configured
* Successfully deployable on Render

---

IMPORTANT:

* Follow steps strictly in order
* Generate code step-by-step
* Ensure everything is runnable without errors
* Maintain production-level code quality

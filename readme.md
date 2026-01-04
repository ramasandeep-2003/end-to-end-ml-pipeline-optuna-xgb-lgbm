# Production-Grade Machine Learning Pipeline

This repository implements a **production-oriented machine learning pipeline** with a strong focus on correct evaluation, leakage prevention, reproducibility, and deployment readiness. The project goes beyond notebook experimentation and reflects real-world ML engineering practices.

## Design Overview
- `code.ipynb` acts as the **orchestration layer**:
  - Loads and inspects data
  - Defines numerical and categorical features
  - Runs nested cross-validation
  - Performs Optuna-based hyperparameter tuning
  - Selects the final model configuration

- `helper_func.py` acts as the **execution layer**:
  - Builds preprocessing pipelines
  - Handles missing values and rare categories
  - Encodes categorical features safely
  - Supports XGBoost and LightGBM models
  - Applies early stopping without leakage
  - Produces a deployable model artifact
  - Ensures consistent inference

## Pipeline Highlights
- Unified preprocessing using `ColumnTransformer`
- KNN imputation, robust scaling, polynomial interactions, and PCA
- Rare category grouping and Leave-One-Out encoding
- Isolation Forest–based anomaly filtering
- Nested cross-validation for unbiased evaluation
- Early stopping applied strictly on training data
- Final refit on full training data
- Single, self-contained inference artifact

## Final Output
The pipeline produces a **deterministic, leakage-safe, deployment-ready model artifact** that can be directly used for batch or real-time predictions.

This project demonstrates **machine learning engineering maturity**, emphasizing reliability, correctness, and production readiness over notebook-only modeling.


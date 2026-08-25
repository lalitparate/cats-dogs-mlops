# Cats vs Dogs MLOps Pipeline

## Overview
This project implements an end-to-end MLOps pipeline for binary image classification using the Cats vs Dogs dataset.

## Features
- Git-based source code versioning
- DVC-based dataset versioning
- CNN baseline training with TensorFlow/Keras
- MLflow experiment tracking
- FastAPI inference service
- Docker containerization
- Pytest unit testing
- GitHub Actions CI pipeline
- Docker Compose deployment
- Basic monitoring and logging

## API Endpoints
- `GET /health`
- `GET /metrics`
- `POST /predict`

## Run Training
```bash
python -m src.preprocess
python -m src.train


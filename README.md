# Heart Disease Prediction API (FastAPI + Docker)

## 1. Train the model
Download `heart.csv` from https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset
and place it at `data/heart.csv`, then:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train.py
```
This writes `model/heart_model.joblib` (commit this file so Docker/Render can copy it).

## 2. Run with Docker
```bash
docker-compose build
docker-compose up
```
Swagger UI: http://localhost:8000/docs

## 3. Test
```bash
curl http://localhost:8000/health
curl http://localhost:8000/info
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "age":52,"sex":1,"cp":0,"trestbps":125,"chol":212,"fbs":0,"restecg":1,
  "thalach":168,"exang":0,"oldpeak":1.0,"slope":2,"ca":2,"thal":3}'
```

## 4. Deploy on Render
1. Push this repo to GitHub (including `model/heart_model.joblib`).
2. Render dashboard → New → Web Service → connect the repo.
3. Language: **Docker**; Root Directory: blank (Dockerfile is at root).
4. Health Check Path: `/health`. Create the service.
5. Test: `curl https://<your-service>.onrender.com/health`


## 4. Live Deploy on Render
https://heart-disease-prediction-ve18.onrender.com

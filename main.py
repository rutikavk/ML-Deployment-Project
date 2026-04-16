from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI()

model = joblib.load("model.pkl")

@app.get("/")
def home():
    return {"message": "ML Model API is running 🚀"}

@app.post("/predict")
def predict(age: int, salary: int):
    data = np.array([[age, salary]])
    prediction = model.predict(data)
    return {"prediction": int(prediction[0])}
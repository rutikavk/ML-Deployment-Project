from fastapi import FastAPI
from fastapi.responses import FileResponse
import joblib
import numpy as np

app = FastAPI()

model = joblib.load("model.pkl")

@app.get("/")
def home():
    return FileResponse("index.html")  # 👈 show UI

@app.post("/predict")
def predict(age: int, salary: int):
    data = np.array([[age, salary]])
    prediction = model.predict(data)
    return {"prediction": int(prediction[0])}
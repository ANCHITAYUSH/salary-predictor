from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Salary Predictor API")

model = joblib.load("app/model.pkl")

class SalaryRequest(BaseModel):
    experience: int

@app.get("/")
def home():
    return {
        "status": "Success",
        "message": "Welcome to the Salary Predictor API"
    }

@app.post("/predict")
def predict_salary(request: SalaryRequest):

    if request.experience < 0:
        return {
            "status": "Error",
            "message": "Experience can't be less than 0."
        }
    df = pd.DataFrame([[request.experience]], columns=["experience"])
    
    prediction = model.predict(df)[0]
    
    return {
        "status": "Success",
        "experience": request.experience,
        "predicted_salary": round(float(prediction), 2)
    }

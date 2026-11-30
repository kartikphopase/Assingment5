
from pathlib import Path
import json
import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

# Load trained model and metadata
model = joblib.load(MODEL_DIR / "final_attrition_model.joblib")

with open(MODEL_DIR / "model_metadata.json", "r") as file:
    metadata = json.load(file)

THRESHOLD = float(metadata["threshold"])

app = FastAPI(
    title="Employee Attrition Prediction API",
    description="Predict employee attrition using a trained LDA model.",
    version="1.0.0"
)


# Input schema
class EmployeeData(BaseModel):
    Age: int = Field(ge=18, le=100)
    BusinessTravel: str
    DailyRate: float
    Department: str
    DistanceFromHome: float
    Education: int
    EducationField: str
    EnvironmentSatisfaction: int
    Gender: str
    HourlyRate: float
    JobInvolvement: int
    JobLevel: int
    JobRole: str
    JobSatisfaction: int
    MaritalStatus: str
    MonthlyIncome: float
    MonthlyRate: float
    NumCompaniesWorked: int
    OverTime: str
    PercentSalaryHike: float
    PerformanceRating: int
    RelationshipSatisfaction: int
    StockOptionLevel: int
    TotalWorkingYears: float
    TrainingTimesLastYear: int
    WorkLifeBalance: int
    YearsAtCompany: float
    YearsInCurrentRole: float
    YearsSinceLastPromotion: float
    YearsWithCurrManager: float


@app.get("/")
def home():
    return {
        "message": "Employee Attrition Prediction API",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": metadata["model_name"],
        "threshold": THRESHOLD
    }


@app.post("/predict")
def predict(employee: EmployeeData):
    try:
        employee_df = pd.DataFrame([employee.model_dump()])

        probability = float(
            model.predict_proba(employee_df)[0][1]
        )

        prediction = int(probability >= THRESHOLD)

        return {
            "attrition_prediction": (
                "Yes" if prediction == 1 else "No"
            ),
            "attrition_probability": round(probability, 4),
            "classification_threshold": THRESHOLD,
            "risk_category": (
                "High" if probability >= 0.60
                else "Medium" if probability >= THRESHOLD
                else "Low"
            ),
            "model": metadata["model_name"],
            "note": "This prediction is decision support, not a definitive employee outcome."
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )

import pandas as pd
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, validator
from typing import List
import logging
from pathlib import Path
import pickle
from challenge.model import save_model, load_model, DelayModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
model_path = Path("models/trained_model.pkl")
model = load_model(model_path)

app = FastAPI(
    title="Flight Delay Prediction API",
    description="Predicts flight delays based on flight data.",
    version="1.0.0")


class Flight(BaseModel):
    """
    Schema for a single flight.
    Pydantic automatically validates incoming data.
    """
    OPERA: str          
    TIPOVUELO: str      
    MES: int            
    
    @validator('MES')
    def validate_mes(cls, v):
        """Ensure month is between 1-12"""
        if not 1 <= v <= 12:
            raise ValueError('MES must be between 1 and 12')
        return v
    
    @validator('TIPOVUELO')
    def validate_tipovuelo(cls, v):
        """Ensure flight type is N or I"""
        if v not in ['N', 'I']:
            raise ValueError('TIPOVUELO must be "N" or "I"')
        return v
    
    class Config:
        schema_extra = {
            "example": {
                "OPERA": "Austral",
                "TIPOVUELO": "N",
                "MES": 3
            }
        }

class PredictionRequest(BaseModel):
    """
    Schema for prediction request.
    Contains a list of flights to predict.
    """
    flights: List[Flight]
    
    class Config:
        schema_extra = {
            "example": {
                "flights": [
                    {
                        "OPERA": "Austral",
                        "TIPOVUELO": "N",
                        "MES": 3
                    }
                ]
            }
        }

@app.get("/health", status_code=200)
async def get_health() -> dict:
    """
    Health check endpoint.
    Returns OK if server is running.
    
    Example:
        GET /health
        
        Response:
        {"status": "OK"}
    """
    return {
        "status": "OK"
    }

@app.post("/predict", status_code=200)
async def post_predict(request: PredictionRequest) -> dict:
    """
    Predict flight delays.
    
    Args:
        request: JSON with list of flights
        
    Returns:
        JSON with predictions (0 = no delay, 1 = delay)
        
    Example:
        POST /predict
        {
            "flights": [
                {"OPERA": "Grupo LATAM", "TIPOVUELO": "N", "MES": 3}
            ]
        }
        
        Response:
        {"predict": [0]}
    """
    try:
        flights_data = [flight.dict() for flight in request.flights]
        df = pd.DataFrame(flights_data)
        
        logger.info(f"Predicting for {len(df)} flights")
        features = model._preprocessor.transform(df)
        predictions = model.predict(features)
        
        logger.info(f"Predictions: {predictions}")
        
        return {"predict": predictions}
    
    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )
    
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

if __name__ == "__main__":
    import uvicorn
    # Run: python api.py
    uvicorn.run(app, host="0.0.0.0", port=8000)
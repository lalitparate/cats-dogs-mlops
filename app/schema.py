from pydantic import BaseModel
from typing import Dict


class PredictionResponse(BaseModel):
    label: str
    probabilities: Dict[str, float]


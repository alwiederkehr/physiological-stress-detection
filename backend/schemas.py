"""Input schema: no reference labels are accepted by the inference API."""
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

class Measurement(BaseModel):
    model_config = ConfigDict(extra='forbid')
    timestamp: int = Field(ge=0, strict=True)
    bvp_mean: FiniteFloat
    bvp_std: FiniteFloat = Field(ge=0)
    eda: FiniteFloat
    temperature: FiniteFloat
    acceleration: FiniteFloat = Field(ge=0)

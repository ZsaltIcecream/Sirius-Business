import asyncio
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Path
from pydantic import BaseModel
from classifier import Classifier, NoUsableLightCurve, StarNotFound

WEIGHTS_PATH = os.getenv("MODEL_PATH", "saved_models/best_model.pth")
MODEL_VERSION = os.getenv("MODEL_VERSION", "dev")
REQUEST_TIMEOUT_S = float(os.getenv("REQUEST_TIMEOUT_S", "120"))

class FoldedCurves(BaseModel):
    ls_period: list[float]
    ls_period_x2: list[float]
    bls_period_x2: list[float]

class ClassifyResponse(BaseModel):
    kic_id: int
    label: int
    label_name: str
    confidence: float
    probabilities: dict[str, float]
    model_version: str
    kepmag: float | None = None
    quarter: int | None = None
    ls_period_days: float
    bls_period_days: float
    folded_curves: FoldedCurves

@asynccontextmanager
async def lifespan(app: FastAPI):
    if not hasattr(app.state, "classifier"):
        app.state.classifier = Classifier(WEIGHTS_PATH, model_version=MODEL_VERSION)
    yield

app = FastAPI(title="Sirius Business", description="Kepler light curve classifier", lifespan=lifespan)

@app.get("/health")
def health():
    return {"status": "ok", "model_version": app.state.classifier.model_version}


@app.get("/classify/{kic_id}", response_model=ClassifyResponse)
async def classify(kic_id: int = Path(..., ge=1, le=20_000_000, description="Kepler Input Catalog id")):
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(app.state.classifier.classify, kic_id), timeout=REQUEST_TIMEOUT_S
        )
    except StarNotFound as e:
        raise HTTPException(status_code=404, detail=str(e))
    except NoUsableLightCurve as e:
        raise HTTPException(status_code=422, detail=str(e))
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Light curve fetch/processing timed out")
    except Exception as e:  # MAST outages and similar upstream problems
        raise HTTPException(status_code=502, detail=f"Upstream error: {type(e).__name__}")
from contextlib import asynccontextmanager

from fastapi import Body, FastAPI, HTTPException, Request
from pydantic import BaseModel, StrictFloat, StrictInt

from predict import classify, load_model, validate_pixels


class Prediction(BaseModel):
    digit: int
    probabilities: dict[str, float]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model()
    yield


app = FastAPI(title="Set C Digit Recognition", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ready"}


@app.post("/predict", response_model=Prediction)
def predict(
    request: Request,
    pixels: list[list[StrictInt | StrictFloat]] = Body(
        description="8 rows of 8 grayscale values in the inclusive range 0 to 16."
    ),
):
    try:
        features = validate_pixels(pixels)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return classify(request.app.state.model, features)

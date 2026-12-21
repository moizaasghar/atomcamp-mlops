"""The sentiment API: serves the model version named in release.yaml, straight from the Hugging Face Hub.

Run it on your own computer (from the app folder):
    uvicorn main:app --reload
Then open http://127.0.0.1:8000 (the web page) or http://127.0.0.1:8000/docs (the API)
"""

import io
from pathlib import Path
from urllib.request import urlopen

import joblib
import yaml
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

# Which model is in production
with open(Path(__file__).parent / "release.yaml") as f:
    release = yaml.safe_load(f)

# Download that version of the model once, when the server starts
url = f"https://huggingface.co/{release['model_repo']}/resolve/{release['model_version']}/model.joblib"
model = joblib.load(io.BytesIO(urlopen(url).read()))

app = FastAPI(title="Movie review sentiment")


@app.get("/") # 127.0.0.1:8000/
def page():
    """The web page (index.html)."""
    return FileResponse(Path(__file__).parent / "index.html")


@app.get("/version") # http://127.0.0.1:8000/version
def version():
    """Which model version is in production."""
    return {"model": release["model_repo"], "version": release["model_version"]}


class Review(BaseModel):
    """What /predict receives: {"review": "..."}"""

    review: str


@app.post("/predict")
def predict(body: Review):
    """Is this movie review positive, negative, or neutral (the model is not sure either way)?"""
    positive = float(model.predict_proba([body.review])[0][1])  # the model's probability that the review is positive
    confidence = max(positive, 1 - positive)  # how sure the model is of its answer: from 0.5 to 1

    if confidence < release["neutral_below"]:
        sentiment = "neutral"
    elif positive >= 0.5:
        sentiment = "positive"
    else:
        sentiment = "negative"

    return {
        "review": body.review,
        "sentiment": sentiment,
        "confidence": round(confidence, 3),
        "model_version": release["model_version"],
    }

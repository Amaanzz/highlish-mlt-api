from fastapi import FastAPI
from pydantic import BaseModel
from app.pipeline import HinglishPipeline

app = FastAPI(title="Hinglish Emotion + Sarcasm API ✅")

pipe = HinglishPipeline()

class TextItem(BaseModel):
    text: str

class BatchItem(BaseModel):
    texts: list[str]


@app.get("/")
def home():
    return {"message": "Hinglish MLT API is running ✅"}


@app.post("/predict")
def predict(item: TextItem):
    return pipe.predict_single(item.text)


@app.post("/predict_batch")
def predict_batch(batch: BatchItem):
    return pipe.predict_batch(batch.texts)

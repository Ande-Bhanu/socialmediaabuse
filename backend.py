from fastapi import FastAPI, UploadFile, File, Form
from pydantic import BaseModel
from transformers import pipeline
from PIL import Image
import easyocr
import whisper
import requests
from bs4 import BeautifulSoup
import tempfile
import shutil
from transformers import pipeline


violence_model = pipeline(
    "image-classification",
    model="nateraw/vit-base-beans"
)

translator = pipeline(
    "translation",
    model="Helsinki-NLP/opus-mt-mul-en"
)
# ================= DATABASE =================

from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime
from sqlalchemy.orm import sessionmaker, declarative_base
from datetime import datetime

DATABASE_URL = "sqlite:///./analysis.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()


class AnalysisLog(Base):
    __tablename__ = "analysis_logs"

    id = Column(Integer, primary_key=True, index=True)
    content_type = Column(String)
    toxicity_score = Column(Float)
    spam_score = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)


Base.metadata.create_all(bind=engine)

# ================= FASTAPI =================

app = FastAPI(title="AI Content Risk Analyzer API")

from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

model_name = "unitary/multilingual-toxic-xlm-roberta"

tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    use_fast=False
)

model = AutoModelForSequenceClassification.from_pretrained(model_name)

from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

model_name = "unitary/multilingual-toxic-xlm-roberta"

tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    use_fast=False
)

model = AutoModelForSequenceClassification.from_pretrained(model_name)

toxicity_model = pipeline(
    "text-classification",
    model=model,
    tokenizer=tokenizer
)
spam_model = pipeline("text-classification", model="mrm8488/bert-tiny-finetuned-sms-spam-detection")
whisper_model = whisper.load_model("base")
ocr_reader = easyocr.Reader(['en'])


class TextRequest(BaseModel):
    text: str


# ================= HELPER =================

def save_log(content_type, toxic_score, spam_score):
    db = SessionLocal()
    try:
        log = AnalysisLog(
            content_type=content_type,
            toxicity_score=toxic_score,
            spam_score=spam_score
        )
        db.add(log)
        db.commit()
    finally:
        db.close()


# ================= TEXT =================

@app.post("/analyze-text")
def analyze_text(request: TextRequest):
    original_text = request.text[:512]

    # 🔥 Translate to English
    translated = translator(original_text)[0]["translation_text"]

    toxic = toxicity_model(translated)
    spam = spam_model(translated)

    save_log("text", toxic[0]["score"], spam[0]["score"])

    return {
        "original_text": original_text,
        "translated_text": translated,
        "toxicity": toxic,
        "spam": spam
    }

# ================= URL =================

@app.post("/analyze-url")
def analyze_url(url: str = Form(...)):
    try:
        response = requests.get(url, timeout=10)
        soup = BeautifulSoup(response.text, "html.parser")
        text = soup.get_text()[:512]
    except Exception:
        return {"error": "Failed to fetch URL"}

    toxic = toxicity_model(text)
    spam = spam_model(text)

    save_log("url", toxic[0]["score"], spam[0]["score"])

    return {"toxicity": toxic, "spam": spam}


# ================= IMAGE =================

from PIL import Image
import io

@app.post("/analyze-image")
async def analyze_image(file: UploadFile = File(...)):
    try:
        image = Image.open(file.file).convert("RGB")

        # Run violence detection
        predictions = violence_model(image)

        # Get top prediction
        top_prediction = predictions[0]
        label = top_prediction["label"]
        score = float(top_prediction["score"])

        return {
            "vision_label": label,
            "vision_score": score
        }

    except Exception as e:
        return {"error": str(e)}
# ================= AUDIO =================

@app.post("/analyze-audio")
async def analyze_audio(file: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        path = tmp.name

    result = whisper_model.transcribe(path)
    transcript = result["text"][:512]

    toxic = toxicity_model(transcript)
    spam = spam_model(transcript)

    save_log("audio", toxic[0]["score"], spam[0]["score"])

    return {
        "transcript": transcript,
        "toxicity": toxic,
        "spam": spam
    }


# ================= ADMIN STATS =================

@app.get("/admin-stats")
def get_admin_stats():
    db = SessionLocal()
    try:
        return {
            "text": db.query(AnalysisLog).filter(AnalysisLog.content_type == "text").count(),
            "url": db.query(AnalysisLog).filter(AnalysisLog.content_type == "url").count(),
            "image": db.query(AnalysisLog).filter(AnalysisLog.content_type == "image").count(),
            "audio": db.query(AnalysisLog).filter(AnalysisLog.content_type == "audio").count()
        }
    finally:
        db.close()
import streamlit as st
from transformers import pipeline
import requests
from PIL import Image
from io import BytesIO
import easyocr
from bs4 import BeautifulSoup
import whisper
import tempfile

# -----------------------------
# PAGE CONFIG
# -----------------------------

st.set_page_config(page_title="AI Content Risk Analyzer", layout="centered")

st.title("🛡 AI Multimodal Content Risk Analyzer")
st.write("Analyze Text, Images, Websites and Speech for Toxicity and Spam")

# -----------------------------
# LOAD MODELS
# -----------------------------

@st.cache_resource
def load_toxic_model():
    return pipeline("text-classification", model="unitary/toxic-bert")

@st.cache_resource
def load_spam_model():
    return pipeline("text-classification", model="mrm8488/bert-tiny-finetuned-sms-spam-detection")

@st.cache_resource
def load_ocr():
    return easyocr.Reader(['en'])

@st.cache_resource
def load_speech_model():
    return whisper.load_model("base")

toxic_classifier = load_toxic_model()
spam_classifier = load_spam_model()
reader = load_ocr()
speech_model = load_speech_model()

# -----------------------------
# RISK GAUGE
# -----------------------------

def risk_gauge(score, title):
    if score < 0.4:
        color = "green"
        level = "LOW RISK"
    elif score < 0.7:
        color = "orange"
        level = "MEDIUM RISK"
    else:
        color = "red"
        level = "HIGH RISK"

    st.markdown(f"### {title}")
    st.progress(score)
    st.markdown(
        f"<h3 style='color:{color};'>{level}</h3>",
        unsafe_allow_html=True
    )

# -----------------------------
# TEXT ANALYSIS
# -----------------------------

st.markdown("## 📝 Text Analysis")

text_input = st.text_area("Enter text to analyze:")

if st.button("Analyze Text"):
    if text_input.strip() == "":
        st.warning("Please enter text.")
    else:
        with st.spinner("Analyzing..."):
            toxic_result = toxic_classifier(text_input)[0]
            spam_result = spam_classifier(text_input)[0]

        st.subheader("Toxicity")
        risk_gauge(toxic_result["score"], "Toxicity Risk")

        st.subheader("Spam")
        risk_gauge(spam_result["score"], "Spam Risk")

st.markdown("---")

# -----------------------------
# SMART URL ANALYZER
# -----------------------------

st.markdown("## 🔗 Smart URL Analyzer (Image or Website)")

url_input = st.text_input("Enter Image or Website URL:")

if st.button("Analyze URL"):
    if url_input.strip() == "":
        st.warning("Please enter a URL.")
    else:
        try:
            response = requests.get(url_input, timeout=10)
            content_type = response.headers.get("Content-Type", "")

            # IMAGE CASE
            if "image" in content_type:
                img = Image.open(BytesIO(response.content))
                st.image(img, caption="Fetched Image", use_column_width=True)

                results = reader.readtext(response.content)
                extracted_text = " ".join([res[1] for res in results])

                st.write("Extracted Text:", extracted_text)

                if extracted_text.strip():
                    toxic_result = toxic_classifier(extracted_text)[0]
                    spam_result = spam_classifier(extracted_text)[0]

                    st.subheader("Toxicity")
                    risk_gauge(toxic_result["score"], "Toxicity Risk")

                    st.subheader("Spam")
                    risk_gauge(spam_result["score"], "Spam Risk")

            # WEBSITE CASE
            else:
                soup = BeautifulSoup(response.text, "html.parser")

                for script in soup(["script", "style"]):
                    script.extract()

                page_text = soup.get_text(separator="\n")

                lines = [
                    line.strip()
                    for line in page_text.split("\n")
                    if len(line.strip()) > 30
                ]

                if not lines:
                    st.warning("No readable text found.")
                else:
                    st.subheader("Line-by-Line Spam Detection")

                    for line in lines[:20]:
                        result = spam_classifier(line)[0]
                        label = result["label"]
                        score = result["score"]

                        if label == "LABEL_1" and score > 0.6:
                            st.markdown(
                                f"<div style='color:red;'>🚨 SPAM ({round(score,2)}) — {line}</div>",
                                unsafe_allow_html=True
                            )
                        else:
                            st.markdown(
                                f"<div style='color:green;'>✔ NOT SPAM ({round(score,2)}) — {line}</div>",
                                unsafe_allow_html=True
                            )

        except:
            st.error("Failed to process URL.")

st.markdown("---")

# -----------------------------
# SPEECH ANALYSIS
# -----------------------------

st.markdown("## 🎤 Speech Analysis")

audio_file = st.file_uploader("Upload Audio File (mp3/wav)", type=["mp3", "wav"])
audio_record = st.audio_input("Or Record Live Speech")

def process_audio(file_bytes):
    try:
        # Save audio to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        with st.spinner("Transcribing audio..."):
            result = speech_model.transcribe(tmp_path)

        text = result["text"]

        st.subheader("Transcribed Text")
        st.write(text)

        if text.strip():
            toxic_result = toxic_classifier(text)[0]
            spam_result = spam_classifier(text)[0]

            st.subheader("Toxicity")
            risk_gauge(toxic_result["score"], "Toxicity Risk")

            st.subheader("Spam")
            risk_gauge(spam_result["score"], "Spam Risk")

    except Exception as e:
        st.error(f"Error processing audio: {e}")

# Uploaded Audio
if st.button("Analyze Uploaded Audio"):
    if audio_file is not None:
        process_audio(audio_file.read())
    else:
        st.warning("Please upload an audio file.")

# Live Recording
if st.button("Analyze Live Speech"):
    if audio_record is not None:
        process_audio(audio_record.read())
    else:
        st.warning("Please record speech first.")
st.markdown("---")
st.caption("Models: unitary/toxic-bert | mrm8488-spam | OpenAI Whisper")
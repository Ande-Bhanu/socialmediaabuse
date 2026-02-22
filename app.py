import streamlit as st
from transformers import pipeline
import requests
from PIL import Image
import easyocr
from bs4 import BeautifulSoup
import whisper
import tempfile
import matplotlib.pyplot as plt
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.platypus import Table
from io import BytesIO
BACKEND_URL = "http://127.0.0.1:8000"
# -----------------------------
# PAGE CONFIG
# -----------------------------

st.set_page_config(
    page_title="AI Content Risk Analyzer",
    page_icon="🛡️",
    layout="wide"
)

# -----------------------------
# PREMIUM CSS (Glass + Gradient + Dashboard)
# -----------------------------

st.markdown("""
<style>

/* Background Gradient */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
}

/* Glass Header */
.hero {
    background: rgba(255, 255, 255, 0.08);
    backdrop-filter: blur(12px);
    padding: 40px;
    border-radius: 20px;
    text-align: center;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    margin-bottom: 30px;
}

/* Dashboard Cards */
.dashboard-card {
    background: rgba(255, 255, 255, 0.07);
    backdrop-filter: blur(10px);
    padding: 20px;
    border-radius: 18px;
    text-align: center;
    box-shadow: 0 4px 25px rgba(0,0,0,0.3);
}

/* Section Cards */
.card {
    background: rgba(255,255,255,0.06);
    backdrop-filter: blur(10px);
    padding: 30px;
    border-radius: 20px;
    margin-bottom: 25px;
}

/* Inputs */
.stTextArea textarea, .stTextInput input {
    background-color: rgba(255,255,255,0.08) !important;
    color: white !important;
    border-radius: 12px !important;
}

/* Buttons */
.stButton>button {
    background: linear-gradient(90deg, #8E2DE2, #4A00E0);
    color: white;
    border-radius: 12px;
    height: 3em;
    width: 100%;
    font-weight: bold;
    border: none;
}

.stButton>button:hover {
    background: linear-gradient(90deg, #4A00E0, #8E2DE2);
}

h1, h2, h3 {
    font-weight: 700;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# HERO HEADER
# -----------------------------

st.markdown("""
<div class="hero">
    <h1>🛡️ AI Multimodal Content Risk Analyzer</h1>
    <p>Analyze Text, Images, Websites and Speech for Toxicity and Spam</p>
</div>
""", unsafe_allow_html=True)

# -----------------------------
# LOAD MODELS (UNCHANGED)
# -----------------------------

from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

@st.cache_resource
def load_toxic_model():
    model_name = "unitary/multilingual-toxic-xlm-roberta"

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        use_fast=False
    )

    model = AutoModelForSequenceClassification.from_pretrained(model_name)

    return pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer
    )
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
# DASHBOARD TOP STATS BAR
# -----------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown('<div class="dashboard-card"><h3>Text AI</h3><p>Toxic + Spam Detection</p></div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="dashboard-card"><h3>Vision AI</h3><p>OCR + Image Analysis</p></div>', unsafe_allow_html=True)

with col3:
    st.markdown('<div class="dashboard-card"><h3>Speech AI</h3><p>Whisper Transcription</p></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# -----------------------------
# RISK GAUGE (ANIMATED STYLE)
# -----------------------------

def risk_gauge(score, title):
    percentage = int(score * 100)

    if score < 0.4:
        color = "#00E676"
        level = "LOW RISK"
    elif score < 0.7:
        color = "#FFB300"
        level = "MEDIUM RISK"
    else:
        color = "#FF1744"
        level = "HIGH RISK"

    st.markdown(f"### {title}")
    st.progress(score)
    st.markdown(
        f"<h3 style='color:{color};'>{level} — {percentage}%</h3>",
        unsafe_allow_html=True
    )
def generate_pdf(toxic_score, spam_score):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer)
    elements = []

    styles = getSampleStyleSheet()
    elements.append(Paragraph("AI Content Risk Analysis Report", styles["Heading1"]))
    elements.append(Spacer(1, 12))

    data = [
        ["Metric", "Score"],
        ["Toxicity", f"{round(toxic_score * 100, 2)} %"],
        ["Spam", f"{round(spam_score * 100, 2)} %"],
    ]

    table = Table(data)
    elements.append(table)

    doc.build(elements)
    buffer.seek(0)
    return buffer

# -----------------------------
# SIDEBAR NAVIGATION
# -----------------------------

menu = st.sidebar.radio(
    "Navigation",
["📝 Text Analysis", "🔗 URL Analyzer", "🎤 Speech Analysis", "🖼 Image Analysis"]
)

# -----------------------------
# TEXT ANALYSIS (LOGIC UNCHANGED)
# -----------------------------

if menu == "📝 Text Analysis":

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("## 📝 Text Analysis")

    text_input = st.text_area("Enter text to analyze:")

    if st.button("Analyze Text"):
        if text_input.strip() == "":
            st.warning("Please enter text.")
        else:
            with st.spinner("Analyzing..."):
                response = requests.post(
                    f"{BACKEND_URL}/analyze-text",
                    json={"text": text_input}
                )

                data = response.json()

                toxic_result = data["toxicity"][0]
                spam_result = data["spam"][0]

            col1, col2 = st.columns(2)

            with col1:
                risk_gauge(toxic_result["score"], "Toxicity Risk")

            with col2:
                risk_gauge(spam_result["score"], "Spam Risk")
                # 📊 Confidence Chart
                st.subheader("📊 Confidence Chart")

                fig, ax = plt.subplots()
                ax.bar(["Toxicity", "Spam"], [toxic_result["score"], spam_result["score"]])
                ax.set_ylim(0, 1)
                st.pyplot(fig)

                # 📄 PDF Download
                pdf_buffer = generate_pdf(toxic_result["score"], spam_result["score"])

                st.download_button(
                    label="📄 Download PDF Report",
                    data=pdf_buffer,
                    file_name="risk_report.pdf",
                    mime="application/pdf"
                )

    st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------
# URL ANALYZER (LOGIC UNCHANGED)
# -----------------------------

elif menu == "🔗 URL Analyzer":

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("## 🔗 Smart URL Analyzer")

    url_input = st.text_input("Enter Image or Website URL:")

    if st.button("Analyze URL"):
        if url_input.strip() == "":
            st.warning("Please enter a URL.")
        else:
            try:
                response = requests.get(url_input, timeout=10)
                content_type = response.headers.get("Content-Type", "")

                if "image" in content_type:
                    img = Image.open(BytesIO(response.content))
                    st.image(img, caption="Fetched Image", use_container_width=True)

                    results = reader.readtext(response.content)
                    extracted_text = " ".join([res[1] for res in results])

                    st.write("Extracted Text:", extracted_text)

                    if extracted_text.strip():
                        response = requests.post(
                            f"{BACKEND_URL}/analyze-text",
                            json={"text": extracted_text}
                        )

                        data = response.json()

                        toxic_result = data["toxicity"][0]
                        spam_result = data["spam"][0]

                        col1, col2 = st.columns(2)

                        with col1:
                            risk_gauge(toxic_result["score"], "Toxicity Risk")

                        with col2:
                            risk_gauge(spam_result["score"], "Spam Risk")
                            # 📊 Confidence Chart
                            st.subheader("📊 Confidence Chart")

                            fig, ax = plt.subplots()
                            ax.bar(["Toxicity", "Spam"], [toxic_result["score"], spam_result["score"]])
                            ax.set_ylim(0, 1)
                            st.pyplot(fig)

                            # 📄 PDF Download
                            pdf_buffer = generate_pdf(toxic_result["score"], spam_result["score"])

                            st.download_button(
                                label="📄 Download PDF Report",
                                data=pdf_buffer,
                                file_name="risk_report.pdf",
                                mime="application/pdf"
                            )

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
                            response = requests.post(
                                "http://127.0.0.1:8000/analyze-url",
                                data={"url": url_input}
                            )

                            data = response.json()
                            result = data["spam"][0]
                            label = result["label"]
                            score = result["score"]

                            if label == "LABEL_1" and score > 0.6:
                                st.error(f"🚨 SPAM ({round(score,2)}) — {line}")
                            else:
                                st.success(f"✔ NOT SPAM ({round(score,2)}) — {line}")

            except:
                st.error("Failed to process URL.")

    st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------
# SPEECH ANALYSIS
# -----------------------------
elif menu == "🎤 Speech Analysis":
    st.title("🎤 Speech Analysis")

    audio_file = st.file_uploader("Upload Audio File (mp3/wav)", type=["mp3", "wav"])
    audio_record = st.audio_input("Or Record Live Speech")

    def process_audio(file_bytes):
        try:
            with st.spinner("Transcribing..."):
                response = requests.post(
                    "http://127.0.0.1:8000/analyze-audio",
                    files={"file": file_bytes}
                )

            if response.status_code != 200:
                st.error("Backend Error")
                return

            result = response.json()

            text = result.get("transcript", "")

            st.subheader("Transcribed Text")
            st.write(text)

            if text.strip():
                toxic_result = result["toxicity"][0]
                spam_result = result["spam"][0]

                st.subheader("Toxicity")
                risk_gauge(toxic_result["score"], "Toxicity Risk")

                st.subheader("Spam")
                risk_gauge(spam_result["score"], "Spam Risk")

        except Exception as e:
            st.error(f"Error: {e}")

    if st.button("Analyze Uploaded Audio"):
        if audio_file is not None:
            process_audio(audio_file)
        else:
            st.warning("Upload an audio file.")

    if st.button("Analyze Live Speech"):
        if audio_record is not None:
            process_audio(audio_record)
        else:
            st.warning("Record speech first.")

# -----------------------------
# IMAGE ANALYSIS
# -----------------------------
elif menu == "🖼 Image Analysis":
    st.title("🖼 Image Analysis")

    image_file = st.file_uploader(
        "Upload Image (jpg/png)",
        type=["jpg", "jpeg", "png"]
    )

    if st.button("Analyze Image"):

        if image_file is None:
            st.warning("Please upload an image.")
        else:
            try:
                with st.spinner("Analyzing image..."):

                    response = requests.post(
                        "http://127.0.0.1:8000/analyze-image",
                        files={"file": image_file}
                    )

                if response.status_code != 200:
                    st.error("Backend Error: " + response.text)
                else:
                    result = response.json()

                    st.image(
                        image_file,
                        caption="Uploaded Image",
                        use_container_width=True
                    )

                    # Get backend response
                    label = result.get("vision_label", "Unknown")
                    score = float(result.get("vision_score", 0))

                    st.subheader("Image Classification Result")
                    st.write(f"**Detected Label:** {label}")

                    # Show model confidence
                    st.subheader("Model Confidence")
                    st.progress(score)

                    # 🔥 FIXED RISK LOGIC
                    if label.lower() == "normal":
                        risk_score = 1 - score
                    else:
                        risk_score = score

                    st.subheader("Image Risk Level")
                    risk_gauge(risk_score, "Image Safety Risk")

            except Exception as e:
                st.error(f"Error: {e}")
# -----------------------------
# FOOTER
# -----------------------------

st.markdown("---")
st.caption("Models: unitary/toxic-bert | mrm8488-spam | OpenAI Whisper")
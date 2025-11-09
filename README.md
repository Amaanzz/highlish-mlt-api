Hinglish Emotion + Sarcasm Detection (MLT System, 2025)

Author: Amaanuddin Shaikh

🚀 Project Overview

This repository contains a complete Multilingual Transformer (MLT) system designed for
Emotion Detection + Sarcasm Detection in Hinglish (Hindi–English Code-Mixed) text.

The system uses XLM-RoBERTa transformer models fine-tuned on custom Hinglish datasets created, cleaned, and annotated by the author.

The API is powered by FastAPI and returns:

✅ Emotion Label
✅ Emotion Confidence
✅ Full Emotion Probability Distribution
✅ Sarcasm Label
✅ Sarcasm Confidence
✅ Full Sarcasm Probability Distribution

This makes the system suitable for research, sentiment analytics, social media monitoring, chatbots, and content moderation.

📚 Model Details
✅ Emotion Model

HuggingFace: https://huggingface.co/amaan00z/emotion_xlmr3

Base Model: xlm-roberta-base

Accuracy: 0.9875

F1-Score: 0.9850

Loss: 0.0471

Classes (10):
anger, fear, disgust, sadness, disapproval, surprise, admiration, joy, love, neutral

✅ Sarcasm Model

HuggingFace: https://huggingface.co/amaan00z/sarcasm_xlmr

Base Model: xlm-roberta-base

Accuracy: 0.9498

F1-Score: 0.9546

Loss: 0.1423

Classes (2):
not_sarcastic, sarcastic

📂 Local Model Fallback Logic

The API first attempts to load models locally from:

app/emotion/
app/sarcasm/


If the folders are missing, corrupted, or incomplete →
it automatically downloads from HuggingFace:

amaan00z/emotion_xlmr3
amaan00z/sarcasm_xlmr


This makes the API portable and usable for anyone cloning the repository.

⚙️ Directory Structure
hinghlish-mlt-api/
│
├── app/
│   ├── main.py                → FastAPI Application
│   ├── pipeline.py            → ML Prediction Pipeline
│   ├── emotion/               → Local Emotion Model  (ignored in Git)
│   └── sarcasm/               → Local Sarcasm Model  (ignored in Git)
│
├── requirements.txt
├── README.md
└── .gitignore

💻 Installation
1️⃣ Clone the repository
git clone https://github.com/Amaanzz/hinghlish-mlt-api.git
cd hinghlish-mlt-api

2️⃣ Create virtual env
python -m venv .venv
source .venv/bin/activate   # Linux / Mac
.venv\Scripts\activate      # Windows

3️⃣ Install requirements
pip install -r requirements.txt

🚀 Running the API
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload


Visit Swagger UI:
👉 http://127.0.0.1:8000/docs

✅ API Endpoints
💠 GET / – Health Check

Response:

{ "message": "Hinglish MLT API is running ✅" }

💠 POST /predict – Single Prediction

Body:

{
  "text": "Bhai ye kya bakwaas tha 😡"
}


Response:

{
  "text": "Bhai ye kya bakwaas tha 😡",
  "emotion": "anger",
  "emotion_confidence": 0.9998,
  "emotion_probabilities": {
    "anger": 0.99977,
    "fear": 0.00000,
    "disgust": 0.00002,
    ...
  },
  "sarcasm": "sarcastic",
  "sarcasm_confidence": 0.9637,
  "sarcasm_probabilities": {
    "not_sarcastic": 0.0362,
    "sarcastic": 0.9637
  }
}

💠 POST /predict_batch – Multiple Predictions

Body:

{
  "texts": [
    "Bhai ye kya bakwaas tha",
    "Tu bahut cute lag raha tha"
  ]
}

🧠 How This Model Works

Your pipeline uses:

XLM-RoBERTa encoder

Fine-tuned classification heads

Softmax over logits for probability distribution

Confidence extraction (max softmax value)

Separate heads for sarcasm & emotion

Hinglish tokenizer vocabulary

This is a dual-task architecture executed in a single API call.

🧪 Datasets Used

You uploaded three cleaned datasets on Kaggle:

✅ Hinglish Emotion Dataset (25,689 samples)

✅ Hinglish Sarcasm Dataset (9,594 samples)

✅ MLT Evaluation Dataset (30k samples)

All datasets contain:

english_genz_text   → Hinglish message
emotion             → 1 of 10 emotion classes
sarcasm             → 0/1 label

📌 Why This Project is Unique

✅ First Hinglish MLT pipeline combining Emotion + Sarcasm
✅ Custom Genz-style Hinglish dataset
✅ High accuracy (98% emotion, 95% sarcasm)
✅ Deployable anywhere
✅ Supports confidence + probability distribution
✅ Handles code-mixed Hindi–English dialect

🔮 Future Improvements

Add toxicity detection

Convert to a multi-task shared encoder

Build a Gradio UI

Deploy on HuggingFace Spaces

Add streaming API

Add database logging

🏁 Final Note

This is a research-grade, production-ready Hinglish NLP system created entirely by Amaan Shaikh, including dataset creation, model training, multi-task pipeline design, API engineering, and documentation.

If you use this work, please consider citing the models on HuggingFace.

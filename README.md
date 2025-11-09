Hinglish Multi-Task Transformer (MLT) API
Emotion + Sarcasm Detection for Hinglish Social Media Text (2025)

Author: Amaan Shaikh
Models: XLM-RoBERTa based
API: FastAPI
Status: ✅ Production-Ready

🚀 Overview

This project introduces a multi-task inference pipeline capable of detecting:

✅ Emotion (10-class classification)
✅ Sarcasm (binary classification)
✅ Confidence scores using Softmax
✅ Full probability distributions for research analysis

The system is specifically optimized for Hinglish (Hindi + English code-mixed) Gen-Z style text, collected from social media, WhatsApp chats, YouTube comments, memes, and Indian conversational datasets.

🧠 Model Information
Emotion Model (10 labels)

Trained on 25,689 cleaned Hinglish samples
Labels (sorted by model config):

ID	Emotion
0	anger
1	fear
2	disgust
3	sadness
4	disapproval
5	surprise
6	admiration
7	joy
8	love
9	neutral

✅ Accuracy score: 0.9875
✅ F1-score: 0.9850

Sarcasm Model

Trained on 9,594 refined Hinglish samples

Labels:

0 → not_sarcastic

1 → sarcastic

✅ Accuracy score: 0.9498
✅ F1-score: 0.9546
import os
import torch
import torch.nn.functional as F
import requests
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class HinglishPipeline:
    def __init__(self):

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # ------------------------------------------------------
        # ✅ 1) DEFINE ALL PATHS & URLs
        # ------------------------------------------------------
        self.emo_local = "app/emotion"
        self.sar_local = "app/sarcasm"

        # ✅ Your GitHub raw model folders
        self.github_emo = "https://raw.githubusercontent.com/Amaanzz/highlish-mlt-api/main/app/emotion/"
        self.github_sar = "https://raw.githubusercontent.com/Amaanzz/highlish-mlt-api/main/app/sarcasm/"

        # ✅ Your HuggingFace repos
        self.hf_emo = "amaan00z/emotion_xlmr3"
        self.hf_sar = "amaan00z/sarcasm_xlmr"

        # ------------------------------------------------------
        # ✅ 2) LOAD MODELS (LOCAL → GITHUB → HF)
        # ------------------------------------------------------
        print("\n🔍 Loading Emotion model...")
        self.emo_tok, self.emo_model = self.load_model(
            local_path=self.emo_local,
            github_url=self.github_emo,
            hf_repo=self.hf_emo
        )

        print("\n🔍 Loading Sarcasm model...")
        self.sar_tok, self.sar_model = self.load_model(
            local_path=self.sar_local,
            github_url=self.github_sar,
            hf_repo=self.hf_sar
        )

        # ------------------------------------------------------
        # ✅ 3) FIXED MAPPINGS
        # ------------------------------------------------------
        self.id2emotion = {
            0:"anger", 1:"fear", 2:"disgust", 3:"sadness", 4:"disapproval",
            5:"surprise", 6:"admiration", 7:"joy", 8:"love", 9:"neutral"
        }

        self.id2sarcasm = {0: "not_sarcastic", 1: "sarcastic"}


    # ==========================================================
    # ✅ UNIVERSAL MODEL LOADER FUNCTION
    # ==========================================================
    def load_model(self, local_path, github_url, hf_repo):

        # ------------------------------------------------------
        # ✅ FIRST TRY: LOCAL MODEL
        # ------------------------------------------------------
        if os.path.exists(local_path):
            print(f"✅ Loaded local model: {local_path}")
            tok = AutoTokenizer.from_pretrained(local_path)
            model = AutoModelForSequenceClassification.from_pretrained(local_path).to(self.device)
            return tok, model

        # ------------------------------------------------------
        # ✅ SECOND TRY: DOWNLOAD FROM GITHUB
        # ------------------------------------------------------
        print(f"⚠️ Local model missing, trying GitHub → {github_url}")

        os.makedirs(local_path, exist_ok=True)

        required_files = [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "sentencepiece.bpe.model",
            "model.safetensors"
        ]

        try:
            for f in required_files:
                url = github_url + f
                save_path = os.path.join(local_path, f)

                r = requests.get(url, timeout=15)
                if r.status_code == 200:
                    with open(save_path, "wb") as outfile:
                        outfile.write(r.content)
                else:
                    raise Exception("GitHub download failed")

            print("✅ Successfully downloaded model from GitHub.")

            tok = AutoTokenizer.from_pretrained(local_path)
            model = AutoModelForSequenceClassification.from_pretrained(local_path).to(self.device)
            return tok, model

        except Exception as e:
            print("❌ GitHub model download failed:", e)


        # ------------------------------------------------------
        # ✅ LAST FALLBACK: HUGGINGFACE
        # ------------------------------------------------------
        print(f"⚠️ Loading from HuggingFace → {hf_repo}")
        tok = AutoTokenizer.from_pretrained(hf_repo)
        model = AutoModelForSequenceClassification.from_pretrained(hf_repo).to(self.device)
        return tok, model


    # ==========================================================
    # ✅ EMOTION PREDICTION
    # ==========================================================
    def predict_emotion(self, text):
        inputs = self.emo_tok(text, return_tensors="pt", padding=True, truncation=True).to(self.device)
        logits = self.emo_model(**inputs).logits

        probs = F.softmax(logits, dim=-1)
        pred = int(torch.argmax(probs, dim=-1))
        confidence = float(probs[0][pred])

        return {
            "label": self.id2emotion[pred],
            "confidence": round(confidence, 4),
            "probabilities": {self.id2emotion[i]: float(probs[0][i]) for i in range(len(self.id2emotion))}
        }

    # ==========================================================
    # ✅ SARCASM PREDICTION
    # ==========================================================
    def predict_sarcasm(self, text):
        inputs = self.sar_tok(text, return_tensors="pt", padding=True, truncation=True).to(self.device)
        logits = self.sar_model(**inputs).logits

        probs = F.softmax(logits, dim=-1)
        pred = int(torch.argmax(probs, dim=-1))
        confidence = float(probs[0][pred])

        return {
            "label": self.id2sarcasm[pred],
            "confidence": round(confidence, 4),
            "probabilities": {self.id2sarcasm[i]: float(probs[0][i]) for i in range(len(self.id2sarcasm))}
        }

    # ==========================================================
    # ✅ FINAL OUTPUT FORMAT
    # ==========================================================
    def predict_single(self, text):
        emo = self.predict_emotion(text)
        sar = self.predict_sarcasm(text)

        return {
            "text": text,
            "emotion": emo["label"],
            "emotion_confidence": emo["confidence"],
            "emotion_probabilities": emo["probabilities"],
            "sarcasm": sar["label"],
            "sarcasm_confidence": sar["confidence"],
            "sarcasm_probabilities": sar["probabilities"]
        }

    # ==========================================================
    # ✅ BATCH PREDICTION
    # ==========================================================
    def predict_batch(self, texts):
        return [self.predict_single(t) for t in texts]

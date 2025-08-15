from transformers import pipeline
from dataclasses import dataclass
from typing import Tuple
from config import CFG

HEALTH_ALERT_KEYWORDS = [
    "chest pain", "shortness of breath", "suicidal", "severe bleeding",
    "loss of consciousness", "overdose", "allergic reaction",
    "severe burn", "severe pain", "stroke", "heart attack"
]

@dataclass
class Signals:
    sentiment_label: str
    sentiment_score: float
    emotion_label: str
    emotion_score: float
    escalation_risk: float
    safety_alert: bool

class SentimentEmotion:
    def __init__(self):
        self.sentiment = pipeline("sentiment-analysis", model=CFG.sentiment_model)
        self.emotion = pipeline("text-classification", model=CFG.emotion_model, return_all_scores=True)

    def analyze(self, text: str) -> Tuple[str, float, str, float, bool]:
        s = self.sentiment(text)[0]
        e = self.emotion(text)[0]  # list of dicts
        emo = max(e, key=lambda x: x["score"])
        safety_flag = any(kw in text.lower() for kw in HEALTH_ALERT_KEYWORDS)
        return s["label"], float(s["score"]), emo["label"], float(emo["score"]), safety_flag

def escalation_score(sentiment_label: str, sentiment_score: float,
                     emotion_label: str, emotion_score: float,
                     prior_escalations: int = 0, safety_flag: bool = False) -> float:
    base = 0.2
    if sentiment_label.lower().startswith("neg"):
        base += 0.4 * sentiment_score
    if emotion_label.lower() in {"anger", "fear", "sadness", "disgust"}:
        base += 0.3 * emotion_score
    base += min(0.2, 0.05 * prior_escalations)
    if safety_flag:
        base = max(base, 0.85)  # auto-escalate for safety cases
    return max(0.0, min(1.0, base))

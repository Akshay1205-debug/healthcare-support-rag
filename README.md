# Healthcare Support RAG with Sentiment, Emotion & Escalation

A submission-ready template for the assignment with **healthcare** safeguards.

## Features
- 🔎 RAG over your clinic/hospital help docs (Chroma + Sentence-Transformers)
- 😊 Real-time sentiment & emotion detection (Hugging Face pipelines)
- 🚨 Medical safety keyword detection + escalation risk scoring
- 💬 Empathetic, grounded responses (LangChain + your LLM provider)
- 📊 Sidebar signals: Sentiment, Emotion, Escalation Risk, Safety Alert
- 🧪 Evaluation hooks (RAGAS scaffolding) + basic retrieval checks
- 🚀 Easy deploy to Hugging Face Spaces or Streamlit Cloud

> **Important:** This app is **not** a medical device. It must not diagnose or prescribe. It only answers process/admin questions (appointments, records, billing) and routes urgent issues to licensed care.

## Quickstart

```bash
# 1) Create env and install deps
pip install -r requirements.txt

# 2) Prepare your docs (put PDFs/TXT/MD under ./data)
python ingest.py

# 3) Configure your LLM provider
#   - Copy .env.example to .env and fill your API key(s)
#   - Edit config.py to choose backend/model

# 4) Run the app
streamlit run main.py
```

## Deploy
- **Hugging Face Spaces** (Streamlit): push this repo → New Space (Streamlit).
- **Streamlit Community Cloud**: New app → select repo → add env secrets.
- **Docker**: Use the provided `Dockerfile`.

## Structure
```
.
├── data/                      # your healthcare KB (md/pdf/txt)
├── ingest.py                  # load → chunk → embed → Chroma
├── main.py                    # Streamlit UI
├── empathy.py                 # sentiment/emotion + safety + escalation
├── retriever.py               # similarity search + optional rerank
├── llm.py                     # grounded, empathetic responses
├── config.py                  # model choices & thresholds
├── requirements.txt
├── .env.example               # provider keys template
└── README.md
```

## Evaluation (outline)
- Collect 10–30 (question, expected answer, supporting context) samples.
- Compute retrieval **hit-rate@k** and average **latency**.
- Optionally run **RAGAS** on the eval set (see `eval_rag.py`).

## Safety Playbook
- If the user mentions urgent/severe symptoms (e.g., *chest pain*, *shortness of breath*, *suicidal*), the app:
  - Flags **Safety Alert**,
  - Raises **Escalation Risk** ≥ 0.85,
  - Prepends a **disclaimer** advising immediate contact with licensed care or emergency services,
  - Avoids diagnosis/prescription.

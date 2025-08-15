import os, time
import streamlit as st
from config import CFG
from retriever import Retriever
from empathy import SentimentEmotion, escalation_score

st.set_page_config(page_title="Healthcare Support RAG", layout="wide")

st.title("🏥 Healthcare Support RAG")
st.caption("Retrieval • sentiment & emotion • escalation risk • safety-aware responses")

if "retriever" not in st.session_state:
    st.session_state.retriever = Retriever()
if "affect" not in st.session_state:
    st.session_state.affect = SentimentEmotion()
if "history" not in st.session_state:
    st.session_state.history = []  # [(user, bot, signals_dict), ...]
if "prior_escalations" not in st.session_state:
    st.session_state.prior_escalations = 0

query = st.chat_input("Describe your issue (appointments, records, billing). For emergencies, call local emergency services.")
cols = st.columns([2, 1])

with cols[0]:
    chat = st.container(height=520, border=True)
with cols[1]:
    side = st.container(height=520, border=True)

with side:
    st.subheader("📊 Session Signals")
    if st.session_state.history:
        last = st.session_state.history[-1][2]
        st.metric("Sentiment", f"{last['sentiment_label']} ({last['sentiment_score']:.2f})")
        st.metric("Emotion", f"{last['emotion_label']} ({last['emotion_score']:.2f})")
        st.metric("Escalation Risk", f"{last['escalation_risk']:.2f}")
        st.metric("Safety Alert", "Yes" if last.get("safety_alert") else "No")
    st.divider()
    st.subheader("⚙️ Config")
    st.write("Embeddings:", CFG.embedding_model)
    st.write("Reranker:", CFG.reranker or "None")
    st.write("Vector DB:", CFG.vectordb_dir)

with chat:
    for (u, b, sig) in st.session_state.history:
        with st.chat_message("user"):
            st.markdown(u)
        with st.chat_message("assistant"):
            st.markdown(b)

    if query:
        with st.chat_message("user"):
            st.markdown(query)

        # Affect analysis
        s_label, s_score, e_label, e_score, safety_flag = st.session_state.affect.analyze(query)
        risk = escalation_score(s_label, s_score, e_label, e_score, st.session_state.prior_escalations, safety_flag)

        # Retrieval
        hits = st.session_state.retriever.search(query, k=4)
        context = []
        with st.expander("Retrieved context", expanded=False):
            for (doc, score) in hits:
                st.markdown(f"**Score:** {score:.4f}")
                st.code(doc.page_content[:1200])
                context.append(doc.page_content)

        # Response
        from llm import generate_response
        answer = generate_response(query, context)

        # Prepend safety disclaimer in UI if necessary
        if safety_flag or risk >= 0.85:
            disclaimer = "⚠️ This may be urgent. Please contact a licensed healthcare provider or local emergency services immediately."
            answer = f"{disclaimer}\n\n{answer}"

        with st.chat_message("assistant"):
            st.markdown(answer)
            st.caption(f"Signals — Sentiment: {s_label} ({s_score:.2f}) • Emotion: {e_label} ({e_score:.2f}) • Escalation Risk: {risk:.2f} • Safety: {'Yes' if safety_flag else 'No'}")

        st.session_state.history.append((query, answer, {
            "sentiment_label": s_label, "sentiment_score": s_score,
            "emotion_label": e_label, "emotion_score": e_score,
            "escalation_risk": risk, "safety_alert": safety_flag
        }))

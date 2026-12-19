import json
import pandas as pd
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer_question, build_chunks


@st.cache_resource
def load_resources():
    with open("outputs/rag_choice.json", encoding="utf-8") as f:
        choice = json.load(f)
    kb_df = pd.read_csv("data/kb_articles.csv")
    chunks = build_chunks(kb_df, choice["strategy"])
    return chunks, choice


st.title("Airtel Care Assistant Console")

if "history" not in st.session_state:
    st.session_state.history = []

chunks, choice = load_resources()
question = st.text_input("Ask the care desk", key="question")

if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        msg = f"Blocked: {decision}"
        st.warning(msg)
        st.session_state.history.append({"question": question, "outcome": msg})
    else:
        ans, _ = answer_question(question, chunks, k=choice["k"], threshold=choice["threshold"])
        if ans in (FALLBACK, REFUSAL):
            st.error(ans)
        else:
            st.success(ans)
        st.session_state.history.append({"question": question, "outcome": ans})

for item in st.session_state.history:
    st.sidebar.markdown(f"**Q:** {item['question']}\n\n**A:** {item['outcome']}")
    st.sidebar.divider()
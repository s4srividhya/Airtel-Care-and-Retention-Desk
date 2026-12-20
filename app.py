"""Part E4: the care console. Run from the repository root:  streamlit run app.py"""
import json

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer, build_store


@st.cache_resource
def load_assistant():
    """Read the chosen configuration and build the chunk store once, not on every click."""
    with open("outputs/rag_choice.json", encoding="utf-8") as f:
        choice = json.load(f)
    return choice, build_store(choice["strategy"])


def respond(question):
    """Guard first, then answer. Returns (outcome, text to show)."""
    decision = guard(question)
    if decision != "allow":
        return "blocked", f"Blocked: {decision}"
    choice, store = load_assistant()
    reply = answer(question, store, choice["k"], choice["threshold"])
    return ("refused" if reply in (FALLBACK, REFUSAL) else "answered"), reply


if "history" not in st.session_state:
    st.session_state.history = []

st.title("Airtel Care Desk")
st.caption("Answers come only from the help-centre articles. All data is synthetic.")

question = st.text_input("Ask the care desk", key="question")
if st.button("Ask", key="ask"):
    outcome, text = respond(question)
    if outcome == "blocked":
        st.warning(text)
    elif outcome == "refused":
        st.error(text)
    else:
        st.success(text)
    st.session_state.history.append({"question": question, "outcome": outcome, "text": text})

st.sidebar.header("History")
for item in reversed(st.session_state.history):  # newest first
    st.sidebar.markdown(f"**{item['question'].strip() or '(empty)'}**")
    st.sidebar.markdown(f"{item['outcome']}: {item['text']}")
    st.sidebar.divider()

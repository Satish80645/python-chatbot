import streamlit as st
from chatbot import reply

st.title("Python Q&A Chatbot")

if "chat" not in st.session_state:
    st.session_state.chat = [("assistant", "Hi! Ask me a Python question.")]

question = st.chat_input("Type your question")
if question:
    answer, _ = reply(question)
    st.session_state.chat += [("user", question), ("assistant", answer)]

for role, message in st.session_state.chat:
    st.chat_message(role).markdown(message)
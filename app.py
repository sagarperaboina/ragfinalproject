import streamlit as st
from rag_utils import set_hf_token, retrieve_and_generate

# ---- CONFIG ----
DEFAULT_HF_TOKEN = ""  # <- Put your default HF token here

# Page Config
st.set_page_config(page_title="PDF Q&A Chatbot", page_icon="📚", layout="wide")

# ---- Token Handling ----
if "hf_token" not in st.session_state:
    st.session_state.hf_token = DEFAULT_HF_TOKEN  # start with default token
    set_hf_token(DEFAULT_HF_TOKEN)

# Sidebar: HF Token Input
with st.sidebar:
    st.markdown("### 🔑 Hugging Face API Key")
    hf_token_input = st.text_input(
        "Enter your Hugging Face token:",
        type="password",
        placeholder="Leave empty to use default"
    )

    if hf_token_input:
        st.session_state.hf_token = hf_token_input
        set_hf_token(hf_token_input)
        st.success("✅ Your token is now active!")

    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

# Custom CSS (ChatGPT-like Dark Theme)
st.markdown("""
    <style>
        .chat-container {
            max-height: 70vh;
            overflow-y: auto;
            padding: 1rem;
            border: 1px solid #2d2d2d;
            border-radius: 12px;
            background-color: #1e1e1e;
            font-family: "Segoe UI", sans-serif;
        }
        .chat-bubble {
            display: inline-block;
            padding: 12px 16px;
            margin: 8px 0;
            border-radius: 14px;
            max-width: 75%;
            word-wrap: break-word;
            white-space: pre-wrap;
            font-size: 1rem;
            line-height: 1.5;
        }
        .user-bubble {
            background: #0b93f6;
            color: white;
            margin-left: auto;
            text-align: right;
        }
        .bot-bubble {
            background: #2f2f2f;
            color: #f1f1f1;
            margin-right: auto;
            text-align: left;
        }
        .role-label {
            font-size: 0.8rem;
            color: #bbb;
            margin-bottom: -4px;
        }
        .user-label::before { content: "👤 "; }
        .bot-label::before { content: "🤖 "; }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown("## 📚 PDF Question Answering Chatbot")
st.write("Upload PDFs into `docs/`, run `python run_once.py`, then ask your questions below.")

# Session state for chat
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Chat container
st.markdown("""
    <h3 style='margin-bottom: 10px; color: white;'>💬 Chat</h3>
""", unsafe_allow_html=True)

chat_placeholder = st.container()

with chat_placeholder:
    st.markdown("<div class='chat-container'>", unsafe_allow_html=True)
    for role, msg in st.session_state.chat_history:
        bubble_class = "user-bubble" if role == "user" else "bot-bubble"
        role_class = "user-label" if role == "user" else "bot-label"
        st.markdown(
            f"<div class='role-label {role_class}'>{'You' if role == 'user' else 'Bot'}</div>"
            f"<div class='chat-bubble {bubble_class}'>{msg}</div>",
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)

# Input box (ChatGPT-like bottom input)
query = st.chat_input("Type your question...")

if query:
    st.session_state.chat_history.append(("user", query))

    with st.spinner("🤔 Thinking..."):
        # always use current session token (default or user-provided)
        set_hf_token(st.session_state.hf_token)
        answer = retrieve_and_generate(query)

    st.session_state.chat_history.append(("bot", answer))
    st.rerun()

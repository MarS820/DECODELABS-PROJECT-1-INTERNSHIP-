"""
Groq Streaming Chat — Streamlit app
------------------------------------
A conversational terminal-in-the-browser that talks to a frontier Groq model,
streams the reply token-by-token, and keeps per-session chat history with a
sidebar + "New chat" button.

Run:
    pip install -r requirements.txt
    streamlit run groq_chat_app.py

Auth:
    Paste your Groq API key in the sidebar (kept only in Streamlit's
    in-memory session_state — never written to disk), OR set it once via
    environment variable before launching:
        export GROQ_API_KEY="gsk_..."
"""

import os
import time
import uuid
from dotenv import load_dotenv
import streamlit as st
from groq import Groq, APIStatusError

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
load_dotenv()  # Load .env file if present
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
AVAILABLE_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "deepseek-r1-distill-llama-70b",
    "mixtral-8x7b-32768",
]

st.set_page_config(
    page_title="Chat Buddy",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Styling — dark, terminal-flavored, minimal
# --------------------------------------------------------------------------

st.markdown(
    """
    <style>
    :root {
        --accent: #2DD4BF;
        --accent-2: #7C3AED;
        --accent-3: #F472B6;
        --bg-deep: #060810;

    }
    .stApp { background-color: var(--bg-deep); }
    
        /* Animated aurora blobs drifting behind the content */
    .bg-blobs {
        position: fixed;
        inset: 0;
        overflow: hidden;
        z-index: 0;
        pointer-events: none;
    }
    .bg-blobs .blob {
        position: absolute;
        border-radius: 50%;
        filter: blur(90px);
        opacity: 0.4;
    }
    .bg-blobs .blob1 {
        width: 440px; height: 440px;
        background: radial-gradient(circle at 30% 30%, var(--accent), transparent 70%);
        top: -120px; left: -120px;
        animation: floatA 20s ease-in-out infinite;
    }
    .bg-blobs .blob2 {
        width: 400px; height: 400px;
        background: radial-gradient(circle at 70% 70%, var(--accent-2), transparent 70%);
        bottom: -140px; right: -100px;
        animation: floatB 24s ease-in-out infinite;
    }
    .bg-blobs .blob3 {
        width: 320px; height: 320px;
        background: radial-gradient(circle, var(--accent-3), transparent 70%);
        top: 38%; left: 58%;
        animation: floatC 28s ease-in-out infinite;
    }
    @keyframes floatA {
        0%, 100% { transform: translate(0, 0) scale(1); }
        50% { transform: translate(70px, 50px) scale(1.12); }
    }
    @keyframes floatB {
        0%, 100% { transform: translate(0, 0) scale(1); }
        50% { transform: translate(-60px, -40px) scale(1.08); }
    }
    @keyframes floatC {
        0%, 100% { transform: translate(0, 0) scale(1); }
        50% { transform: translate(-50px, 60px) scale(1.15); }
    }
 
    /* Keep real content above the blobs */
    section.main > div.block-container {
        position: relative;
        z-index: 1;
    }

        section[data-testid="stSidebar"] {
        background-color: rgba(19, 24, 38, 0.85);
        backdrop-filter: blur(14px);
        border-right: 1px solid rgba(255,255,255,0.06);
        z-index: 2;
    }
    section[data-testid="stSidebar"] .stButton button {
        width: 100%;
        text-align: left;
        border-radius: 999px;
        border: 1px solid transparent;
        background: rgba(255,255,255,0.04);
        color: #C7CDDA;
        font-size: 13px;
        padding: 9px 16px;
        transition: all 0.15s ease;
    }
    section[data-testid="stSidebar"] .stButton button:hover {
        background: rgba(45, 212, 191, 0.12);
        border-color: rgba(45, 212, 191, 0.4);
        color: #fff;
        transform: translateX(2px);
    }
 
    /* Bubbly chat messages */
    div[data-testid="stChatMessage"] {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 22px;
        padding: 14px 18px;
        margin-bottom: 4px;
        box-shadow: 0 4px 24px rgba(0,0,0,0.25);
    }
 
    /* Bubbly chat input */
    div[data-testid="stChatInput"] {
        border-radius: 999px !important;
    }
    div[data-testid="stChatInput"] textarea {
        border-radius: 999px !important;
    }
 
    .new-chat-btn button {
        background: linear-gradient(135deg, var(--accent), var(--accent-2)) !important;
        color: #06110F !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 999px !important;
        box-shadow: 0 4px 18px rgba(45, 212, 191, 0.35);
    }
    .new-chat-btn button:hover {
        filter: brightness(1.1);
        transform: translateY(-1px);
        color: #06110F !important;
    }
 
    .stSelectbox > div > div {
        border-radius: 16px !important;
    }
 
    .speed-caption {
        font-family: 'JetBrains Mono', monospace;
        font-size: 11.5px;
        color: var(--accent);
        opacity: 0.9;
    }
 
    .app-header {
        font-family: 'JetBrains Mono', monospace;
        font-size: 13px;
        letter-spacing: 0.04em;
        background: linear-gradient(90deg, var(--accent), var(--accent-3));
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
        font-weight: 700;
        padding-bottom: 2px;
    }
    .app-subheader {
        font-size: 11px;
        color: #5B6478;
        letter-spacing: 0.03em;
        text-transform: uppercase;
    }
    </style>
 
    <div class="bg-blobs">
        <div class="blob blob1"></div>
        <div class="blob blob2"></div>
        <div class="blob blob3"></div>
    </div>
    """,
    unsafe_allow_html=True,
)
 

# --------------------------------------------------------------------------
# Session state — the in-memory store
# --------------------------------------------------------------------------
# st.session_state persists for the lifetime of a browser tab/session and is
# exactly the "active in-memory list" the app needs: every chat is a dict
# with its own message history, and every turn appends to that list before
# it's sent back to Groq as the messages payload.

def init_state():
    if "chats" not in st.session_state:
        st.session_state.chats = {}          # {chat_id: {"title": str, "messages": [...]}}
    if "current_chat_id" not in st.session_state:
        new_chat()
    if "api_key" not in st.session_state:
        st.session_state.api_key = GROQ_API_KEY
    if "model" not in st.session_state:
        st.session_state.model = AVAILABLE_MODELS[0]


def new_chat():
    chat_id = str(uuid.uuid4())[:8]
    st.session_state.chats[chat_id] = {"title": "New chat", "messages": []}
    st.session_state.current_chat_id = chat_id


def delete_chat(chat_id: str):
    st.session_state.chats.pop(chat_id, None)
    if st.session_state.current_chat_id == chat_id:
        if st.session_state.chats:
            st.session_state.current_chat_id = next(iter(st.session_state.chats))
        else:
            new_chat()


def current_chat():
    return st.session_state.chats[st.session_state.current_chat_id]

def all_chats_history():
    history = []
    for c in st.session_state.chats.values():
        history.extend(c["messages"])
    return history

init_state()

# --------------------------------------------------------------------------
# Sidebar — model + key controls, new chat, chat history list
# --------------------------------------------------------------------------

with st.sidebar:
    st.markdown('<div class="app-header">groq://</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-subheader">chat console</div>', unsafe_allow_html=True)
    st.write("")

    st.markdown('<div class="new-chat-btn">', unsafe_allow_html=True)
    if st.button("＋ New chat", key="new_chat_btn", use_container_width=True):
        new_chat()
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    with st.expander("Settings", expanded=not bool(st.session_state.api_key)):
        st.session_state.model = st.selectbox(
            "Model", AVAILABLE_MODELS,
            index=AVAILABLE_MODELS.index(st.session_state.model),
        )
        st.caption("choose desired model")        

    st.write("")
    st.caption(f"{len(st.session_state.chats)} chat(s) this session")

    for chat_id, chat in list(st.session_state.chats.items()):
        cols = st.columns([5, 1])
        is_active = chat_id == st.session_state.current_chat_id
        label = ("▸ " if is_active else "") + chat["title"]
        with cols[0]:
            if st.button(label, key=f"select_{chat_id}", use_container_width=True):
                st.session_state.current_chat_id = chat_id
                st.rerun()
        with cols[1]:
            if st.button("🗑", key=f"del_{chat_id}", use_container_width=True):
                delete_chat(chat_id)
                st.rerun()

# --------------------------------------------------------------------------
# Main chat area
# --------------------------------------------------------------------------

chat = current_chat()

st.markdown(f"### {chat['title']}")
st.caption(f"model: `{st.session_state.model}`  ·  {len(chat['messages'])} messages in context")

for msg in chat["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("Message the model…")

if user_input:
    if not st.session_state.api_key:
        st.error("Set your Groq API key in the sidebar first.")
        st.stop()

    # 1) Append the user turn to the in-memory history
    chat["messages"].append({"role": "user", "content": user_input})
    if len(chat["messages"]) == 1:
        chat["title"] = (user_input[:42] + "…") if len(user_input) > 42 else user_input

    with st.chat_message("user"):
        st.markdown(user_input)

    # 2) Call Groq with the *full* running history so context is preserved,
    #    streaming the response back token-by-token.
    client = Groq(api_key=st.session_state.api_key)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        speed_placeholder = st.empty()
        full_reply = ""
        token_count = 0
        start = time.time()

        try:
            stream = client.chat.completions.create(
                model=st.session_state.model,
                messages=[{"role": m["role"], "content": m["content"]} for m in all_chats_history()],
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    full_reply += delta
                    token_count += max(1, len(delta.split()))
                    placeholder.markdown(full_reply + "▌")
                    elapsed = time.time() - start
                    if elapsed > 0.15:
                        speed_placeholder.markdown(
                            f'<span class="speed-caption">{token_count / elapsed:.0f} tok/s</span>',
                            unsafe_allow_html=True,
                        )
            placeholder.markdown(full_reply)
            elapsed = time.time() - start
            speed_placeholder.markdown(
                f'<span class="speed-caption">done · {elapsed:.1f}s · '
                f'{token_count / elapsed if elapsed else 0:.0f} tok/s avg</span>',
                unsafe_allow_html=True,
            )

        except APIStatusError as e:
            full_reply = f"Groq API error ({e.status_code}): {e.message}"
            placeholder.error(full_reply)
        except Exception as e:
            full_reply = f"Error: {e}"
            placeholder.error(full_reply)

    # 3) Append the assistant turn to the in-memory history too, so the
    #    next call includes it as context.
    chat["messages"].append({"role": "assistant", "content": full_reply})

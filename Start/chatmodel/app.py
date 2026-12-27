from itertools import chain

import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import AIMessage, HumanMessage, SystemMessage

load_dotenv()

MODEL = "groq:openai/gpt-oss-120b"
SYSTEM_PROMPT = "You are a funny assistant. Never use emojis."
SUGGESTIONS = [
    "Tell me a joke about programmers",
    "Explain recursion like a comedian",
    "Roast my Monday morning routine",
]

st.set_page_config(page_title="Banter", layout="centered")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600&display=swap');

html, body, [data-testid="stApp"] :is(p, li, h1, h2, h3, button, textarea, input, td, th) {
    font-family: 'Figtree', system-ui, sans-serif;
}
.block-container { max-width: 46rem; padding-top: 3.5rem; }

h1 { font-size: 1.5rem !important; font-weight: 600 !important;
     letter-spacing: -0.02em; padding: 0 !important; }
h2 { font-size: 2rem !important; font-weight: 500 !important;
     letter-spacing: -0.025em; margin-top: 14vh; }

[data-testid="stChatMessage"] { background: transparent; padding: 0.25rem 0; }
[data-testid^="stChatMessageAvatar"] { display: none; }
[data-testid="stChatMessage"] p { line-height: 1.65; }

/* Your messages: right-aligned tinted bubble */
[class*="st-key-user_"] [data-testid="stChatMessage"] {
    width: fit-content; max-width: 80%; margin-left: auto;
    background: #E3EDE9; padding: 0.7rem 1.1rem;
    border-radius: 1.1rem 1.1rem 0.25rem 1.1rem;
}

.stButton button {
    border: 1px solid #D5DEDB; background: #FFFFFF;
    border-radius: 0.6rem; font-weight: 500;
}
.stButton button:hover { border-color: #2F5D50; color: #2F5D50; }
[class*="st-key-suggestion_"] button { justify-content: flex-start; }

/* Theme colors, so no config.toml is needed */
[data-testid="stApp"], [data-testid="stHeader"],
[data-testid="stBottom"] > div {
    background: #F7F9F8; color: #17211E; color-scheme: light;
}
[data-testid="stApp"] :is(h1, h2, p, li, button) { color: #17211E; }
.stButton button:hover p { color: #2F5D50; }
[data-testid="stChatInput"] > div { background: #FFFFFF; }
[data-testid="stChatInput"] > div:focus-within { border-color: #2F5D50; }
[data-testid="stChatInput"] textarea { color: #17211E; caret-color: #2F5D50; }
[data-testid="stToolbar"] { display: none; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model():
    return init_chat_model(MODEL, temperature=0.7)


def new_chat():
    st.session_state.messages = [SystemMessage(content=SYSTEM_PROMPT)]


def queue_prompt(text):
    st.session_state.pending = text


def show(message, index):
    if isinstance(message, HumanMessage):
        with st.container(key=f"user_{index}"):
            with st.chat_message("user"):
                st.markdown(message.content)
    else:
        with st.chat_message("assistant"):
            st.markdown(message.content)


if "messages" not in st.session_state:
    new_chat()
messages = st.session_state.messages

title_col, button_col = st.columns([4, 1], vertical_alignment="center")
title_col.title("Banter")
button_col.button("New chat", on_click=new_chat, use_container_width=True)

typed = st.chat_input("Write a message")
prompt = typed or st.session_state.pop("pending", None)

if len(messages) == 1 and not prompt:
    st.header("What shall we laugh about?")
    for i, text in enumerate(SUGGESTIONS):
        st.button(text, key=f"suggestion_{i}", on_click=queue_prompt,
                  args=(text,), use_container_width=True)

for i, message in enumerate(messages[1:], start=1):
    show(message, i)

if prompt:
    question = HumanMessage(content=prompt)
    show(question, len(messages))
    try:
        with st.chat_message("assistant"):
            stream = (
                chunk.content
                for chunk in get_model().stream(messages + [question])
                if chunk.content
            )
            with st.spinner("Thinking"):
                first = next(stream, "")
            reply = st.write_stream(chain([first], stream))
    except Exception as error:
        st.error(
            "No reply received. Check that GROQ_API_KEY is set in your .env "
            f"file, then send your message again.\n\nDetails: {error}"
        )
    else:
        messages.extend([question, AIMessage(content=reply)])
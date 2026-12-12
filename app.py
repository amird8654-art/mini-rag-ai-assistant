
import streamlit as st
from rag_pipeline import RAGPipeline


st.set_page_config(
    page_title="Gemini AI Assistant",
    page_icon="✨",
    layout="wide"
)


# -------------------------
# Modern styling
# -------------------------

st.markdown("""
<style>
.block-container {
    max-width: 950px;
    padding-top: 2rem;
    padding-bottom: 5rem;
}
[data-testid="stSidebar"] {
    border-right: 1px solid rgba(128,128,128,0.2);
}
.main-title {
    text-align: center;
    font-size: 2.2rem;
    font-weight: 700;
    margin-top: 3rem;
}
.subtitle {
    text-align: center;
    color: gray;
    margin-bottom: 2rem;
}
</style>
""", unsafe_allow_html=True)


# -------------------------
# Initialize Gemini
# -------------------------

@st.cache_resource
def get_pipeline():
    return RAGPipeline()


try:
    pipeline = get_pipeline()

except Exception as error:
    st.error(
        f"Gemini initialization error: {type(error).__name__}: {error}"
    )
    st.stop()


# -------------------------
# Chat history
# -------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# -------------------------
# Sidebar
# -------------------------

with st.sidebar:

    st.title("✨ Gemini AI")
    st.caption("Your personal AI assistant")

    if st.button("＋ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.write("Messages:", len(st.session_state.messages))

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("Powered by Google Gemini")
    st.caption("General AI mode")


# -------------------------
# Welcome screen
# -------------------------

if not st.session_state.messages:

    st.markdown(
        '<div class="main-title">✨ How can I help you today?</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Ask anything. Learn something new. Create something amazing.'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        if st.button("🐍 Learn Python", use_container_width=True):
            st.session_state.pending_prompt = (
                "Teach me Python from beginner level with examples."
            )
            st.rerun()

        if st.button("🧮 Learn Mathematics", use_container_width=True):
            st.session_state.pending_prompt = (
                "Teach me quadratic equations step by step."
            )
            st.rerun()

    with col2:

        if st.button("💡 Business Ideas", use_container_width=True):
            st.session_state.pending_prompt = (
                "Suggest practical small business ideas."
            )
            st.rerun()

        if st.button("💻 Write Code", use_container_width=True):
            st.session_state.pending_prompt = (
                "Write a simple Python calculator."
            )
            st.rerun()


# -------------------------
# Display conversation
# -------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# -------------------------
# User input
# -------------------------

prompt = st.chat_input("Message Gemini...")

if "pending_prompt" in st.session_state:
    prompt = st.session_state.pop("pending_prompt")


if prompt:

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        try:

            with st.spinner("Gemini is thinking..."):

                answer = pipeline.answer(
                    st.session_state.messages
                )

            st.markdown(answer)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        except Exception as error:

            st.error(
                f"Gemini error: {type(error).__name__}: {error}"
            )


import streamlit as st
import streamlit.components.v1 as components
from rag_pipeline import RAGPipeline


# -------------------------
# DAK AI Page Configuration
# -------------------------

st.set_page_config(
    page_title="DAK AI | Danish Amir Khan",
    page_icon="✨",
    layout="wide"
)


# -------------------------
# Modern DAK AI Styling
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

.brand-name {
    text-align: center;
    font-size: 2.5rem;
    font-weight: 800;
    margin-bottom: 0;
}

.brand-tagline {
    text-align: center;
    color: gray;
    font-size: 0.9rem;
    margin-bottom: 2rem;
}

html {
    scroll-behavior: smooth;
}

[data-testid="stAppViewContainer"] {
    overflow-y: auto;
}

[data-testid="stChatMessage"] {
    scroll-margin-bottom: 100px;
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
        f"DAK AI initialization error: "
        f"{type(error).__name__}: {error}"
    )
    st.stop()


# -------------------------
# Chat History
# -------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# -------------------------
# Sidebar
# -------------------------

with st.sidebar:

    st.title("✨ DAK AI")
    st.caption("By Danish Amir Khan")

    st.divider()

    if st.button("＋ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.write("💬 Messages:", len(st.session_state.messages))

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.caption("Powered by Google Gemini")
    st.caption("Your Personal AI Assistant")
    st.caption("© 2026 DAK AI")


# -------------------------
# Welcome Screen
# -------------------------

if not st.session_state.messages:

    st.markdown(
        '<div class="brand-name">✨ DAK AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="brand-tagline">'
        'Created by Danish Amir Khan'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="main-title">'
        'How can I help you today?'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Ask anything. Learn something new. '
        'Create something amazing.'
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
# Display Conversation
# -------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# -------------------------
# Auto-scroll Helper
# -------------------------

def scroll_to_bottom():

    components.html(
        """
        <script>
        const parentWindow = window.parent;
        const scrollPage = () => {
            const container = parentWindow.document
                .querySelector('[data-testid="stAppViewContainer"]');

            if (container) {
                container.scrollTo({
                    top: container.scrollHeight,
                    behavior: "smooth"
                });
            }
        };

        scrollPage();
        setTimeout(scrollPage, 300);
        setTimeout(scrollPage, 800);
        </script>
        """,
        height=0
    )


# -------------------------
# User Input
# -------------------------

prompt = st.chat_input("Message DAK AI...")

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

            with st.spinner("✨ DAK AI is thinking..."):

                answer = pipeline.answer(
                    st.session_state.messages
                )

            st.markdown(answer)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

            scroll_to_bottom()

        except Exception as error:

            st.error(
                f"DAK AI error: {type(error).__name__}: {error}"
            )

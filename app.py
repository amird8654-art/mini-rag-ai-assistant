
import streamlit as st
from rag_pipeline import RAGPipeline
import rag_pipeline

st.set_page_config(
    page_title="Gemini AI Assistant",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)


# -------------------------------
# Custom styling
# -------------------------------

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
        font-size: 2.1rem;
        font-weight: 700;
        margin-top: 2rem;
    }

    .subtitle {
        text-align: center;
        color: gray;
        margin-bottom: 2rem;
    }

    .stChatMessage {
        border-radius: 16px;
    }
</style>
""", unsafe_allow_html=True)


# -------------------------------
# Initialize Gemini
# -------------------------------

@st.cache_resource
def get_pipeline():
    return RAGPipeline()


try:
    pipeline = get_pipeline()

    st.write("Loaded file:", rag_pipeline.__file__)
    st.write("Has stream_reply:", hasattr(pipeline, "stream_reply"))

except Exception as error:
    st.error(f"Gemini initialization failed: {error}")
    st.stop()


# -------------------------------
# Session state
# -------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# -------------------------------
# Sidebar
# -------------------------------

with st.sidebar:

    st.title("✨ Gemini AI")

    st.caption("Your personal AI assistant")

    if st.button("＋ New chat", use_container_width=True):

        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.subheader("Conversation")

    st.write(
        f"Messages: {len(st.session_state.messages)}"
    )

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.caption("Powered by Google Gemini")

    st.caption(
        "General AI mode: ask questions about anything."
    )


# -------------------------------
# Main screen
# -------------------------------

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

    st.markdown("### Try asking")

    col1, col2 = st.columns(2)

    with col1:
        if st.button(
            "🐍 Explain Python simply",
            use_container_width=True
        ):
            st.session_state.pending_prompt = (
                "Teach me Python from the beginning with examples."
            )
            st.rerun()

        if st.button(
            "🧮 Solve a maths problem",
            use_container_width=True
        ):
            st.session_state.pending_prompt = (
                "Teach me how to solve quadratic equations."
            )
            st.rerun()

    with col2:
        if st.button(
            "💡 Give me business ideas",
            use_container_width=True
        ):
            st.session_state.pending_prompt = (
                "Suggest practical small business ideas."
            )
            st.rerun()

        if st.button(
            "💻 Write some code",
            use_container_width=True
        ):
            st.session_state.pending_prompt = (
                "Write a simple Python calculator with explanation."
            )
            st.rerun()


# -------------------------------
# Display chat history
# -------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# -------------------------------
# Handle user input
# -------------------------------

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

                answer = st.write_stream(
                    pipeline.stream_reply(
                        st.session_state.messages
                    )
                )

            if not answer:
                answer = "I couldn't generate a response. Please try again."

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        except Exception as error:

            error_message = (
                f"Gemini error: {type(error).__name__}: {error}"
            )

            st.error(error_message)

            st.session_state.messages.append({
                "role": "assistant",
                "content": error_message
            })

import streamlit as st
from rag_pipeline import RAGPipeline

st.set_page_config(page_title="Mini RAG AI Assistant", page_icon="📚", layout="wide")

st.title("📚 Mini RAG AI Assistant")
st.caption("Ask questions about your documents. Answers are grounded in retrieved passages and include source citations.")

@st.cache_resource
def get_pipeline():
    return RAGPipeline()

try:
    pipeline = get_pipeline()
except Exception as exc:
    st.error(f"Could not initialize the application: {exc}")
    st.info("Check your Streamlit secrets and Supabase SQL setup. See README.md.")
    st.stop()

with st.sidebar:
    st.header("Add knowledge")
    st.write("Upload a document or paste text to add it to the shared knowledge base.")
    uploaded = st.file_uploader("Upload PDF, DOCX or TXT", type=["pdf", "docx", "txt"])
    pasted_text = st.text_area("Or paste text", height=180, placeholder="Paste the content you want the assistant to learn...")
    source_name = st.text_input("Source name for pasted text", value="pasted-notes.txt")
    if st.button("Index content", type="primary", use_container_width=True):
        try:
            if uploaded is not None:
                raw = uploaded.getvalue()
                name = uploaded.name
                text = pipeline.extract_text(raw, name)
            elif pasted_text.strip():
                name = source_name.strip() or "pasted-notes.txt"
                text = pasted_text
            else:
                st.warning("Upload a file or paste some text first.")
                st.stop()

            with st.spinner("Chunking, embedding and saving your content..."):
                result = pipeline.index_text(text=text, source_name=name)
            st.success(f"Indexed {result['chunks']} chunks from {name}.")
        except Exception as exc:
            st.error(f"Indexing failed: {exc}")

    st.divider()
    st.caption("This starter app uses a shared knowledge base. Do not upload private or sensitive documents.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources used"):
                for src in message["sources"]:
                    st.markdown(f"**{src['source']}** — chunk {src['chunk_index'] + 1}")
                    st.caption(src["content"])

question = st.chat_input("Ask a question about your indexed documents...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and preparing an answer..."):
            try:
                result = pipeline.answer(question)
                st.markdown(result["answer"])
                if result["sources"]:
                    with st.expander("Sources used", expanded=True):
                        for src in result["sources"]:
                            st.markdown(f"**[{src['citation']}] {src['source']}** — chunk {src['chunk_index'] + 1}")
                            st.write(src["content"])
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                })
            except Exception as exc:
                error_message = f"Sorry, I couldn't answer that. Details: {exc}"
                st.error(error_message)
                st.session_state.messages.append({"role": "assistant", "content": error_message})

import streamlit as st
from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)

def embed_texts(texts):
    model = load_embedding_model()
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return vectors.tolist()

def embed_query(text: str):
    return embed_texts([text])[0]

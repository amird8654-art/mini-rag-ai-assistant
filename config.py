import os
import streamlit as st

def get_setting(name: str, default=None):
    """Read a setting from Streamlit secrets first, then environment variables."""
    try:
        value = st.secrets.get(name)
        if value not in (None, ""):
            return value
    except Exception:
        pass
    return os.getenv(name, default)

SUPABASE_URL = get_setting("SUPABASE_URL")
SUPABASE_KEY = get_setting("SUPABASE_SERVICE_ROLE_KEY")
GEMINI_API_KEY = get_setting("GEMINI_API_KEY")
GEMINI_MODEL = get_setting("GEMINI_MODEL", "gemini-3.5-flash-lite")
EMBEDDING_MODEL = get_setting("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANKER_MODEL = get_setting("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
CHUNK_SIZE = int(get_setting("CHUNK_SIZE", 800))
CHUNK_OVERLAP = int(get_setting("CHUNK_OVERLAP", 120))
RETRIEVAL_TOP_K = int(get_setting("RETRIEVAL_TOP_K", 12))
FINAL_TOP_K = int(get_setting("FINAL_TOP_K", 4))

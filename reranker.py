import streamlit as st
from sentence_transformers import CrossEncoder
from config import RERANKER_MODEL

@st.cache_resource
def load_reranker():
    return CrossEncoder(RERANKER_MODEL)

def rerank(query, documents, top_k=4):
    """Reorder retrieved passages by query-passage relevance."""
    if not documents:
        return []
    model = load_reranker()
    pairs = [(query, item["content"]) for item in documents]
    scores = model.predict(pairs)
    ranked = []
    for item, score in zip(documents, scores):
        copy = dict(item)
        copy["rerank_score"] = float(score)
        ranked.append(copy)
    ranked.sort(key=lambda x: x["rerank_score"], reverse=True)
    return ranked[:top_k]

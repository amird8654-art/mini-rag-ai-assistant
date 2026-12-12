
import os
import streamlit as st

from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer

from database import VectorStore


# Load embedding model only once
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


class RAGPipeline:

    def __init__(self):

        # Gemini API key
        api_key = (
            st.secrets.get("GEMINI_API_KEY")
            or os.getenv("GEMINI_API_KEY")
        )

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing from Streamlit Secrets."
            )

        # Gemini model
        self.model = (
            st.secrets.get("GEMINI_MODEL")
            or os.getenv("GEMINI_MODEL")
            or "gemini-3.5-flash-lite"
        )

        self.client = genai.Client(api_key=api_key)

        # Supabase vector database
        self.vector_store = VectorStore()

        # 384-dimensional embedding model
        self.embedding_model = load_embedding_model()

        self.system_instruction = """
You are a helpful AI assistant powered by Google Gemini.

Use the supplied document context when it is relevant
to the user's question.

Rules:
1. Gemini generates every final answer.
2. Use retrieved document information for document questions.
3. Never invent information from uploaded documents.
4. If the answer is not in the documents, say so clearly.
5. You may also answer general knowledge questions.
6. Explain difficult concepts in simple language.
7. Give examples whenever useful.
8. Solve mathematics step by step.
9. Write correct Python and programming code.
10. Remember the recent conversation.
11. Use headings and bullet points when helpful.
"""

    def _to_text(self, content):

        if isinstance(content, str):
            return content

        if isinstance(content, list):
            parts = []

            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    text = item.get("text", "")
                    if isinstance(text, str):
                        parts.append(text)

            return " ".join(parts)

        if isinstance(content, dict):
            text = content.get("text", "")
            return text if isinstance(text, str) else ""

        return str(content) if content is not None else ""

    def answer(self, messages):

        # Find the latest user question
        question = ""

        for message in reversed(messages):
            if message.get("role") == "user":
                question = self._to_text(
                    message.get("content", "")
                ).strip()
                break

        if not question:
            return "Please enter a message."

        # Create query embedding
        query_embedding = self.embedding_model.encode(
            question,
            convert_to_numpy=True
        ).tolist()

        # Search relevant document chunks in Supabase
        documents = self.vector_store.search(
            query_embedding,
            match_count=5
        )

        # Build document context
        context_parts = []

        for document in documents or []:
            content = self._to_text(
                document.get("content", "")
            ).strip()

            if content:
                source = document.get(
                    "source_name", "Uploaded document"
                )

                context_parts.append(
                    f"Source: {source}\n{content}"
                )

        if context_parts:
            document_context = "\n\n".join(context_parts)
        else:
            document_context = (
                "No relevant document chunks were found."
            )

        # Prepare recent conversation
        history = []

        for message in messages[-12:]:
            role = message.get("role", "")

            if role not in ("user", "assistant"):
                continue

            content = self._to_text(
                message.get("content", "")
            ).strip()

            if not content:
                continue

            history.append(
                f"{role.upper()}: {content}"
            )

        conversation = "\n\n".join(history)

        # Gemini generates the final answer
        prompt = f"""
DOCUMENT CONTEXT:
{document_context}

RECENT CONVERSATION:
{conversation}

CURRENT QUESTION:
{question}

Answer the current question clearly.
Use the document context when relevant.
If the documents do not contain the answer,
do not pretend that they do.
"""

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=self.system_instruction,
                temperature=0.7,
                max_output_tokens=4096
            )
        )

        if response.text:
            return response.text

        return "Gemini did not return a response. Please try again."


import hashlib
import uuid
from io import BytesIO

from pypdf import PdfReader
from docx import Document
from google import genai
from google.genai import types

from config import (
    GEMINI_API_KEY, GEMINI_MODEL, CHUNK_SIZE, CHUNK_OVERLAP,
    RETRIEVAL_TOP_K, FINAL_TOP_K
)
from chunking import chunk_text
from embeddings import embed_texts, embed_query
from reranker import rerank
from database import VectorStore


class RAGPipeline:
    def __init__(self):
        if not GEMINI_API_KEY:
            raise RuntimeError("Missing GEMINI_API_KEY in Streamlit secrets.")

        self.genai_client = genai.Client(api_key=GEMINI_API_KEY)
        self.store = VectorStore()

    @staticmethod
    def extract_text(file_bytes: bytes, filename: str) -> str:
        name = filename.lower()

        if name.endswith(".pdf"):
            reader = PdfReader(BytesIO(file_bytes))
            text = "\n".join(
                page.extract_text() or "" for page in reader.pages
            )

        elif name.endswith(".docx"):
            document = Document(BytesIO(file_bytes))
            text = "\n".join(
                paragraph.text for paragraph in document.paragraphs
            )

        elif name.endswith(".txt"):
            text = file_bytes.decode("utf-8", errors="replace")

        else:
            raise ValueError(
                "Unsupported file type. Upload PDF, DOCX or TXT."
            )

        if not text.strip():
            raise ValueError(
                "No readable text found. Scanned PDFs need OCR."
            )

        return text

    def index_text(self, text: str, source_name: str):
        if not text or not text.strip():
            raise ValueError("Text is empty.")

        chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)

        if not chunks:
            raise ValueError("No chunks were created.")

        embeddings = embed_texts(chunks)

        digest = hashlib.sha256(
            (source_name + "\n" + text).encode("utf-8")
        ).hexdigest()

        document_id = str(uuid.uuid5(uuid.NAMESPACE_URL, digest))

        saved = self.store.replace_document_chunks(
            document_id, source_name, chunks, embeddings
        )

        return {
            "document_id": document_id,
            "chunks": saved
        }

    def answer(self, question):
        query_vector = embed_query(question)

        retrieved = self.store.search(
            query_vector, RETRIEVAL_TOP_K
        )

        print("Retrieved chunks:", len(retrieved))
        print("Retrieved data:", retrieved)

        if not retrieved:
            return {
                "answer": (
                    "I couldn't find any indexed documents. "
                    "Upload a document or paste text in the sidebar first."
                ),
                "sources": []
            }

        best = rerank(question, retrieved, FINAL_TOP_K)

        context_blocks = []
        sources = []

        for number, item in enumerate(best, start=1):
            citation = f"S{number}"

            context_blocks.append(
                f"[{citation}] Source: {item['source_name']} "
                f"| Chunk: {item['chunk_index']}\n{item['content']}"
            )

            sources.append({
                "citation": citation,
                "source": item["source_name"],
                "chunk_index": item["chunk_index"],
                "content": item["content"],
            })

        prompt = f"""You are a careful document question-answering assistant.
Answer the user's question using ONLY the context below.
If the context does not contain the answer, say that you cannot find the answer in the indexed documents.
Do not invent facts. Add inline citations such as [S1] after claims supported by a source.
Do not cite a source that does not support the claim.

CONTEXT:
{chr(10).join(context_blocks)}

QUESTION:
{question}
"""

        response = self.genai_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2
            ),
        )

        answer_text = (
            response.text or "The model returned an empty response."
        )

        return {
            "answer": answer_text,
            "sources": sources
        }

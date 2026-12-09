Mini RAG AI Assistant

An AI-powered document question-answering application using Retrieval-Augmented Generation (RAG).

Overview

This project allows users to enter text or upload documents and ask questions about their content. The application retrieves relevant information and generates accurate answers using an LLM with source citations.

Features

- Text input and document upload (PDF, DOCX, TXT)
- Document chunking
- Text embeddings
- Cloud-hosted vector database
- Semantic search
- Retriever and reranker
- AI-powered question answering
- Source citations

Technology Stack

- Python
- Streamlit
- Supabase with pgvector
- Google Gemini API
- Sentence Transformers
- Cross-Encoder

How It Works

1. User enters text or uploads a document.
2. Documents are divided into smaller chunks.
3. Embeddings convert text into numerical vectors.
4. Vectors are stored in Supabase.
5. Retriever finds relevant chunks.
6. Reranker improves search relevance.
7. Gemini generates answers.
8. Citations show the supporting sources.

Installation

git clone https://github.com/README.md/mini-rag-ai-assistant.git
cd mini-rag-ai-assistant
pip install -r requirements.txt
streamlit run app.py

Project Status

In development.

Author

Danish Amir
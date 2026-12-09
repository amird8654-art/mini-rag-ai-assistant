# Mini RAG AI Assistant

An AI-powered document question-answering application built with Retrieval-Augmented Generation (RAG).

## Features

- Accept pasted text or PDF, DOCX and TXT files.
- Split documents into overlapping chunks.
- Generate 384-dimensional embeddings with Sentence Transformers.
- Store and search vectors in Supabase PostgreSQL with pgvector.
- Retrieve relevant passages and rerank them with a Cross-Encoder.
- Generate grounded answers with Google Gemini.
- Display source passages and inline citations.

## Architecture

1. User uploads a file or pastes text.
2. Text extraction and chunking prepare the content.
3. Sentence Transformers create embeddings.
4. Supabase stores each chunk and its vector.
5. Supabase RPC performs cosine-similarity retrieval.
6. A Cross-Encoder reranks the retrieved passages.
7. Gemini answers using only the selected context.
8. The UI displays citations and source excerpts.

## Database configuration

- Supabase table: `public.document_chunks`
- Vector column: `embedding`
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Vector dimension: `384`
- Similarity: cosine distance
- Upsert strategy: stable document UUID derived from source name and content; delete previous chunks for that document ID and insert the current chunks.
- Retrieval RPC: `match_document_chunks`

Run `supabase_setup.sql` in Supabase Dashboard → SQL Editor.

## Run locally or in Google Colab

Install dependencies:

```bash
pip install -r requirements.txt
```

Create `.streamlit/secrets.toml` using `.streamlit/secrets.toml.example` and fill in your credentials.

Run:

```bash
streamlit run app.py
```

For Google Colab, install the packages, write the project files into the runtime, configure credentials securely, then start Streamlit with a secure tunnel. Do not expose secrets in notebook output.

## Streamlit Cloud deployment

1. Push this repository to GitHub.
2. Create an app at https://share.streamlit.io/.
3. Select this repository, branch `main`, and main file `app.py`.
4. Add `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, and `GEMINI_API_KEY` under app Settings → Secrets.
5. Deploy.

## Security notes

This assessment starter uses a shared knowledge base and a server-side Supabase service-role key. Never commit secrets. Do not upload confidential documents. Before production use, implement user authentication, tenant isolation, per-user row-level security, rate limiting, file-size limits, and abuse controls.

## Limitations

- Scanned/image-only PDFs are not OCR processed.
- The starter app has a shared document collection rather than per-user workspaces.
- Large embedding and reranking models may take time to download and run on a free hosting instance.

## Author

Danish Amir


from supabase import create_client
from config import SUPABASE_URL, SUPABASE_KEY


class VectorStore:

    def __init__(self):
        if not SUPABASE_URL or not SUPABASE_KEY:
            raise RuntimeError(
                "Missing SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY."
            )

        self.client = create_client(
            SUPABASE_URL,
            SUPABASE_KEY
        )

    def replace_document_chunks(
        self, document_id, source_name, chunks, embeddings
    ):
        # Create or update parent document
        self.client.table("documents").upsert(
            {
                "id": document_id,
                "source_name": source_name,
            },
            on_conflict="id",
        ).execute()

        # Delete previous chunks
        self.client.table("document_chunks") \
            .delete() \
            .eq("document_id", document_id) \
            .execute()

        # Prepare chunk rows
        rows = []

        for index, (content, embedding) in enumerate(
            zip(chunks, embeddings)
        ):
            rows.append({
                "document_id": document_id,
                "source_name": source_name,
                "chunk_index": index,
                "content": content,
                "embedding": embedding,
            })

        # Insert in batches
        for start in range(0, len(rows), 100):
            self.client.table("document_chunks") \
                .insert(rows[start:start + 100]) \
                .execute()

        return len(rows)

    def search(self, query_embedding, match_count=12):
        try:
            result = self.client.rpc(
                "match_document_chunks",
                {
                    "query_embedding": query_embedding,
                    "match_count": match_count,
                },
            ).execute()

            print("SUPABASE RPC RESULT:", result.data)

            return result.data or []

        except Exception as error:
            print("SUPABASE SEARCH ERROR:", repr(error))
            raise

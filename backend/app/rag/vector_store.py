"""
Verifiable RAG — ChromaDB Vector Store
Per-user collection isolation ensures complete data separation.
Collection naming: user_{user_id}
"""

from functools import lru_cache
from typing import Optional
from loguru import logger
from app.core.config import settings
from app.rag.chunker import DocumentChunkData


class VectorStore:
    """
    ChromaDB-backed vector store with per-user collection isolation.
    Each user gets their own collection: user_{user_id}
    """

    def __init__(self, persist_dir: str):
        self.persist_dir = persist_dir
        self._client = None

    def _get_client(self):
        if self._client is None:
            import chromadb
            logger.info(f"Initializing ChromaDB at: {self.persist_dir}")
            self._client = chromadb.PersistentClient(path=self.persist_dir)
        return self._client

    def _collection_name(self, user_id: int) -> str:
        return f"user_{user_id}"

    def _get_or_create_collection(self, user_id: int):
        client = self._get_client()
        import chromadb.utils.embedding_functions as ef
        collection_name = self._collection_name(user_id)
        collection = client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        return collection

    def add_chunks(
        self,
        user_id: int,
        chunks: list[DocumentChunkData],
        embeddings: list[list[float]],
    ) -> list[str]:
        """
        Add document chunks with their embeddings to the user's collection.

        Args:
            user_id: Owner's user ID
            chunks: List of DocumentChunkData
            embeddings: Corresponding embedding vectors

        Returns:
            List of ChromaDB document IDs
        """
        if not chunks:
            return []

        collection = self._get_or_create_collection(user_id)

        ids = [
            f"doc{chunk.document_id}_p{chunk.page_number}_c{chunk.chunk_index}"
            for chunk in chunks
        ]
        documents = [chunk.text for chunk in chunks]
        metadatas = [chunk.to_chroma_metadata() for chunk in chunks]

        # ChromaDB 0.4.x has a max batch size of ~166 — split into safe batches
        BATCH_SIZE = 100
        all_ids = []
        for i in range(0, len(chunks), BATCH_SIZE):
            batch_ids = ids[i:i + BATCH_SIZE]
            batch_embeddings = embeddings[i:i + BATCH_SIZE]
            batch_documents = documents[i:i + BATCH_SIZE]
            batch_metadatas = metadatas[i:i + BATCH_SIZE]

            collection.upsert(
                ids=batch_ids,
                embeddings=batch_embeddings,
                documents=batch_documents,
                metadatas=batch_metadatas,
            )
            all_ids.extend(batch_ids)

        logger.info(
            "VectorStore: Added {} chunks for user {} (doc_id={})".format(
                len(chunks), user_id, chunks[0].document_id if chunks else "N/A"
            )
        )
        return all_ids

    def query(
        self,
        user_id: int,
        query_embedding: list[float],
        document_ids: list[int],
        top_k: int = 6,
    ) -> list[dict]:
        """
        Query the user's collection with filters by document IDs.

        Args:
            user_id: Owner's user ID (collection scope)
            query_embedding: Query vector
            document_ids: Filter to only these document IDs
            top_k: Number of results to return

        Returns:
            List of result dicts with id, text, metadata, distance
        """
        collection = self._get_or_create_collection(user_id)

        # Build where filter for document_ids
        if len(document_ids) == 1:
            where = {"document_id": {"$eq": str(document_ids[0])}}
        else:
            where = {"document_id": {"$in": [str(d) for d in document_ids]}}

        try:
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, collection.count()),
                where=where,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            logger.warning(f"ChromaDB query error: {e}")
            return []

        hits = []
        if results and results["ids"] and results["ids"][0]:
            for i, chroma_id in enumerate(results["ids"][0]):
                hits.append({
                    "chroma_id": chroma_id,
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i],
                    "score": 1.0 - results["distances"][0][i],  # cosine similarity
                })

        return hits

    def delete_document_chunks(self, user_id: int, document_id: int) -> int:
        """
        Remove all chunks for a specific document from the user's collection.

        Returns:
            Number of chunks deleted
        """
        try:
            collection = self._get_or_create_collection(user_id)
            results = collection.get(
                where={"document_id": {"$eq": str(document_id)}},
                include=[],
            )
            ids_to_delete = results.get("ids", [])
            if ids_to_delete:
                collection.delete(ids=ids_to_delete)
                logger.info(
                    f"VectorStore: Deleted {len(ids_to_delete)} chunks "
                    f"for document {document_id} (user {user_id})"
                )
            return len(ids_to_delete)
        except Exception as e:
            logger.error(f"Error deleting chunks for document {document_id}: {e}")
            return 0

    def get_all_chunks_for_user(
        self, user_id: int, document_ids: list[int]
    ) -> list[dict]:
        """Retrieve all chunks for BM25 index building."""
        try:
            collection = self._get_or_create_collection(user_id)
            if len(document_ids) == 1:
                where = {"document_id": {"$eq": str(document_ids[0])}}
            else:
                where = {"document_id": {"$in": [str(d) for d in document_ids]}}

            results = collection.get(
                where=where,
                include=["documents", "metadatas"],
            )

            chunks = []
            if results and results["ids"]:
                for i, chroma_id in enumerate(results["ids"]):
                    chunks.append({
                        "chroma_id": chroma_id,
                        "text": results["documents"][i],
                        "metadata": results["metadatas"][i],
                    })
            return chunks
        except Exception as e:
            logger.warning(f"Error fetching chunks for BM25: {e}")
            return []


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    """Return the singleton VectorStore instance."""
    return VectorStore(persist_dir=settings.CHROMA_PERSIST_DIR)
